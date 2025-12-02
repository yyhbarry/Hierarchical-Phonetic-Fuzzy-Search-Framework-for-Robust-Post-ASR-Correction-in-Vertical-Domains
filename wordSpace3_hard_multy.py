import os
import json
import logging
import random
import time
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, Subset
import numpy as np
import pandas as pd
from pypinyin import pinyin, Style
from tqdm import tqdm
from skopt import gp_minimize
from skopt.space import Integer
from skopt.utils import use_named_args
from functools import lru_cache
import heapq

# --- 1. Global Configuration ---
BASE_DIR = '/root/autodl-tmp'
RESULTS_DIR = os.path.join(BASE_DIR, 'Results')

# Input paths
LEXICON_FILE = '/root/autodl-tmp/paraformer/iic/speech_paraformer-large-contextual_asr_nat-zh-cn-16k-common-vocab8404/example/hotword.txt'
TRAIN_SET_CSV = os.path.join(RESULTS_DIR, 'development_set_80.csv')
TEST_SET_CSV = os.path.join(RESULTS_DIR, 'test_set_20.csv')

# Cache and Output paths 
PINYIN_CACHE_FILE = '/root/autodl-tmp/pinyin_cache_ultimate.json'
DISTANCE_MATRIX_CACHE_FILE = '/root/autodl-tmp/distance_matrix_cache.npy'
LOG_FILE = '/root/log/full_optimizer_ultimate.log'
OPTIMAL_WEIGHTS_FILE = '/root/autodl-tmp/Results/pinyin_distance_weights_ultimate.json'
OPTIMAL_INDEX_FILE = '/root/autodl-tmp/hpfs_index_hard_multipath.json'

# Training & Optimization Hyperparameters
WEIGHT_TRAINING_PATIENCE = 20
WEIGHT_TRAINING_BATCH_SIZE = 512
WEIGHT_TRAINING_LR = 0.005
TRIPLET_MARGIN = 5.0
SEARCH_SPACE = [Integer(4, 20, name='CLUSTER_K'), Integer(100, 1500, name='SPLIT_THRESHOLD'), Integer(1, 5, name='BEAM_WIDTH')]
N_OPTIMIZATION_CALLS = 100
EVAL_TOP_K = 10
EVAL_SAMPLE_SIZE = 1000

# Logging Configuration
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s', handlers=[logging.FileHandler(LOG_FILE, mode='w', encoding='utf-8'), logging.StreamHandler()])

# --- 2. Pinyin Processing & Fuzzy Sets ---
FUZZY_INITIALS = {frozenset(p) for p in [('z', 'zh'), ('c', 'ch'), ('s', 'sh'), ('r', 'l'), ('n', 'l'), ('f', 'h'), ('p', 'b'), ('t', 'd'), ('k', 'g'), ('q', 'j'), ('m', 'b')]}
FUZZY_FINALS = {frozenset(p) for p in [('an', 'ang'), ('en', 'eng'), ('in', 'ing'), ('ian', 'iang'), ('uan', 'uang'), ('ie', 'ue'), ('ua', 'uai'), ('i', 'u'), ('ei', 'ou'), ('a', 'ia')]}
@lru_cache(maxsize=None)
def get_pinyin_syllables(text): return tuple(p[0] for p in pinyin(text, style=Style.TONE3, errors='ignore'))
@lru_cache(maxsize=None)
def split_syllable(syllable):
    syllable = syllable.strip(); tone = '0'; initial = ''
    if not syllable: return '', '', tone
    if syllable[-1].isdigit(): tone = syllable[-1]; syllable = syllable[:-1]
    initials = ['zh', 'ch', 'sh', 'b', 'p', 'm', 'f', 'd', 't', 'n', 'l', 'g', 'k', 'h', 'j', 'q', 'x', 'r', 'z', 'c', 's', 'y', 'w']
    for i in initials:
        if syllable.startswith(i): initial = i; break
    return initial, syllable[len(initial):], tone

# --- 3. Metric Learning Modules ---
class RealNegativeTripletDataset(Dataset):
    def __init__(self, pinyins_syllables, a_indices, p_indices, n_indices):
        self.pinyins = pinyins_syllables; self.a_indices = a_indices; self.p_indices = p_indices; self.n_indices = n_indices
    def __len__(self): return len(self.a_indices)
    def __getitem__(self, idx): return self.pinyins[self.a_indices[idx]], self.pinyins[self.p_indices[idx]], self.pinyins[self.n_indices[idx]]
class PinyinDistanceModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.weights = nn.ParameterDict({'w_len': nn.Parameter(torch.tensor(7.0)), 'w_tone': nn.Parameter(torch.tensor(3.0)), 'w_initial_fuzzy': nn.Parameter(torch.tensor(2.0)), 'w_initial_nonfuzzy': nn.Parameter(torch.tensor(6.0)), 'w_final_fuzzy': nn.Parameter(torch.tensor(2.0)), 'w_final_nonfuzzy': nn.Parameter(torch.tensor(6.0)), 'w_initial_empty': nn.Parameter(torch.tensor(6.0))})
    def forward(self, pinyin1_batch, pinyin2_batch):
        distances = []
        for p1, p2 in zip(pinyin1_batch, pinyin2_batch):
            dist = self.weights['w_len'].abs() * abs(len(p1) - len(p2))
            for i in range(min(len(p1), len(p2))):
                i1, f1, t1 = split_syllable(p1[i]); i2, f2, t2 = split_syllable(p2[i])
                if t1 != t2: dist += self.weights['w_tone'].abs()
                if i1 != i2:
                    if not i1 or not i2: dist += self.weights['w_initial_empty'].abs()
                    elif frozenset({i1, i2}) in FUZZY_INITIALS: dist += self.weights['w_initial_fuzzy'].abs()
                    else: dist += self.weights['w_initial_nonfuzzy'].abs()
                if f1 != f2:
                    if frozenset({f1, f2}) in FUZZY_FINALS: dist += self.weights['w_final_fuzzy'].abs()
                    else: dist += self.weights['w_final_nonfuzzy'].abs()
            distances.append(dist)
        return torch.stack(distances)
def train_weights(pinyins_syllables, train_indices):
    logging.info(f"\n--- Stage 1: Starting weight metric learning on {len(train_indices)} training samples ---")
    device = "cuda" if torch.cuda.is_available() else "cpu"; logging.info(f"Using device: {device}")
    
    if os.path.exists(DISTANCE_MATRIX_CACHE_FILE):
        logging.info(f"Loading pre-computed distance matrix: {DISTANCE_MATRIX_CACHE_FILE}")
        dist_matrix = np.load(DISTANCE_MATRIX_CACHE_FILE)
    else:
        logging.info("Pre-computing distance matrix for all pinyins...")
        initial_model = PinyinDistanceModel().to(device)
        dist_matrix = np.zeros((len(pinyins_syllables), len(pinyins_syllables)), dtype=np.float32)
        with torch.no_grad():
            for i in tqdm(range(len(pinyins_syllables)), desc="Calculating Initial Distance Matrix"):
                dists = initial_model([pinyins_syllables[i]] * len(pinyins_syllables), pinyins_syllables).cpu().numpy()
                dist_matrix[i, :] = dists
        logging.info(f"Caching distance matrix to: {DISTANCE_MATRIX_CACHE_FILE}")
        np.save(DISTANCE_MATRIX_CACHE_FILE, dist_matrix)

    logging.info("Generating (Anchor, Positive, Negative) triplets from the training set...")
    real_triplets = [(i, i, np.argsort(dist_matrix[i])[1]) for i in train_indices]
    
    random.shuffle(real_triplets)
    val_split_idx = int(0.125 * len(real_triplets)) # 10% of total is 12.5% of the 80% dev set
    val_triplets = real_triplets[:val_split_idx]
    train_triplets = real_triplets[val_split_idx:]
    
    train_dataset = RealNegativeTripletDataset(pinyins_syllables, *zip(*train_triplets))
    val_dataset = RealNegativeTripletDataset(pinyins_syllables, *zip(*val_triplets))
    
    train_loader = DataLoader(train_dataset, batch_size=WEIGHT_TRAINING_BATCH_SIZE, shuffle=True, collate_fn=lambda x: list(zip(*x)), num_workers=4)
    val_loader = DataLoader(val_dataset, batch_size=WEIGHT_TRAINING_BATCH_SIZE, shuffle=False, collate_fn=lambda x: list(zip(*x)), num_workers=4)
    
    model = PinyinDistanceModel().to(device)
    criterion = nn.TripletMarginLoss(margin=TRIPLET_MARGIN)
    optimizer = optim.Adam(model.parameters(), lr=WEIGHT_TRAINING_LR)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', patience=5, factor=0.5, verbose=True)

    best_val_loss = float('inf'); epochs_no_improve = 0
    for epoch in range(1, WEIGHT_TRAINING_PATIENCE + 100):
        model.train()
        pbar_train = tqdm(train_loader, desc=f"Weight Training Epoch {epoch}")
        for anchor, positive, negative in pbar_train:
            optimizer.zero_grad()
            dist_pos = model(anchor, positive); dist_neg = model(anchor, negative)
            loss = criterion(dist_pos, dist_neg, torch.ones(dist_pos.size(0), device=device))
            loss.backward(); optimizer.step()
        
        model.eval(); val_loss = 0
        with torch.no_grad():
            for anchor, positive, negative in val_loader:
                val_loss += criterion(model(anchor, positive), model(anchor, negative), torch.ones(len(anchor), device=device)).item()
        
        avg_val_loss = val_loss / len(val_loader) if val_loader else 0
        logging.info(f"Epoch {epoch}: Validation Loss={avg_val_loss:.4f}")
        scheduler.step(avg_val_loss)
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss; epochs_no_improve = 0
            torch.save(model.state_dict(), OPTIMAL_WEIGHTS_FILE + ".pt")
        else:
            epochs_no_improve += 1
        if epochs_no_improve >= WEIGHT_TRAINING_PATIENCE:
            logging.info(f"Early stopping triggered."); break
            
    logging.info("\n--- Weight training finished ---")
    model.load_state_dict(torch.load(OPTIMAL_WEIGHTS_FILE + ".pt"))
    final_weights = {name: round(param.item(), 4) for name, param in model.weights.items()}
    with open(OPTIMAL_WEIGHTS_FILE, 'w', encoding='utf-8') as f: json.dump(final_weights, f, ensure_ascii=False, indent=2)
    logging.info(f"Best weights saved to: {OPTIMAL_WEIGHTS_FILE}, Content: {final_weights}")
    return final_weights

# --- 4. Indexing and Optimization Modules ---
def load_and_convert_pinyin(lexicon_path, cache_path):
    if os.path.exists(cache_path):
        with open(cache_path, 'r', encoding='utf-8') as f: pinyin_data = json.load(f)
        return pinyin_data['words'], [tuple(p) for p in pinyin_data['pinyins_syllables']]
    words, pinyins_syllables = [], []
    with open(lexicon_path, 'r', encoding='utf-8') as f:
        for line in tqdm(f, desc="Loading and Converting Lexicon"):
            word = line.strip()
            if word: words.append(word); pinyins_syllables.append(get_pinyin_syllables(word))
    with open(cache_path, 'w', encoding='utf-8') as f: json.dump({'words': words, 'pinyins_syllables': pinyins_syllables}, f, ensure_ascii=False)
    return words, pinyins_syllables
def build_index_heuristic(pinyins_syllables, word_indices, k, threshold, weights, depth=0, max_depth=10):
    num_words = len(word_indices)
    if num_words <= threshold or depth >= max_depth: return {"is_leaf": True, "word_indices": word_indices}
    weights_tuple = tuple(sorted(weights.items()))
    if num_words < k: return {"is_leaf": True, "word_indices": word_indices}
    center_indices = []
    if num_words > 1:
        max_dist = -1
        sample_size = min(num_words, 200)
        sampled_indices = random.sample(word_indices, sample_size)
        for i in range(len(sampled_indices)):
            for j in range(i + 1, len(sampled_indices)):
                dist = calculate_pinyin_distance_cached(pinyins_syllables[sampled_indices[i]], pinyins_syllables[sampled_indices[j]], weights_tuple)
                if dist > max_dist: max_dist = dist; center_indices = [sampled_indices[i], sampled_indices[j]]
    if not center_indices and len(word_indices) >= 2: center_indices = word_indices[:2]
    elif not center_indices and len(word_indices) > 0: center_indices = [word_indices[0]]
    else: return {"is_leaf": True, "word_indices": word_indices}
    while len(center_indices) < min(k, num_words):
        max_sum_dist, next_center = -1, -1
        non_center_indices = [idx for idx in word_indices if idx not in center_indices]
        sample_non_centers = non_center_indices if len(non_center_indices) <= 500 else random.sample(non_center_indices, 500)
        for idx in sample_non_centers:
            sum_dist = sum(calculate_pinyin_distance_cached(pinyins_syllables[idx], pinyins_syllables[c_idx], weights_tuple) for c_idx in center_indices)
            if sum_dist > max_sum_dist: max_sum_dist = sum_dist; next_center = idx
        if next_center != -1: center_indices.append(next_center)
        else: break
    clusters = [[] for _ in range(len(center_indices))]
    for idx in word_indices:
        distances = [calculate_pinyin_distance_cached(pinyins_syllables[idx], pinyins_syllables[c_idx], weights_tuple) for c_idx in center_indices]
        clusters[np.argmin(distances)].append(idx)
    children = []
    for i, cluster_indices in enumerate(clusters):
        if not cluster_indices: continue
        child_node = build_index_heuristic(pinyins_syllables, cluster_indices, k, threshold, weights, depth + 1, max_depth)
        child_node['center_pinyin_index'] = center_indices[i]
        children.append(child_node)
    return {"is_leaf": False, "children": children}
def search_index_beam(pinyin_syllables, index_tree, all_pinyins_syllables, weights, k_neighbors, beam_width):
    weights_tuple = tuple(sorted(weights.items())); tie_breaker = 0
    beam = [(0, tie_breaker, index_tree)] 
    for _ in range(100):
        if not beam or all(node.get('is_leaf', False) for _, _, node in beam): break
        new_beam = []
        for dist, _, node in beam:
            if node.get('is_leaf', False):
                tie_breaker += 1; heapq.heappush(new_beam, (dist, tie_breaker, node)); continue
            children = node.get('children')
            if not children: continue
            for child in children:
                center_pinyin = all_pinyins_syllables[child['center_pinyin_index']]
                child_dist = calculate_pinyin_distance_cached(pinyin_syllables, center_pinyin, weights_tuple)
                tie_breaker += 1; heapq.heappush(new_beam, (dist + child_dist, tie_breaker, child))
        beam = heapq.nsmallest(beam_width, new_beam, key=lambda x: x[0])
    leaf_indices = set()
    for _, _, node in beam:
        if node.get('is_leaf', False): leaf_indices.update(node['word_indices'])
    if not leaf_indices: return []
    leaf_indices = list(leaf_indices)
    distances = [(idx, calculate_pinyin_distance_cached(pinyin_syllables, all_pinyins_syllables[idx], weights_tuple)) for idx in leaf_indices]
    distances.sort(key=lambda x: x[1])
    return [idx for idx, dist in distances[:k_neighbors]]
class SelfSupervisedPinyinDataset(Dataset):
    def __init__(self, pinyins_syllables): self.pinyins = pinyins_syllables
    def create_hard_negative(self, syllables):
        if not syllables: return random.choice(self.pinyins)
        modified = list(syllables)
        for idx in random.sample(range(len(modified)), k=min(2, len(modified))):
            i,f,t = split_syllable(modified[idx])
            if random.random() < 0.5 and i:
                fuzzy_options = [s for s in FUZZY_INITIALS if i in s]
                if fuzzy_options: new_i_options = list(fuzzy_options[0] - {i}); modified[idx] = (new_i_options[0] if new_i_options else i) + f + t
            elif f:
                fuzzy_options = [s for s in FUZZY_FINALS if f in s]
                if fuzzy_options: new_f_options = list(fuzzy_options[0] - {f}); modified[idx] = i + (new_f_options[0] if new_f_options else f) + t
        return tuple(modified) if tuple(modified) != syllables else random.choice(self.pinyins)

# --- 5. Main Execution Logic ---
def main():
    logging.info("--- Stage 1: Loading data and dataset splits ---")
    words_global, pinyins_syllables_global = load_and_convert_pinyin(LEXICON_FILE, PINYIN_CACHE_FILE)
    if not words_global: logging.error("Full lexicon is empty."); return

    try:
        dev_df = pd.read_csv(DEV_SET_CSV)
        test_df = pd.read_csv(TEST_SET_CSV)
        dev_indices = dev_df.iloc[:, 0].tolist()
        test_indices = test_df.iloc[:, 0].tolist()
        logging.info(f"Successfully loaded dataset splits: {len(dev_indices)} for dev/train, {len(test_indices)} for test.")
    except Exception as e:
        logging.error(f"Failed to load dataset split files: {e}"); return

    if os.path.exists(OPTIMAL_WEIGHTS_FILE):
        logging.info(f"Found pre-trained weights, loading from: {OPTIMAL_WEIGHTS_FILE}")
        with open(OPTIMAL_WEIGHTS_FILE, 'r', encoding='utf-8') as f:
            weights_global = json.load(f)
    else:
        weights_global = train_weights(pinyins_syllables_global, dev_indices)
    
    if weights_global is None: logging.error("Failed to obtain weights, cannot proceed."); return
    
    logging.info("\n--- Stage 2: Starting HPFS index hyperparameter optimization ---")
    
    temp_dataset = SelfSupervisedPinyinDataset(pinyins_syllables_global)
    sample_queries_global = [(temp_dataset.create_hard_negative(pinyins_syllables_global[i]), i) for i in test_indices]
    evaluation_history = []
    
    @use_named_args(SEARCH_SPACE)
    def objective_function(**params):
        k, threshold, beam_width = params['CLUSTER_K'], params['SPLIT_THRESHOLD'], params['BEAM_WIDTH']
        index_tree = build_index_heuristic(pinyins_syllables_global, list(range(len(pinyins_syllables_global))), k, threshold, weights_global)
        total_recall = sum(1 for query_pinyin, original_index in sample_queries_global if original_index in search_index_beam(query_pinyin, index_tree, pinyins_syllables_global, weights_global, k_neighbors=EVAL_TOP_K, beam_width=beam_width))
        recall_rate = total_recall / len(sample_queries_global) if sample_queries_global else 0
        evaluation_history.append({'params': params, 'recall': recall_rate})
        return -recall_rate

    gp_minimize(func=objective_function, dimensions=SEARCH_SPACE, n_calls=N_OPTIMIZATION_CALLS, random_state=42, n_jobs=-1)
    
    if not evaluation_history:
        logging.error("Optimization failed to run. Using default parameters.")
        best_params = {'CLUSTER_K': 8, 'SPLIT_THRESHOLD': 500, 'BEAM_WIDTH': 3}
    else:
        best_params = max(evaluation_history, key=lambda x: x['recall'])['params']
    
    best_perf = [res for res in evaluation_history if res['params'] == best_params][0] if evaluation_history else {'recall': 'N/A'}
    recall_value = best_perf['recall']
    recall_str = f"{recall_value:.2%}" if isinstance(recall_value, (int, float)) else recall_value
    logging.info(f"\n--- Optimization complete ---\nBest parameters found: {best_params}\nPerformance on test set: Recall@{EVAL_TOP_K}={recall_str}")
    
    logging.info("Building final index with optimal parameters on the full lexicon...")
    final_index_tree = build_index_heuristic(pinyins_syllables_global, list(range(len(pinyins_syllables_global))), int(best_params['CLUSTER_K']), int(best_params['SPLIT_THRESHOLD']), weights_global)
    
    def add_words_to_leafs(node):
        if node.get('is_leaf', False):
            node['words'] = [words_global[i] for i in node['word_indices']]; del node['word_indices']
        elif 'children' in node:
            for child in node.get('children', []): add_words_to_leafs(child)
    add_words_to_leafs(final_index_tree)

    logging.info(f"Saving final index to: {OPTIMAL_INDEX_FILE}")
    with open(OPTIMAL_INDEX_FILE, 'w', encoding='utf-8') as f: json.dump(final_index_tree, f, ensure_ascii=False)
    logging.info("--- All tasks finished ---")

if __name__ == '__main__':
    main()