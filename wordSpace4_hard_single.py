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
from pypinyin import pinyin, Style
from tqdm import tqdm
from skopt import gp_minimize
from skopt.space import Integer
from skopt.utils import use_named_args
from functools import lru_cache

# --- 1. Global Configuration ---
LEXICON_FILE = '/root/autodl-tmp/paraformer/iic/speech_paraformer-large-contextual_asr_nat-zh-cn-16k-common-vocab8404/example/hotword.txt'
PINYIN_CACHE_FILE = '/root/autodl-tmp/pinyin_cache_ultimate.json'
DISTANCE_MATRIX_CACHE_FILE = '/root/autodl-tmp/distance_matrix_cache.npy'
LOG_FILE = '/root/log/full_optimizer_ultimate.log'
OPTIMAL_WEIGHTS_FILE = '/root/autodl-tmp/Results/pinyin_distance_weights_ultimate.json'
OPTIMAL_INDEX_FILE = '/root/autodl-tmp/hpfs_index_optimal_ultimate.json'

# --- Training and Optimization Hyperparameters ---
WEIGHT_TRAINING_MAX_EPOCHS = 100
WEIGHT_TRAINING_PATIENCE = 20
WEIGHT_TRAINING_BATCH_SIZE = 512
WEIGHT_TRAINING_LR = 0.005
TRIPLET_MARGIN = 5.0

SEARCH_SPACE = [Integer(4, 20, name='CLUSTER_K'), Integer(100, 1500, name='SPLIT_THRESHOLD')]
N_OPTIMIZATION_CALLS = 100
EVAL_TOP_K = 10
EVAL_SAMPLE_SIZE = 1000

# --- Logging Configuration ---
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s', handlers=[logging.FileHandler(LOG_FILE, mode='w', encoding='utf-8'), logging.StreamHandler()])

# --- Pinyin Processing and Fuzzy Phoneme Definitions ---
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

# --- Dataset Classes ---
class RealNegativeTripletDataset(Dataset):
    def __init__(self, pinyins_syllables, a_indices, p_indices, n_indices):
        self.pinyins = pinyins_syllables; self.a_indices = a_indices; self.p_indices = p_indices; self.n_indices = n_indices
    def __len__(self): return len(self.a_indices)
    def __getitem__(self, idx): return self.pinyins[self.a_indices[idx]], self.pinyins[self.p_indices[idx]], self.pinyins[self.n_indices[idx]]

class SelfSupervisedPinyinDataset(Dataset):
    def __init__(self, pinyins_syllables): self.pinyins = pinyins_syllables
    def __len__(self): return len(self.pinyins)
    def __getitem__(self, idx):
        anchor = positive = self.pinyins[idx]
        negative = self.create_hard_negative(anchor)
        return anchor, positive, negative
    def create_hard_negative(self, syllables):
        if not syllables or len(syllables) == 0: return random.choice(self.pinyins)
        modified_syllables = list(syllables)
        num_modifications = random.randint(1, min(2, len(syllables)))
        indices_to_modify = random.sample(range(len(syllables)), num_modifications)
        for idx in indices_to_modify:
            i, f, t = split_syllable(modified_syllables[idx])
            rand_choice = random.random()
            if rand_choice < 0.5:
                for fuzzy_set in FUZZY_INITIALS:
                    if i in fuzzy_set: new_i_options = list(fuzzy_set - {i}); modified_syllables[idx] = new_i_options[0] + f + t if new_i_options else modified_syllables[idx]; break
            elif rand_choice < 0.8:
                for fuzzy_set in FUZZY_FINALS:
                    if f in fuzzy_set: new_f_options = list(fuzzy_set - {f}); modified_syllables[idx] = i + new_f_options[0] + t if new_f_options else modified_syllables[idx]; break
            else:
                new_t = str((int(t) % 4) + 1); modified_syllables[idx] = i + f + new_t
        return tuple(modified_syllables) if tuple(modified_syllables) != syllables else random.choice(self.pinyins)

# --- Function to Split Data into Training and Testing ---
def split_data(words, pinyins_syllables, train_ratio=0.8):
    total_data = list(zip(words, pinyins_syllables))
    random.shuffle(total_data)
    split_idx = int(len(total_data) * train_ratio)
    train_data = total_data[:split_idx]
    test_data = total_data[split_idx:]
    
    train_words, train_pinyins = zip(*train_data)
    test_words, test_pinyins = zip(*test_data)
    
    return train_words, train_pinyins, test_words, test_pinyins

# --- Function to Load and Convert Pinyin ---
def load_and_convert_pinyin(lexicon_path, cache_path, train_ratio=0.8):
    if os.path.exists(cache_path):
        with open(cache_path, 'r', encoding='utf-8') as f: pinyin_data = json.load(f)
        return pinyin_data['words'], [tuple(p) for p in pinyin_data['pinyins_syllables']]
    words, pinyins_syllables = [], []
    with open(lexicon_path, 'r', encoding='utf-8') as f:
        for line in tqdm(f, desc="Loading and Converting Lexicon"):
            word = line.strip()
            if word: words.append(word); pinyins_syllables.append(get_pinyin_syllables(word))
    with open(cache_path, 'w', encoding='utf-8') as f: json.dump({'words': words, 'pinyins_syllables': pinyins_syllables}, f, ensure_ascii=False)
    
    # Split into training and testing sets
    return split_data(words, pinyins_syllables)

# --- Function to Train the Model ---
def train_weights(pinyins_syllables):
    logging.info("\n--- Stage 1: Start Weight Metric Learning based on True Neighbors ---")
    device = "cuda" if torch.cuda.is_available() else "cpu"; logging.info(f"Using device: {device}")
    
    if os.path.exists(DISTANCE_MATRIX_CACHE_FILE):
        logging.info(f"Loading initial distance matrix from cache: {DISTANCE_MATRIX_CACHE_FILE}")
        dist_matrix = np.load(DISTANCE_MATRIX_CACHE_FILE)
    else:
        logging.info("No cache found, precomputing initial distances for all pinyin pairs...")
        initial_model = PinyinDistanceModel().to(device)
        dist_matrix = np.zeros((len(pinyins_syllables), len(pinyins_syllables)), dtype=np.float32)
        with torch.no_grad():
            for i in tqdm(range(len(pinyins_syllables)), desc="Calculating Initial Distance Matrix"):
                batch_i_pinyins = [pinyins_syllables[i]] * len(pinyins_syllables)
                dists = initial_model(batch_i_pinyins, pinyins_syllables).cpu().numpy()
                dist_matrix[i, :] = dists
        logging.info(f"Caching distance matrix to: {DISTANCE_MATRIX_CACHE_FILE}")
        np.save(DISTANCE_MATRIX_CACHE_FILE, dist_matrix)

    logging.info("Generating true (Anchor, Positive, Negative) triplets...")
    real_triplets = [(i, i, np.argsort(dist_matrix[i])[1]) for i in range(len(pinyins_syllables))]
    full_dataset = RealNegativeTripletDataset(pinyins_syllables, *zip(*real_triplets))
    
    val_split = 0.1; dataset_size = len(full_dataset)
    indices = list(range(dataset_size)); split = int(np.floor(val_split * dataset_size))
    train_indices, val_indices = indices[split:], indices[:split]
    train_dataset = Subset(full_dataset, train_indices); val_dataset = Subset(full_dataset, val_indices)
    train_loader = DataLoader(train_dataset, batch_size=WEIGHT_TRAINING_BATCH_SIZE, shuffle=True, collate_fn=lambda x: list(zip(*x)), num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=WEIGHT_TRAINING_BATCH_SIZE, shuffle=False, collate_fn=lambda x: list(zip(*x)), num_workers=4, pin_memory=True)
    
    model = PinyinDistanceModel().to(device)
    criterion = nn.TripletMarginLoss(margin=TRIPLET_MARGIN)
    optimizer = optim.Adam(model.parameters(), lr=WEIGHT_TRAINING_LR)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', patience=5, factor=0.5, verbose=True)

    best_val_loss = float('inf'); epochs_no_improve = 0; epoch = 0
    while True:
        epoch += 1
        model.train(); train_loss = 0
        pbar_train = tqdm(train_loader, desc=f"Training Epoch {epoch}")
        for anchor, positive, negative in pbar_train:
            optimizer.zero_grad()
            dist_pos = model(anchor, positive); dist_neg = model(anchor, negative)
            loss = criterion(dist_pos, dist_neg, torch.ones(dist_pos.size(0), device=device))
            loss.backward(); optimizer.step()
            train_loss += loss.item(); pbar_train.set_postfix({'loss': f"{loss.item():.4f}"})
        
        model.eval(); val_loss = 0
        with torch.no_grad():
            for anchor, positive, negative in val_loader:
                dist_pos = model(anchor, positive); dist_neg = model(anchor, negative)
                loss = criterion(dist_pos, dist_neg, torch.ones(dist_pos.size(0), device=device))
                val_loss += loss.item()
        
        avg_train_loss = train_loss / len(train_loader) if train_loader else 0
        avg_val_loss = val_loss / len(val_loader) if val_loader else 0
        logging.info(f"Epoch {epoch}: Train Loss={avg_train_loss:.4f}, Val Loss={avg_val_loss:.4f}")
        scheduler.step(avg_val_loss)
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss; epochs_no_improve = 0
            torch.save(model.state_dict(), OPTIMAL_WEIGHTS_FILE + ".pt")
            logging.info("Found better weights, saved.")
        else:
            epochs_no_improve += 1
            logging.info(f"Validation loss did not improve, patience: {epochs_no_improve}/{WEIGHT_TRAINING_PATIENCE}")
        if epochs_no_improve >= WEIGHT_TRAINING_PATIENCE:
            logging.info(f"Early stopping triggered."); break
            
    logging.info("\n--- Weight Training Completed ---")
    model.load_state_dict(torch.load(OPTIMAL_WEIGHTS_FILE + ".pt"))
    final_weights = {name: round(param.item(), 4) for name, param in model.weights.items()}
    with open(OPTIMAL_WEIGHTS_FILE, 'w', encoding='utf-8') as f: json.dump(final_weights, f, ensure_ascii=False, indent=2)
    logging.info(f"Best weights saved to: {OPTIMAL_WEIGHTS_FILE}, content: {final_weights}")
    return final_weights

# --- Index Building and Optimization ---
def build_index_recursive_kmedoids(pinyins_syllables, word_indices, k, threshold, weights, depth=0, max_depth=10):
    num_words = len(word_indices)
    if num_words <= threshold or depth >= max_depth: return {"is_leaf": True, "word_indices": word_indices}
    weights_tuple = tuple(sorted(weights.items()))
    
    current_medoid_indices = random.sample(word_indices, min(k, num_words))
    for _ in range(5):
        clusters = [[] for _ in range(len(current_medoid_indices))]
        for idx in word_indices:
            distances = [calculate_pinyin_distance_cached(pinyins_syllables[idx], pinyins_syllables[medoid_idx], weights_tuple) for medoid_idx in current_medoid_indices]
            clusters[np.argmin(distances)].append(idx)
        new_medoid_indices = [get_medoid_from_indices(c, pinyins_syllables, weights_tuple) for c in clusters if c]
        if not new_medoid_indices or set(new_medoid_indices) == set(current_medoid_indices): break
        current_medoid_indices = new_medoid_indices
    
    children, valid_clusters = [], [c for c in clusters if c]
    for i, cluster_indices in enumerate(valid_clusters):
        if not cluster_indices: continue
        medoid_idx_for_child = current_medoid_indices[i] if i < len(current_medoid_indices) else get_medoid_from_indices(cluster_indices, pinyins_syllables, weights_tuple)
        child_node = build_index_recursive_kmedoids(pinyins_syllables, cluster_indices, k, threshold, weights, depth + 1, max_depth)
        child_node['center_pinyin_index'] = medoid_idx_for_child
        children.append(child_node)
    return {"is_leaf": False, "children": children}

# --- Main Execution Logic ---
def main():
    # Load and convert the pinyin data, split it into train and test
    words_train, pinyins_train, words_test, pinyins_test = load_and_convert_pinyin(LEXICON_FILE, PINYIN_CACHE_FILE)
    if not words_train: return
    
    logging.info(f"Training data size: {len(words_train)}")
    logging.info(f"Test data size: {len(words_test)}")
    
    # Train the model using the training data
    weights_global = train_weights(pinyins_train)
    if weights_global is None: logging.error("Weight training failed, cannot proceed."); return
    
    logging.info("\n--- Phase Two: Start HPFS Index Hyperparameter Optimization ---")
    
    temp_dataset = SelfSupervisedPinyinDataset(pinyins_train)
    sample_indices = random.sample(range(len(pinyins_train)), min(len(pinyins_train), EVAL_SAMPLE_SIZE))
    sample_queries_global = [(temp_dataset.create_hard_negative(pinyins_train[i]), i) for i in sample_indices]
    
    evaluation_history = []

    @use_named_args(SEARCH_SPACE)
    def objective_function(**params):
        k, threshold = params['CLUSTER_K'], params['SPLIT_THRESHOLD']
        index_tree = build_index_recursive_kmedoids(pinyins_train, list(range(len(pinyins_train))), k, threshold, weights_global)
        total_search_time, total_recall = 0, 0
        for query_pinyin, original_index in sample_queries_global:
            start_search = time.time()
            search_results_indices = search_index_kmedoids(query_pinyin, index_tree, pinyins_train, weights_global, k_neighbors=EVAL_TOP_K)
            total_search_time += (time.time() - start_search)
            if original_index in search_results_indices: total_recall += 1
        avg_search_time_ms = (total_search_time / len(sample_queries_global)) * 1000 if sample_queries_global else 0
        recall_rate = total_recall / len(sample_queries_global) if sample_queries_global else 0
        evaluation_history.append({'params': params, 'recall': recall_rate, 'latency': avg_search_time_ms})
        all_latencies = [res['latency'] for res in evaluation_history]
        min_lat, max_lat = min(all_latencies), max(all_latencies)
        norm_lat = (avg_search_time_ms - min_lat) / (max_lat - min_lat) if (max_lat - min_lat) > 1e-6 else 0
        score = recall_rate * (1 - norm_lat)
        return -score

    result = gp_minimize(func=objective_function, dimensions=SEARCH_SPACE, n_calls=N_OPTIMIZATION_CALLS, random_state=42, n_jobs=-1)
    
    best_score, best_params = -1, None
    high_recall_candidates = [res for res in evaluation_history if res['recall'] >= 0.95]
    if high_recall_candidates:
        logging.info(f"\nIn {len(high_recall_candidates)} candidates with recall >= 95%, looking for the fastest...")
        best_candidate = min(high_recall_candidates, key=lambda x: x['latency'])
        best_params = best_candidate['params']
    else:
        logging.warning("Warning: No candidates found with recall >= 95%, will choose the best overall score.")
        for res in evaluation_history:
            all_latencies = [h['latency'] for h in evaluation_history]
            min_lat, max_lat = min(all_latencies), max(all_latencies)
            norm_lat = (res['latency'] - min_lat) / (max_lat - min_lat) if (max_lat - min_lat) > 1e-6 else 0
            score = res['recall'] * (1 - norm_lat)
            if score > best_score: best_score = score; best_params = res['params']

    best_perf = [res for res in evaluation_history if res['params'] == best_params][0]
    logging.info(f"\n--- Automated Optimization Complete ---\nBest parameter set found: {best_params}\nCorresponding performance: Recall={best_perf['recall']:.2%}, Latency={best_perf['latency']:.4f}ms")
    
    logging.info("Building final index with best parameters...")
    final_k, final_threshold = int(best_params['CLUSTER_K']), int(best_params['SPLIT_THRESHOLD'])
    final_index_tree = build_index_recursive_kmedoids(pinyins_train, list(range(len(pinyins_train))), final_k, final_threshold, weights_global)
    
    def add_words_to_leafs(node):
        if node.get('is_leaf', False):
            node['words'] = [words_train[i] for i in node['word_indices']]; del node['word_indices']
        elif 'children' in node:
            for child in node.get('children', []): add_words_to_leafs(child)
    
    add_words_to_leafs(final_index_tree)

    logging.info(f"Saving optimal index to: {OPTIMAL_INDEX_FILE}")
    with open(OPTIMAL_INDEX_FILE, 'w', encoding='utf-8') as f: json.dump(final_index_tree, f, ensure_ascii=False, indent=2)
    logging.info("--- All tasks completed ---")

if __name__ == '__main__':
    main()