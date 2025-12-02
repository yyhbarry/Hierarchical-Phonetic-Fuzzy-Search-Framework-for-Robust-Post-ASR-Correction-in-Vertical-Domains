import os
import json
import logging
import random
import time

# ====== GPU / RAPIDS相关（不依赖rmm/不用cuML）======
import cupy as cp

# ====== 其他依赖 ======
import numpy as np
from pypinyin import pinyin, Style
from tqdm import tqdm
from skopt import gp_minimize
from skopt.space import Integer
from skopt.utils import use_named_args
from functools import lru_cache

# -----------------------------
# Global paths and default configuration
# -----------------------------
LEXICON_FILE = '/root/autodl-tmp/paraformer/iic/speech_paraformer-large-contextual_asr_nat-zh-cn-16k-common-vocab8404/example/hotword.txt'
PINYIN_CACHE_FILE = '/root/autodl-tmp/pinyin_cache_gpu_medoids.json'
LOG_FILE = '/root/log/hpfs_gpu_medoids_beam.log'
OPTIMAL_WEIGHTS_FILE = '/root/autodl-tmp/Results/pinyin_distance_weights_ultimate.json'
OPTIMAL_INDEX_FILE = '/root/autodl-tmp/hpfs_index_gpu_medoids_beam.json'
DEVELOPMENT_SET_FILE = '/root/autodl-tmp/Results/development_set_80.csv'
TEST_SET_FILE = '/root/autodl-tmp/Results/test_set_20.csv'

# --- Hyperparameters ---
SEARCH_SPACE = [
    Integer(4, 10, name='CLUSTER_K'),
    Integer(1500, 2500, name='SPLIT_THRESHOLD'),
    Integer(5, 8, name='BEAM_WIDTH')
]
N_OPTIMIZATION_CALLS = 80
TREE_MAX_DEPTH = 10

KMEDOIDS_ITERS = 7
SEED_SAMPLE_MAX = 4096
MEDOID_SAMPLE_MAX = 512

EVAL_TOP_K = 10
EVAL_SAMPLE_SIZE = 1000

SHOW_PROGRESS = True
ENABLE_AUTO_SHUTDOWN = True

GLOBAL_SEED = 42
random.seed(GLOBAL_SEED)
np.random.seed(GLOBAL_SEED)
cp.random.seed(GLOBAL_SEED)

# --- Logging configuration ---
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[logging.FileHandler(LOG_FILE, mode='w', encoding='utf-8'), logging.StreamHandler()]
)

# =========================
# GPU Memory Pool (CuPy)
# =========================
def _init_gpu_memory():
    try:
        pool = cp.get_default_memory_pool()
        _ = cp.empty((1,), dtype=cp.float32)  # Warm up
        logging.info(
            f"CuPy memory pool ready. used={pool.used_bytes()/1e9:.2f}GB, total={pool.total_bytes()/1e9:.2f}GB"
        )
    except Exception as e:
        logging.warning(f"CuPy memory pool init warning: {e}")

# --- Pinyin processing and fuzzy phoneme definitions ---
FUZZY_INITIALS = {frozenset(p) for p in [
    ('z', 'zh'), ('c', 'ch'), ('s', 'sh'), ('r', 'l'), ('n', 'l'),
    ('f', 'h'), ('p', 'b'), ('t', 'd'), ('k', 'g'), ('q', 'j'), ('m', 'b')
]}
FUZZY_FINALS = {frozenset(p) for p in [
    ('an', 'ang'), ('en', 'eng'), ('in', 'ing'), ('ian', 'iang'),
    ('uan', 'uang'), ('ie', 'ue'), ('ua', 'uai'), ('i', 'u'),
    ('ei', 'ou'), ('a', 'ia')
]}

@lru_cache(maxsize=None)
def get_pinyin_syllables(text):
    return tuple(p[0] for p in pinyin(text, style=Style.TONE3, errors='ignore'))

@lru_cache(maxsize=None)
def split_syllable(syllable):
    syllable = syllable.strip()
    tone = '0'
    initial = ''
    if not syllable:
        return '', '', tone
    if syllable[-1].isdigit():
        tone = syllable[-1]
        syllable = syllable[:-1]
    initials = ['zh', 'ch', 'sh', 'b', 'p', 'm', 'f', 'd', 't', 'n', 'l',
                'g', 'k', 'h', 'j', 'q', 'x', 'r', 'z', 'c', 's', 'y', 'w']
    for i in initials:
        if syllable.startswith(i):
            initial = i
            break
    return initial, syllable[len(initial):], tone

# --- Load and convert Pinyin ---
def load_and_convert_pinyin(lexicon_path, cache_path):
    if os.path.exists(cache_path):
        with open(cache_path, 'r', encoding='utf-8') as f:
            pinyin_data = json.load(f)
        return pinyin_data['words'], [tuple(p) for p in pinyin_data['pinyins_syllables']]
    words, pinyins_syllables = [], []
    with open(lexicon_path, 'r', encoding='utf-8') as f:
        for line in tqdm(f, desc="Loading and Converting Lexicon", disable=not SHOW_PROGRESS, dynamic_ncols=True):
            word = line.strip()
            if word:
                words.append(word)
                syllables = get_pinyin_syllables(word)
                pinyins_syllables.append(syllables)
    with open(cache_path, 'w', encoding='utf-8') as f:
        json.dump({'words': words, 'pinyins_syllables': pinyins_syllables}, f, ensure_ascii=False)
    return words, pinyins_syllables

# --- Split data into training and testing ---
def load_data_and_split(dev_file, test_file, pinyin_file):
    with open(dev_file, 'r', encoding='utf-8') as f:
        dev_words = [line.strip() for line in f.readlines()]
    with open(test_file, 'r', encoding='utf-8') as f:
        test_words = [line.strip() for line in f.readlines()]
    
    all_words, all_pinyins = load_and_convert_pinyin(pinyin_file, PINYIN_CACHE_FILE)

    dev_indices = [i for i, word in enumerate(all_words) if word in dev_words]
    test_indices = [i for i, word in enumerate(all_words) if word in test_words]

    # Train using 80% and test using 20%
    train_indices = dev_indices
    test_indices = test_indices

    train_words = [all_words[i] for i in train_indices]
    train_pinyins = [all_pinyins[i] for i in train_indices]
    test_words = [all_words[i] for i in test_indices]
    test_pinyins = [all_pinyins[i] for i in test_indices]

    return train_words, train_pinyins, test_words, test_pinyins

# ===========================
# Main Execution Flow
# ===========================
def main():
    _init_gpu_memory()

    # Load and split data
    train_words, train_pinyins, test_words, test_pinyins = load_data_and_split(
        DEVELOPMENT_SET_FILE, TEST_SET_FILE, LEXICON_FILE
    )

    logging.info(f"Train data size: {len(train_words)}")
    logging.info(f"Test data size: {len(test_words)}")

    # Load pretrained weights if available
    try:
        with open(OPTIMAL_WEIGHTS_FILE, 'r', encoding='utf-8') as f:
            weights_global = json.load(f)
        logging.info(f"\n--- Successfully loaded weights from {OPTIMAL_WEIGHTS_FILE} ---")
    except Exception as e:
        logging.error(f"Failed to load weights: {e}. Exiting.")
        return

    # Build the pinyin symbol tables and encoding
    init2id, final2id, max_len_observed = _build_symbol_tables(train_pinyins)
    MAX_SYL = max(12, max_len_observed)
    fuzzy_init_adj_gpu, fuzzy_final_adj_gpu = _build_fuzzy_adjacency(init2id, final2id)
    enc_init_gpu, enc_final_gpu, enc_tone_gpu, enc_len_gpu = _encode_all_words_to_gpu(
        train_pinyins, init2id, final2id, MAX_SYL
    )

    # Use optimization to find best parameters
    evaluation_history = []
    opt_pbar = tqdm(total=N_OPTIMIZATION_CALLS, desc="BayesOpt", dynamic_ncols=True, disable=not SHOW_PROGRESS)

    def build_index_wrapper(indices, k, th, build_pbar):
        return build_index_recursive_medoids(
            train_pinyins, indices, k, th,
            enc_init_gpu, enc_final_gpu, enc_tone_gpu, enc_len_gpu,
            fuzzy_init_adj_gpu, fuzzy_final_adj_gpu,
            weights_global, MAX_SYL, len(init2id), len(final2id),
            depth=0, max_depth=TREE_MAX_DEPTH, pbar=build_pbar
        )

    def search_wrapper(query_py, tree, k_neighbors, beam_width):
        return search_index_beam_gpu(
            query_py, tree, train_pinyins, weights_global, k_neighbors, beam_width,
            enc_init_gpu, enc_final_gpu, enc_tone_gpu, enc_len_gpu,
            fuzzy_init_adj_gpu, fuzzy_final_adj_gpu,
            init2id, final2id, MAX_SYL
        )

    @use_named_args(SEARCH_SPACE)
    def objective_function_with_wrappers(**params):
        k = int(params['CLUSTER_K'])
        threshold = int(params['SPLIT_THRESHOLD'])
        beam_width = int(params['BEAM_WIDTH'])
        key = (k, threshold)

        build_total_est = max(1, (len(train_pinyins) // max(threshold, 1)) * 2)
        build_pbar = tqdm(total=build_total_est, desc=f"BuildTree k={k} th={threshold}", leave=False,
                          dynamic_ncols=True, disable=not SHOW_PROGRESS)
        if key not in index_cache:
            index_cache[key] = build_index_wrapper(
                list(range(len(train_pinyins))), k, threshold, build_pbar
            )
        index_tree = index_cache[key]
        build_pbar.close()

        eval_pbar = tqdm(total=len(test_pinyins), desc=f"Eval k={k} th={threshold} bw={beam_width}", leave=False,
                         dynamic_ncols=True, disable=not SHOW_PROGRESS)

        total_search_time, total_recall = 0.0, 0
        for query_pinyin, original_index in sample_queries_global:
            t0 = time.time()
            res_idx = search_wrapper(query_pinyin, index_tree, EVAL_TOP_K, beam_width)
            total_search_time += (time.time() - t0)
            if original_index in res_idx:
                total_recall += 1
            eval_pbar.update(1)
        eval_pbar.close()

        avg_ms = (total_search_time / len(sample_queries_global)) * 1000 if sample_queries_global else 0.0
        recall_rate = total_recall / len(sample_queries_global) if sample_queries_global else 0.0

        evaluation_history.append({'params': params, 'recall': recall_rate, 'latency': avg_ms})

        all_lat = [res['latency'] for res in evaluation_history if res['latency'] is not None]
        min_lat, max_lat = (min(all_lat), max(all_lat)) if all_lat else (avg_ms, avg_ms)
        norm_lat = (avg_ms - min_lat) / (max_lat - min_lat + 1e-9)
        score = 0.95 * recall_rate - 0.05 * (norm_lat if np.isfinite(norm_lat) else 0.0)

        opt_pbar.update(1)
        opt_pbar.set_postfix_str(f"recall={recall_rate:.3f}, lat(ms)={avg_ms:.2f}")
        return -score

    result = gp_minimize(func=objective_function_with_wrappers, dimensions=SEARCH_SPACE,
                         n_calls=N_OPTIMIZATION_CALLS, random_state=GLOBAL_SEED)
    opt_pbar.close()

    best = None
    for res in evaluation_history:
        if best is None:
            best = res
            continue
        if (res['recall'] > best['recall']) or \
           (abs(res['recall'] - best['recall']) < 1e-9 and res['latency'] < best['latency']):
            best = res

    best_params = best['params']
    best_perf = best
    logging.info(
        f"\n--- Automated Optimization Complete ---\nBest parameters: {best_params}\n"
        f"Performance: Recall={best_perf['recall']:.2%}, Latency={best_perf['latency']:.4f} ms"
    )

    logging.info("Building final index with best parameters...")
    final_k = int(best_params['CLUSTER_K'])
    final_th = int(best_params['SPLIT_THRESHOLD'])
    final_build_total_est = max(1, (len(train_pinyins) // max(final_th, 1)) * 2)
    final_build_pbar = tqdm(total=final_build_total_est, desc=f"BuildTree final k={final_k} th={final_th}",
                            dynamic_ncols=True, disable=not SHOW_PROGRESS)

    final_index_tree = build_index_wrapper(
        list(range(len(train_pinyins))), final_k, final_th, final_build_pbar
    )
    final_build_pbar.close()

    def _collect_ids(node, bag):
        if node.get("is_leaf", False):
            for x in node.get("word_indices", []):
                bag.add(int(x))
        else:
            for ch in node.get("children", []):
                _collect_ids(ch, bag)

    all_ids = set()
    _collect_ids(final_index_tree, all_ids)
    N = len(train_pinyins)
    missing = set(range(N)) - all_ids
    out_of_range = [i for i in all_ids if i < 0 or i >= N]
    if len(all_ids) != N or missing or out_of_range:
        logging.warning(f"[SANITY] index coverage mismatch: covered={len(all_ids)}/{N}, "
                        f"missing={len(missing)}, out_of_range={len(out_of_range)}")
    else:
        logging.info("[SANITY] index coverage OK: each word appears in exactly one leaf.")

    def add_words_to_leafs(node):
        if node.get('is_leaf', False):
            node['words'] = [train_words[i] for i in node['word_indices']]
        elif 'children' in node:
            for child in node['children']:
                add_words_to_leafs(child)

    add_words_to_leafs(final_index_tree)

    logging.info(f"Saving optimal index to: {OPTIMAL_INDEX_FILE}")
    with open(OPTIMAL_INDEX_FILE, 'w', encoding='utf-8') as f:
        json.dump(final_index_tree, f, ensure_ascii=False)
    logging.info("--- All tasks completed ---")

    shutdown_server("All optimization tasks have been successfully completed.")

if __name__ == '__main__':
    main()