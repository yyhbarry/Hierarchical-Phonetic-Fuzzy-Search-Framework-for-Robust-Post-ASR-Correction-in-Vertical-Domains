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
from functools import lru_cache
import heapq

# --- 1. Global Configuration ---
BASE_DIR = '/root/autodl-tmp'
RESULTS_DIR = os.path.join(BASE_DIR, 'Results')

# Input Paths
LEXICON_FILE = '/root/autodl-tmp/paraformer/iic/speech_paraformer-large-contextual_asr_nat-zh-cn-16k-common-vocab8404/example/hotword.txt'
TRAIN_SET_CSV = os.path.join(RESULTS_DIR, 'development_set_80.csv')

# Cache and Output Paths
PINYIN_CACHE_FILE = '/root/autodl-tmp/pinyin_cache_heuristic.json'
LOG_FILE = '/root/log/heuristic_index_build.log'
OPTIMAL_WEIGHTS_FILE = '/root/autodl-tmp/Results/pinyin_distance_weights_ultimate.json'
HEURISTIC_INDEX_FILE = '/root/autodl-tmp/hpfs_index_heuristic.json'

# Indexing Hyperparameters
CLUSTER_K = 8
SPLIT_THRESHOLD = 500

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

# --- 3. Core Helper Functions ---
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

@lru_cache(maxsize=None)
def calculate_pinyin_distance_cached(p1_tuple, p2_tuple, weights_tuple):
    weights = dict(weights_tuple)
    dist = weights['w_len'] * abs(len(p1_tuple) - len(p2_tuple))
    for i in range(min(len(p1_tuple), len(p2_tuple))):
        i1, f1, t1 = split_syllable(p1_tuple[i]); i2, f2, t2 = split_syllable(p2_tuple[i])
        if t1 != t2: dist += weights['w_tone']
        if i1 != i2:
            if not i1 or not i2: dist += weights['w_initial_empty']
            elif frozenset({i1, i2}) in FUZZY_INITIALS: dist += weights['w_initial_fuzzy']
            else: dist += weights['w_initial_nonfuzzy']
        if f1 != f2:
            if frozenset({f1, f2}) in FUZZY_FINALS: dist += weights['w_final_fuzzy']
            else: dist += weights['w_final_nonfuzzy']
    return dist

def build_index_heuristic(pinyins_syllables, word_indices, k, threshold, weights, depth=0, max_depth=10):
    num_words = len(word_indices)
    pbar = tqdm(total=k, desc=f"Building node at depth {depth} (size: {num_words})", leave=False)
    if num_words <= threshold or depth >= max_depth:
        pbar.close(); return {"is_leaf": True, "word_indices": word_indices}
    weights_tuple = tuple(sorted(weights.items()))
    if num_words < k:
        pbar.close(); return {"is_leaf": True, "word_indices": word_indices}
    
    max_dist = -1; center_indices = []
    pbar.set_description(f"Depth {depth}: Finding initial centers")
    # Sample to speed up initial center finding, but only if the subset is large
    sample_pool = word_indices if len(word_indices) <= 400 else random.sample(word_indices, 400)
    for i in range(len(sample_pool)):
        for j in range(i + 1, len(sample_pool)):
            idx1, idx2 = sample_pool[i], sample_pool[j]
            dist = calculate_pinyin_distance_cached(pinyins_syllables[idx1], pinyins_syllables[idx2], weights_tuple)
            if dist > max_dist:
                max_dist = dist; center_indices = [idx1, idx2]
    
    if not center_indices and num_words >= 2:
        center_indices = word_indices[:2] # Fallback if sampling fails
    elif not center_indices:
        pbar.close(); return {"is_leaf": True, "word_indices": word_indices}

    pbar.update(2)
    
    while len(center_indices) < k:
        pbar.set_description(f"Depth {depth}: Finding center {len(center_indices)+1}/{k}")
        max_sum_dist, next_center = -1, -1
        non_center_indices = [idx for idx in word_indices if idx not in center_indices]
        # Sample to speed up next center finding
        sample_pool = non_center_indices if len(non_center_indices) <= 500 else random.sample(non_center_indices, 500)
        for idx in sample_pool:
            sum_dist = sum(calculate_pinyin_distance_cached(pinyins_syllables[idx], pinyins_syllables[c_idx], weights_tuple) for c_idx in center_indices)
            if sum_dist > max_sum_dist:
                max_sum_dist = sum_dist; next_center = idx
        if next_center != -1:
            center_indices.append(next_center); pbar.update(1)
        else: break
            
    pbar.set_description(f"Depth {depth}: Assigning members")
    clusters = [[] for _ in range(len(center_indices))]
    for idx in word_indices:
        distances = [calculate_pinyin_distance_cached(pinyins_syllables[idx], pinyins_syllables[c_idx], weights_tuple) for c_idx in center_indices]
        clusters[np.argmin(distances)].append(idx)
    pbar.close()
    
    children = []
    for i, cluster_indices in enumerate(clusters):
        if not cluster_indices: continue
        child_node = build_index_heuristic(pinyins_syllables, cluster_indices, k, threshold, weights, depth + 1, max_depth)
        child_node['center_pinyin_index'] = center_indices[i]
        children.append(child_node)
    return {"is_leaf": False, "children": children}

# --- 4. Main Execution Logic ---
def main():
    # Load the full vocabulary for index building
    words_global, pinyins_syllables_global = load_and_convert_pinyin(LEXICON_FILE, PINYIN_CACHE_FILE)
    if not words_global: return
    
    try:
        with open(OPTIMAL_WEIGHTS_FILE, 'r', encoding='utf-8') as f:
            weights_global = json.load(f)
        logging.info(f"Successfully loaded pre-trained weights from {OPTIMAL_WEIGHTS_FILE}.")
    except Exception as e:
        logging.error(f"Failed to load weights file: {e}. Using default weights.")
        # Define a default weight structure if file fails
        weights_global = { 'w_len': 7.0, 'w_tone': 3.0, 'w_initial_fuzzy': 2.0, 'w_initial_nonfuzzy': 6.0, 'w_final_fuzzy': 2.0, 'w_final_nonfuzzy': 6.0, 'w_initial_empty': 6.0 }
    
    logging.info(f"Using weights: {weights_global}")
    logging.info(f"Using build parameters: K={CLUSTER_K}, Threshold={SPLIT_THRESHOLD}")
    
    logging.info("\n--- Starting index construction using heuristic strategy on full lexicon ---")
    # Build the index on the complete set of words (100%)
    final_index_tree = build_index_heuristic(pinyins_syllables_global, list(range(len(words_global))), CLUSTER_K, SPLIT_THRESHOLD, weights_global)
    
    def add_words_to_leafs(node):
        if node.get('is_leaf', False):
            node['words'] = [words_global[i] for i in node['word_indices']]; del node['word_indices']
        elif 'children' in node:
            for child in node.get('children', []): add_words_to_leafs(child)
    
    add_words_to_leafs(final_index_tree)

    logging.info(f"\nSaving final index to: {HEURISTIC_INDEX_FILE}")
    with open(HEURISTIC_INDEX_FILE, 'w', encoding='utf-8') as f:
        json.dump(final_index_tree, f, ensure_ascii=False, indent=2)
    logging.info("--- All tasks complete ---")

if __name__ == '__main__':
    main()