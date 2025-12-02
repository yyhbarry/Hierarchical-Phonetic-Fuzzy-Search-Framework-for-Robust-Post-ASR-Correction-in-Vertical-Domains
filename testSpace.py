import os
import json
import logging
import random
import time
import numpy as np
from pypinyin import pinyin, Style
from tqdm import tqdm
from functools import lru_cache

# --- 1. 全局配置区域 ---
# --- 输入文件路径 ---
OPTIMAL_INDEX_FILE = '/root/autodl-tmp/hpfs_index_gpu_medoids_beam.json'
OPTIMAL_WEIGHTS_FILE = '/root/autodl-tmp/Results/pinyin_distance_weights_ultimate.json'
LEXICON_FILE = '/root/autodl-tmp/paraformer/iic/speech_paraformer-large-contextual_asr_nat-zh-cn-16k-common-vocab8404/example/hotword.txt'
PINYIN_CACHE_FILE = '/root/autodl-tmp/pinyin_cache_gpu_medoids.json'

# --- 输出文件路径 ---
LOG_FILE = '/root/log/hpfs_index_evaluation.log'
REPORT_FILE = '/root/autodl-tmp/Results/hpfs_index_gpu_medoids_beam.txt'

# --- 评测配置 ---
EVAL_SAMPLE_SIZE = 2000  # 使用更多的样本进行评测
EVAL_TOP_K_LIST = [1, 3, 5, 10] # 评估 Top-1, Top-3, Top-5, Top-10的召回率

# --- 日志配置 ---
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s', handlers=[logging.FileHandler(LOG_FILE, mode='w', encoding='utf-8'), logging.StreamHandler()])

# --- 2. 核心功能函数 (与构建脚本保持一致) ---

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

def create_hard_negative(syllables):
    if not syllables: return syllables
    modified = list(syllables)
    for _ in range(random.randint(1, min(2, len(syllables)))):
        idx = random.randint(0, len(modified) - 1)
        i, f, t = split_syllable(modified[idx])
        choice = random.random()
        if choice < 0.5:
            for f_set in FUZZY_INITIALS:
                if i in f_set: new_i = list(f_set - {i})[0]; modified[idx] = new_i + f + t; break
        elif choice < 0.8:
            for f_set in FUZZY_FINALS:
                if f in f_set: new_f = list(f_set - {f})[0]; modified[idx] = i + new_f + t; break
        else:
            new_t = str((int(t) % 4) + 1); modified[idx] = i + f + new_t
    return tuple(modified)

# --- 3. 搜索与评测函数 ---

def search_index_kmedoids(pinyin_syllables, index_tree, all_pinyins_syllables, weights, k_neighbors):
    weights_tuple = tuple(sorted(weights.items()))
    current_node = index_tree
    while not current_node.get('is_leaf', False):
        children = current_node.get('children')
        if not children: break
        distances = [calculate_pinyin_distance_cached(pinyin_syllables, all_pinyins_syllables[child['center_pinyin_index']], weights_tuple) for child in children]
        current_node = children[np.argmin(distances)]
    leaf_indices = [idx for idx, word in enumerate(current_node['words'])] # 这里需要获取叶子节点的原始索引
    leaf_word_map = {word: all_pinyins_syllables.index(get_pinyin_syllables(word)) for word in current_node['words']}
    leaf_indices = list(leaf_word_map.values())
    
    if not leaf_indices: return []
    distances = [(idx, calculate_pinyin_distance_cached(pinyin_syllables, all_pinyins_syllables[idx], weights_tuple)) for idx in leaf_indices]
    distances.sort(key=lambda x: x[1])
    return [idx for idx, dist in distances[:k_neighbors]]

def search_brute_force(pinyin_syllables, all_pinyins_syllables, weights, k_neighbors):
    weights_tuple = tuple(sorted(weights.items()))
    distances = [(i, calculate_pinyin_distance_cached(pinyin_syllables, p_s, weights_tuple)) for i, p_s in enumerate(all_pinyins_syllables)]
    distances.sort(key=lambda x: x[1])
    return [idx for idx, dist in distances[:k_neighbors]]

def evaluate_search_strategy(strategy_func, query_set, *args):
    """通用评测函数"""
    total_time = 0
    recall_counts = {k: 0 for k in EVAL_TOP_K_LIST}
    
    for query_pinyin, original_index in tqdm(query_set, desc=f"评测 {strategy_func.__name__}"):
        start_time = time.time()
        results = strategy_func(query_pinyin, *args)
        total_time += (time.time() - start_time)
        
        for k in EVAL_TOP_K_LIST:
            if original_index in results[:k]:
                recall_counts[k] += 1
                
    avg_latency_ms = (total_time / len(query_set)) * 1000
    recall_rates = {f"Recall@{k}": count / len(query_set) for k, count in recall_counts.items()}
    
    return avg_latency_ms, recall_rates

# --- 4. 主执行逻辑 ---
def main():
    logging.info("--- 开始HPFS索引性能评测 ---")

    # 1. 加载所有资源
    logging.info("正在加载资源...")
    try:
        with open(OPTIMAL_INDEX_FILE, 'r', encoding='utf-8') as f:
            index_tree = json.load(f)
        with open(OPTIMAL_WEIGHTS_FILE, 'r', encoding='utf-8') as f:
            weights = json.load(f)
        words, pinyins_syllables = load_and_convert_pinyin(LEXICON_FILE, PINYIN_CACHE_FILE)
    except Exception as e:
        logging.error(f"加载资源失败: {e}"); return
    
    logging.info("资源加载完成。")

    # 2. 生成评测查询集
    logging.info(f"正在生成 {EVAL_SAMPLE_SIZE} 条评测查询...")
    sample_indices = random.sample(range(len(pinyins_syllables)), min(len(pinyins_syllables), EVAL_SAMPLE_SIZE))
    
    # 简单查询集: 正确的拼音
    easy_queries = [(pinyins_syllables[i], i) for i in sample_indices]
    # 困难查询集: 经过模糊音扰动的拼音
    hard_queries = [(create_hard_negative(pinyins_syllables[i]), i) for i in sample_indices]

    # 3. 执行评测
    results = {}
    
    logging.info("\n--- 评测【困难查询】(模拟ASR错误) ---")
    results['Hard_HPFS'] = evaluate_search_strategy(search_index_kmedoids, hard_queries, index_tree, pinyins_syllables, weights, max(EVAL_TOP_K_LIST))
    results['Hard_BruteForce'] = evaluate_search_strategy(search_brute_force, hard_queries, pinyins_syllables, weights, max(EVAL_TOP_K_LIST))
    
    logging.info("\n--- 评测【简单查询】(精确查找) ---")
    results['Easy_HPFS'] = evaluate_search_strategy(search_index_kmedoids, easy_queries, index_tree, pinyins_syllables, weights, max(EVAL_TOP_K_LIST))
    results['Easy_BruteForce'] = evaluate_search_strategy(search_brute_force, easy_queries, pinyins_syllables, weights, max(EVAL_TOP_K_LIST))

    # 4. 生成并保存报告
    report = []
    report.append("="*60)
    report.append("          HPFS 索引性能评测报告")
    report.append("="*60)
    
    for query_type in ["Hard", "Easy"]:
        report.append(f"\n--- 查询类型: {'困难查询 (模拟ASR错误)' if query_type == 'Hard' else '简单查询 (精确查找)'} ---")
        
        hpfs_latency, hpfs_recalls = results[f'{query_type}_HPFS']
        bf_latency, bf_recalls = results[f'{query_type}_BruteForce']
        
        speedup = bf_latency / hpfs_latency if hpfs_latency > 0 else float('inf')
        
        report.append("\n**性能对比:**")
        report.append(f"  - 全局暴力搜索 (Baseline): {bf_latency:.4f} ms/查询")
        report.append(f"  - HPFS索引搜索 (我们的方法): {hpfs_latency:.4f} ms/查询")
        report.append(f"  - **性能提升倍数: {speedup:.2f} 倍**")
        
        report.append("\n**效果对比 (召回率):**")
        report.append(f"  {'Metric':<12} | {'HPFS索引':<12} | {'全局搜索':<12}")
        report.append(f"  {'-'*12} | {'-'*12} | {'-'*12}")
        for k in EVAL_TOP_K_LIST:
            recall_key = f"Recall@{k}"
            report.append(f"  {recall_key:<12} | {hpfs_recalls[recall_key]:<12.2%} | {bf_recalls[recall_key]:<12.2%}")
    
    report.append("\n" + "="*60)
    final_report = "\n".join(report)
    
    logging.info(f"\n{final_report}")
    with open(REPORT_FILE, 'w', encoding='utf-8') as f:
        f.write(final_report)
    logging.info(f"评测报告已保存到: {REPORT_FILE}")

if __name__ == '__main__':
    main()