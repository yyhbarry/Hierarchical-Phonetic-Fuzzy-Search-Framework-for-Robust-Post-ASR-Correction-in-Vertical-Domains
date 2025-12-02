import os
import pandas as pd
from tqdm import tqdm
import jiwer
import jieba
import ahocorasick
import numpy as np
from sklearn.model_selection import train_test_split

# --- 1. Global Path Configuration ---
BASE_DIR = '/root/autodl-tmp'
RESULTS_DIR = os.path.join(BASE_DIR, 'Results')
DATA_DIR = os.path.join(BASE_DIR, 'paraformer/iic/speech_paraformer-large-contextual_asr_nat-zh-cn-16k-common-vocab8404/example')

# Input Files
FULL_GROUND_TRUTH_CSV = os.path.join(BASE_DIR, 'combined_filtered_sentences.csv')
HOTWORD_LEXICON_FILE = os.path.join(DATA_DIR, 'hotword.txt')

# Files to be Evaluated
PARA_HYP_CSV = os.path.join(RESULTS_DIR, 'paraformer.csv')
PARA_HW_HYP_CSV = os.path.join(RESULTS_DIR, 'paraformer_hotword.csv')

# Output Files
DEV_SET_FILE = os.path.join(RESULTS_DIR, 'development_set_80.csv')
TEST_SET_FILE = os.path.join(RESULTS_DIR, 'test_set_20.csv')
PARA_REPORT_TXT = os.path.join(RESULTS_DIR, 'paraformer_baseline_report.txt')
PARA_HW_REPORT_TXT = os.path.join(RESULTS_DIR, 'paraformer_hotword_baseline_report.txt')

# Configuration
TEST_SET_SIZE = 0.2
RANDOM_SEED = 42

# --- 2. Core Helper Functions ---
def build_term_automaton(lexicon_path):
    A = ahocorasick.Automaton()
    try:
        with open(lexicon_path, 'r', encoding='utf-8') as f:
            for line in f:
                term = line.strip()
                if term: A.add_word(term, term)
        A.make_automaton()
        print(f"Successfully loaded {len(A)} terms.")
        return A
    except FileNotFoundError:
        print(f"Error: Term lexicon not found: {lexicon_path}"); return None

def calculate_metrics(ground_truth_list, hypothesis_list, term_automaton):
    metrics = {}
    gt = [str(s) for s in ground_truth_list]
    hyp = [str(s) for s in hypothesis_list]
    
    gt_words = [" ".join(jieba.cut(s)) for s in gt]
    hyp_words = [" ".join(jieba.cut(s)) for s in hyp]
    
    metrics['WER'] = jiwer.wer(gt_words, hyp_words)
    metrics['CER'] = jiwer.cer(gt, hyp)
    
    correct_sentences = sum(1 for g, h in zip(gt, hyp) if g == h)
    metrics['SER'] = (len(gt) - correct_sentences) / len(gt) if gt else 0
    
    tp, fp, fn = 0, 0, 0
    for g, h in zip(gt, hyp):
        gt_terms = set(term for _, term in term_automaton.iter(g))
        hyp_terms = set(term for _, term in term_automaton.iter(h))
        tp += len(gt_terms.intersection(hyp_terms))
        fp += len(hyp_terms.difference(gt_terms))
        fn += len(gt_terms.difference(hyp_terms))
    
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    metrics['Term Precision'] = precision
    metrics['Term Recall'] = recall
    metrics['Term F1-Score'] = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
    return metrics

def format_report(metrics, scenario_name):
    report = ["="*50, f"      Performance Evaluation Report for {scenario_name}", "="*50]
    report.append(f"\n1. Accuracy Metrics:")
    report.append(f"  - Word Error Rate (WER): {metrics['WER']:.2%}")
    report.append(f"  - Character Error Rate (CER): {metrics['CER']:.2%}")
    report.append(f"  - Sentence Error Rate (SER): {metrics['SER']:.2%}")
    report.append("\n2. Domain Term Accuracy:")
    report.append(f"  - Term Precision: {metrics['Term Precision']:.4f}")
    report.append(f"  - Term Recall:    {metrics['Term Recall']:.4f}")
    report.append(f"  - Term F1-Score:   {metrics['Term F1-Score']:.4f}  <-- (Core Metric)")
    report.append("\n" + "="*50)
    return "\n".join(report)

# --- 3. Main Execution Logic ---
if __name__ == '__main__':
    os.makedirs(RESULTS_DIR, exist_ok=True)
    print("Loading common resources...")
    jieba.initialize()
    term_automaton = build_term_automaton(HOTWORD_LEXICON_FILE)
    
    print("\n--- Step 1: Performing dataset split (80% dev, 20% test) ---")
    try:
        full_df = pd.read_csv(FULL_GROUND_TRUTH_CSV, header=None, names=['sentence'])
        full_df = full_df.dropna()
        
        dev_df, test_df = train_test_split(full_df, test_size=TEST_SET_SIZE, random_state=RANDOM_SEED)
        
        dev_df.to_csv(DEV_SET_FILE, index=True, header=True, encoding='utf-8-sig')
        test_df.to_csv(TEST_SET_FILE, index=True, header=True, encoding='utf-8-sig')
        
        print(f"Dataset split complete: Dev set {len(dev_df)} rows, Test set {len(test_df)} rows.")
        print(f"Development set saved to: {DEV_SET_FILE}")
        print(f"Test set saved to: {TEST_SET_FILE}")
        
        test_indices = test_df.index.tolist()
        test_ground_truth = test_df['sentence'].tolist()

    except Exception as e:
        print(f"Dataset splitting failed: {e}"); exit()

    print("\n--- Step 2: Re-evaluating baselines on the 20% test set ---")

    baselines_to_evaluate = {
        "Paraformer (No Hotwords) Baseline": {
            "hypothesis_file": PARA_HYP_CSV,
            "report_file": PARA_REPORT_TXT
        },
        "Paraformer (With Hotwords) Baseline": {
            "hypothesis_file": PARA_HW_HYP_CSV,
            "report_file": PARA_HW_REPORT_TXT
        }
    }

    for scenario, paths in baselines_to_evaluate.items():
        print(f"\n--- Evaluating: {scenario} ---")
        
        try:
            full_hyp_df = pd.read_csv(paths['hypothesis_file'], header=None, names=['sentence'])
            
            test_hyp_df = full_hyp_df.loc[test_indices]
            hypothesis_sentences = test_hyp_df['sentence'].tolist()
            
            if len(test_ground_truth) != len(hypothesis_sentences):
                print(f"Error: Mismatch in number of rows for {scenario}. GT: {len(test_ground_truth)}, Hyp: {len(hypothesis_sentences)}")
                continue
            
            print(f"Successfully filtered {len(hypothesis_sentences)} test samples. Calculating metrics...")
            metrics_results = calculate_metrics(test_ground_truth, hypothesis_sentences, term_automaton)
            report_string = format_report(metrics_results, scenario)
            
            with open(paths['report_file'], 'w', encoding='utf-8') as f:
                f.write(report_string)
            print(f"Evaluation report saved to: {paths['report_file']}")
            print(report_string)

        except FileNotFoundError:
            print(f"Warning: Hypothesis file not found: {paths['hypothesis_file']}. Skipping this scenario.")
        except Exception as e:
            print(f"An error occurred while processing {scenario}: {e}")

    print("\nAll baseline evaluation tasks are complete.")
    print("You can now use 'development_set_80.csv' for all training and tuning,")
    print("and use 'test_set_20.csv' to evaluate your final model.")