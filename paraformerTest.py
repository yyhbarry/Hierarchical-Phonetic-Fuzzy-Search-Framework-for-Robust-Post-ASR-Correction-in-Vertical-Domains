import os
import time
import torch
import torchaudio
import pandas as pd
from tqdm import tqdm
from datetime import datetime
import jiwer
import jieba
import ahocorasick
from funasr import AutoModel
import numpy as np

# --- 1. Global Path Configuration ---
BASE_DIR = '/root/autodl-tmp'
RESULTS_DIR = os.path.join(BASE_DIR, 'Results')
LOG_DIR = '/root/log'

# Model and Data Paths
MODEL_PATH = '/root/autodl-tmp/paraformer/iic/speech_paraformer-large-contextual_asr_nat-zh-cn-16k-common-vocab8404'
AUDIO_DATA_DIR = '/root/autodl-tmp/audio_data'
HOTWORD_LEXICON_FILE = os.path.join(MODEL_PATH, 'example/hotword.txt')

# Define paths for split dataset files 
DEV_SET_CSV = os.path.join(RESULTS_DIR, 'development_set_80.csv')
TEST_SET_CSV = os.path.join(RESULTS_DIR, 'test_set_20.csv')

# Evaluation Hyperparameters
BATCH_SIZE = 32

# --- 2. Core Helper Functions ---
def build_term_automaton(lexicon_path):
    A = ahocorasick.Automaton()
    try:
        with open(lexicon_path, 'r', encoding='utf-8') as f:
            for line in f:
                term = line.strip()
                if term: A.add_word(term, term)
        A.make_automaton()
        print(f"Successfully loaded {len(A)} terms from {os.path.basename(lexicon_path)}.")
        return A
    except FileNotFoundError:
        print(f"Error: Lexicon file not found at: {lexicon_path}"); return None

def calculate_metrics(ground_truth_list, hypothesis_list, term_automaton):
    metrics = {}
    gt_clean = [str(s) for s in ground_truth_list]
    hyp_clean = [str(s) for s in hypothesis_list]
    
    # Use jiwer's built-in methods for WER and CER
    metrics['WER'] = jiwer.wer(gt_clean, hyp_clean)
    metrics['CER'] = jiwer.cer(gt_clean, hyp_clean)
    
    # Calculate SER manually
    correct_sentences = sum(1 for g, h in zip(gt_clean, hyp_clean) if g == h)
    metrics['SER'] = (len(gt_clean) - correct_sentences) / len(gt_clean) if gt_clean else 0
    
    tp, fp, fn = 0, 0, 0
    for gt_sent, hyp_sent in zip(gt_clean, hyp_clean):
        gt_terms = set(term for _, term in term_automaton.iter(gt_sent))
        hyp_terms = set(term for _, term in term_automaton.iter(hyp_sent))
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
    report = [f"{'='*40}", f"      Performance Evaluation Report for {scenario_name}", f"{'='*40}"]
    report.append(f"\n1. Accuracy Metrics:")
    report.append(f"  - Word Error Rate (WER): {metrics['WER']:.2%}")
    report.append(f"  - Character Error Rate (CER): {metrics['CER']:.2%}")
    report.append(f"  - Sentence Error Rate (SER): {metrics['SER']:.2%}")
    report.append("\n2. Domain Term Accuracy:")
    report.append(f"  - Precision: {metrics['Term Precision']:.4f}")
    report.append(f"  - Recall:    {metrics['Term Recall']:.4f}")
    report.append(f"  - F1-Score:   {metrics['Term F1-Score']:.4f}")
    report.append(f"\n{'='*40}")
    return "\n".join(report)

# --- 3. Main Evaluation Logic ---
def run_evaluation_scenario(scenario_name, hotwords_str, audio_files_to_test, ground_truth_to_test, term_automaton, inference_model):
    print(f"\n{'#'*20} Running Scenario: {scenario_name} {'#'*20}")

    scenario_key = "paraformer_hotword" if hotwords_str else "paraformer"
    output_csv_path = os.path.join(RESULTS_DIR, f'{scenario_key}.csv')
    log_filepath = os.path.join(LOG_DIR, f'{scenario_key}_log.csv')

    processed_count = 0
    if os.path.exists(output_csv_path):
        try:
            processed_df = pd.read_csv(output_csv_path, header=None) # 假设原始csv没有表头
            processed_count = len(processed_df)
            print(f"Found existing results file, {processed_count} items processed. Resuming.")
        except pd.errors.EmptyDataError:
             print("Results file is empty, starting from the beginning.")
             processed_count = 0
    
    if processed_count == 0:
        
        open(output_csv_path, 'w').close()

    tasks_to_run = audio_files_to_test[processed_count:]
            
    if not tasks_to_run:
        print("All audio files for this scenario's test set have been processed.")
    else:
        print(f"Need to process {len(tasks_to_run)} new audio files from the test set.")
        batches = [tasks_to_run[i:i + BATCH_SIZE] for i in range(0, len(tasks_to_run), BATCH_SIZE)]
        
        for batch in tqdm(batches, desc=f"Batch Recognition - {scenario_name}"):
            try:
                rec_results = inference_model.generate(input=batch, hotword=hotwords_str)
                hypotheses_batch = [res.get('text', '') for res in rec_results]
                pd.DataFrame(hypotheses_batch).to_csv(output_csv_path, mode='a', header=False, index=False, encoding='utf-8-sig')
            except Exception as e:
                print(f"\nError processing a batch: {e}")

    print("All recognition tasks complete, starting evaluation...")
    try:
        full_results_df = pd.read_csv(output_csv_path, header=None, names=['sentence'])
        hypotheses = full_results_df['sentence'].dropna().astype(str).tolist()
        
        aligned_ground_truth = ground_truth_to_test[:len(hypotheses)]
        if len(aligned_ground_truth) != len(hypotheses):
            print(f"Warning: Mismatch between ground truth ({len(aligned_ground_truth)}) and hypotheses ({len(hypotheses)}).")

        metrics = calculate_metrics(aligned_ground_truth, hypotheses, term_automaton)
        report_str = format_report(metrics, scenario_name)
        
        output_report_path = os.path.join(RESULTS_DIR, f'{scenario_key}Result.txt')
        with open(output_report_path, 'w', encoding='utf-8') as f:
            f.write(report_str)
        print(f"Evaluation report saved to: {output_report_path}")
        print(report_str)
    except Exception as e:
        print(f"Error during final evaluation: {e}")
        
if __name__ == '__main__':
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(LOG_DIR, exist_ok=True)

    print("Loading common resources...")
    jieba.initialize()
    term_automaton = build_term_automaton(HOTWORD_LEXICON_FILE)
    if term_automaton is None:
        exit()

    # Load and process dataset splits 
    try:
        print(f"Loading dataset splits from {DEV_SET_CSV} and {TEST_SET_CSV}...")
        # We only need the test set for this evaluation script
        test_df = pd.read_csv(TEST_SET_CSV)
        
        # Assuming the first column is the original index and the second is the sentence
        test_indices = test_df.iloc[:, 0].tolist()
        test_ground_truth = test_df.iloc[:, 1].dropna().astype(str).tolist()
        
        # Construct the audio file list strictly based on the test set indices
        test_audio_files = [os.path.join(AUDIO_DATA_DIR, f"{i}.wav") for i in test_indices]
        
        # Verify that all required test audio files exist
        missing_files = [p for p in test_audio_files if not os.path.exists(p)]
        if missing_files:
            print(f"Error: {len(missing_files)} test audio files are missing. Example: {missing_files[0]}")
            exit()
            
        print(f"Successfully loaded {len(test_audio_files)} items for the test set.")

    except FileNotFoundError:
        print(f"Error: Dataset split file not found. Make sure '{TEST_SET_CSV}' exists.")
        exit()
    except Exception as e:
        print(f"Error loading dataset splits: {e}"); exit()

    hotword_list = [line.strip() for line in open(HOTWORD_LEXICON_FILE, 'r', encoding='utf-8') if line.strip()]
    hotwords_string = " ".join(hotword_list)
    
    print("\nLoading FunASR AutoModel (will be loaded once)...")
    try:
        inference_model = AutoModel(model=MODEL_PATH, device="cuda:0")
        print("FunASR AutoModel loaded successfully.")
    except Exception as e:
        print(f"Failed to load FunASR AutoModel: {e}")
        exit()

    # Scenario 1: No Hotwords (on test set)
    run_evaluation_scenario(
        "Paraformer (No Hotwords) on Test Set", 
        "", 
        test_audio_files, 
        test_ground_truth, 
        term_automaton, 
        inference_model
    )
    
    # Scenario 2: With Hotwords (on test set)
    run_evaluation_scenario(
        "Paraformer (With Hotwords) on Test Set", 
        hotwords_string, 
        test_audio_files, 
        test_ground_truth, 
        term_automaton, 
        inference_model
    )

    print("\nAll evaluation tasks are complete!")