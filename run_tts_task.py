import pandas as pd
import torch
import torchaudio
import os
import sys
import subprocess
import logging
import time

# --- 1. 配置区域 ---
CHAT_TTS_PATH = '/root/ChatTTS'
CSV_FILE_PATH = '/root/autodl-tmp/combined_filtered_sentences.csv'
OUTPUT_DIR = '/root/autodl-tmp/audio_data'
PROGRESS_LOG_FILE = '/root/autodl-tmp/progress.log'

# --- 2. 设置日志 ---
log_formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger()
logger.setLevel(logging.INFO)

if not logger.handlers:
    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(log_formatter)
    logger.addHandler(stream_handler)

# --- 3. 动态添加项目路径 ---
if CHAT_TTS_PATH not in sys.path:
    sys.path.append(CHAT_TTS_PATH)
try:
    import ChatTTS
except ModuleNotFoundError:
    logger.error(f"无法找到 ChatTTS 模块。请确认 CHAT_TTS_PATH ('{CHAT_TTS_PATH}') 是否正确。")
    sys.exit(1)

# --- 4. 核心功能函数 ---

def shutdown_server(message: str):
    """记录消息并关闭服务器"""
    logger.info(message)
    logger.info("服务器将在1分钟后关闭...")
    try:
        SHUTDOWN_CMD = '/sbin/shutdown'
        subprocess.run([SHUTDOWN_CMD, '-h', '+1'], check=True)
    except Exception as e:
        logger.error(f"执行关机命令失败: {e}")
        logger.error("请手动关机。")

def main():
    """主执行函数"""
    original_cwd = os.getcwd() # 保存原始工作目录
    try:
        logger.info(f"将当前工作目录更改为: {CHAT_TTS_PATH}")
        os.chdir(CHAT_TTS_PATH)
    except FileNotFoundError:
        logger.error(f"致命错误: ChatTTS 目录未找到于 '{CHAT_TTS_PATH}'。")
        sys.exit(1)

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    start_index = 0
    if os.path.exists(PROGRESS_LOG_FILE):
        try:
            with open(PROGRESS_LOG_FILE, 'r') as f:
                content = f.read().strip()
                if content:
                    start_index = int(content) + 1
                    logger.info(f"成功读取进度日志。任务将从第 {start_index} 行继续。")
        except (ValueError, IndexError):
            logger.warning(f"进度日志 ({PROGRESS_LOG_FILE}) 格式无效，任务将从头开始。")
    else:
        logger.info("未找到进度日志，任务将从头开始。")

    try:
        logger.info(f"正在加载CSV文件: {CSV_FILE_PATH}")
        df = pd.read_csv(CSV_FILE_PATH, header=None, on_bad_lines='skip')
        texts = df.iloc[:, 0].astype(str).tolist()
        total_lines = len(texts)
        logger.info(f"文件加载成功，共 {total_lines} 行文本。")
    except FileNotFoundError:
        logger.error(f"错误：CSV文件未找到于路径 {CSV_FILE_PATH}")
        return
    except Exception as e:
        logger.error(f"加载或解析CSV文件时发生未知错误: {e}")
        return

    if start_index >= total_lines:
        logger.info("所有任务之前已经完成。")
        shutdown_server("任务已全部完成，准备关机。")
        return

    try:
        logger.info("正在加载 ChatTTS 模型...")
        chat = ChatTTS.Chat()
        chat.load(compile=False)
        logger.info("模型加载完毕。")
    except Exception as e:
        logger.error(f"加载ChatTTS模型时出错: {e}")
        shutdown_server("模型加载失败，准备关机。")
        return

    current_line_index = start_index
    try:
        for i in range(start_index, total_lines):
            current_line_index = i
            text = texts[i]
            if not text or pd.isna(text):
                logger.warning(f"第 {i} 行为空，已跳过。")
                continue

            logger.info(f"正在处理第 {i}/{total_lines-1} 行: '{text[:30]}...'")
            
            wavs = chat.infer([text], use_decoder=True)
            
            output_filename = os.path.join(OUTPUT_DIR, f"{i}.wav")
        
            # 添加 .unsqueeze(0) 来修正音频数据的格式 ###
            torchaudio.save(output_filename, torch.from_numpy(wavs[0]).unsqueeze(0), 24000)

            with open(PROGRESS_LOG_FILE, 'w') as f:
                f.write(str(i))
            
            logger.info(f"已成功保存音频到 {output_filename}")

        shutdown_server("所有TTS任务已成功完成！服务器准备关机。")

    except torch.cuda.OutOfMemoryError:
        logger.error("="*50)
        logger.error(f"检测到 CUDA 内存不足！任务在处理第 {current_line_index} 行时失败。")
        logger.error("="*50)
        shutdown_server("因CUDA内存不足，任务中断，服务器准备关机。")
    except Exception as e:
        logger.error("="*50)
        logger.error(f"处理第 {current_line_index} 行时发生未知错误: {e}")
        logger.error("脚本将停止运行，但不会自动关机，请登录检查问题。")
        logger.error("="*50)
    finally:
        # 脚本结束时，恢复原始工作目录
        os.chdir(original_cwd)

# --- 脚本入口 ---
if __name__ == "__main__":
    main()