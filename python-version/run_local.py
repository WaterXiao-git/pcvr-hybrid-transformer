#!/usr/bin/env python3
"""
本地运行脚本 - 设置环境变量并启动训练
"""
import os
import subprocess
from pathlib import Path

# 设置环境变量
os.environ['TRAIN_DATA_PATH'] = './TencentGR_1k'
os.environ['TRAIN_LOG_PATH'] = './logs'
os.environ['TRAIN_TF_EVENTS_PATH'] = './tensorboard_logs'
os.environ['TRAIN_CKPT_PATH'] = './checkpoints'

# 创建必要的目录
Path('./logs').mkdir(exist_ok=True)
Path('./tensorboard_logs').mkdir(exist_ok=True)
Path('./checkpoints').mkdir(exist_ok=True)

print("环境变量已设置:")
print(f"TRAIN_DATA_PATH: {os.environ['TRAIN_DATA_PATH']}")
print(f"TRAIN_LOG_PATH: {os.environ['TRAIN_LOG_PATH']}")
print(f"TRAIN_TF_EVENTS_PATH: {os.environ['TRAIN_TF_EVENTS_PATH']}")
print(f"TRAIN_CKPT_PATH: {os.environ['TRAIN_CKPT_PATH']}")
print("\n开始训练...")

# 运行主程序 (不使用tensorboard版本)
subprocess.run(['python', '-u', 'main.py'])