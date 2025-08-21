#!/bin/bash
# 启动ASR服务的脚本

# 设置默认模型（可选）
export WHISPER_MODEL=${WHISPER_MODEL:-"openai/whisper-large-v3"}

# 设置GPU设备（可选）
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-"0"}

echo "Starting ASR service with model: $WHISPER_MODEL"
echo "Using GPU device: $CUDA_VISIBLE_DEVICES"

# 启动Flask应用
python3 app.py