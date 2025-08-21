# YouTube Slicer Whisper ASR Service

基于OpenAI Whisper Large V3的高性能音频转录服务，支持SRT字幕生成和长音频处理。

## 开源说明

本项目已开源，遵循MIT许可证。欢迎贡献代码、报告问题或提出改进建议。

GitHub仓库: https://github.com/youyouhe/youtube-slicer-whisper

## 功能特性

- **高精度转录**：支持99种语言的音频转录
- **SRT字幕生成**：自动生成带时间戳的SRT格式字幕
- **长音频处理**：智能分块处理长音频文件
- **性能优化**：使用torch.compile和SDPA优化推理速度
- **Docker部署**：支持GPU加速的容器化部署

## 性能优化

- **torch.compile**：使用reduce-overhead模式优化模型推理
- **SDPA注意力**：PyTorch内置的高效注意力实现
- **BetterTransformer**：Hugging Face Optimum优化
- **智能分块**：基于VAD检测的语音活动分段

## API接口

### ASR转录服务
```bash
curl -X POST -F "audio=@audio.wav" -F "language=zh" http://localhost:5000/asr
```

## 部署方式

### Docker部署
```bash
# 构建镜像
docker build -t youtube-slicer-whisper .

# 运行容器
docker run --gpus all -p 5000:5000 youtube-slicer-whisper
```

### Docker Compose部署
```bash
# 构建并启动服务
docker-compose up -d
```

## 环境变量

- `WHISPER_MODEL`：Whisper模型名称（默认：openai/whisper-large-v3）
- `CUDA_VISIBLE_DEVICES`：GPU设备ID（默认：0）

## 支持的模型

- `openai/whisper-large-v3`（默认，最高精度）
- `openai/whisper-medium`（平衡精度与速度）
- `openai/whisper-small`（最快速度，稍低精度）

## 性能基准

在NVIDIA RTX 2080 Ti上测试30秒音频块：
- 优化前：10-11秒处理时间
- 优化后：4.5-4.8秒处理时间
- 性能提升：约2.2倍

## 依赖要求

- Python 3.11+
- CUDA 12.9+
- NVIDIA GPU（推荐16GB显存以上）

## 许可证

MIT License