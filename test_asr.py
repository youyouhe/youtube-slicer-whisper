#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import sys

# 添加项目根目录到Python路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from asr_service.whisper_asr import WhisperASR

def test_whisper_asr():
    """测试Whisper ASR服务"""
    print("初始化Whisper ASR模型...")
    asr = WhisperASR()
    
    # 这里可以添加实际的测试逻辑
    # 由于我们没有实际的音频文件，只是验证模型加载成功
    print("Whisper ASR模型初始化成功!")
    print(f"设备: {asr.device}")
    
    # 如果有测试音频文件，可以取消下面的注释进行测试
    # result = asr.transcribe_audio("test_audio.wav", language="zh")
    # print(f"转录结果: {result['text']}")

if __name__ == "__main__":
    test_whisper_asr()