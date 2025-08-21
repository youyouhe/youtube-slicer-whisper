import torch
from transformers import WhisperProcessor, WhisperForConditionalGeneration
import librosa
import numpy as np
from typing import Dict, Any, List
import datetime
import soundfile as sf
import tempfile
import os

# 尝试导入pyannote.audio用于VAD检测
try:
    from pyannote.audio import Model, Inference
    from pyannote.core import Segment
    VAD_AVAILABLE = True
except ImportError:
    VAD_AVAILABLE = False
    print("Warning: pyannote.audio not available. VAD-based chunking will not work.")


class WhisperASR:
    def __init__(self, model_name: str = "openai/whisper-large-v3", use_flash_attention: bool = True, use_torch_compile: bool = True, use_bettertransformer: bool = False):
        """
        初始化Whisper ASR模型
        """
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.processor = WhisperProcessor.from_pretrained(model_name)
        
        # 加载模型时应用优化选项
        model_kwargs = {}
        if use_flash_attention and self.device == "cuda":
            try:
                # 尝试使用Flash Attention 2
                import importlib
                if importlib.util.find_spec("flash_attn") is not None:
                    model_kwargs["attn_implementation"] = "flash_attention_2"
                    print("Using Flash Attention 2")
                else:
                    # 回退到SDPA（PyTorch >=2.1.1自动启用）
                    model_kwargs["attn_implementation"] = "sdpa"
                    print("Flash Attention 2 not installed, using SDPA attention implementation")
            except ImportError as e:
                print(f"Flash Attention 2 not available: {e}")
                # 回退到SDPA
                model_kwargs["attn_implementation"] = "sdpa"
                print("Using SDPA attention implementation")
            except Exception as e:
                print(f"Error setting attention implementation: {e}")
                # 不设置attn_implementation，使用默认值
        
        try:
            print(f"Loading model with kwargs: {model_kwargs}")
            self.model = WhisperForConditionalGeneration.from_pretrained(model_name, **model_kwargs).to(self.device)
            # 打印模型使用的注意力实现
            if hasattr(self.model.config, '_attn_implementation'):
                print(f"Model attention implementation: {self.model.config._attn_implementation}")
            else:
                print("Model attention implementation: not specified")
        except Exception as e:
            print(f"Failed to load model with attention implementation, trying without: {e}")
            # 如果带优化参数加载失败，尝试不带优化参数加载
            self.model = WhisperForConditionalGeneration.from_pretrained(model_name).to(self.device)
        
        # 应用BetterTransformer优化（如果启用）
        if use_bettertransformer:
            try:
                print("Applying BetterTransformer optimization...")
                from optimum.bettertransformer import BetterTransformer
                self.model = BetterTransformer.transform(self.model)
                print("BetterTransformer applied successfully")
            except Exception as e:
                print(f"BetterTransformer not available or failed: {e}")
        
        # 应用torch.compile优化（如果启用且可用）
        if use_torch_compile and hasattr(torch, 'compile'):
            try:
                print("Compiling model with torch.compile...")
                # 使用推荐的编译模式
                self.model.generation_config.cache_implementation = "static"
                self.model.forward = torch.compile(
                    self.model.forward, 
                    mode="reduce-overhead", 
                    fullgraph=True
                )
                print("Model compiled successfully with reduce-overhead mode")
            except Exception as e:
                print(f"torch.compile not available or failed: {e}")
                # 回退到基本编译
                try:
                    print("Trying basic torch.compile...")
                    self.model = torch.compile(self.model)
                    print("Model compiled successfully with basic mode")
                except Exception as e2:
                    print(f"Basic torch.compile also failed: {e2}")
        
    def transcribe_audio(self, audio_path: str, language: str = "zh") -> Dict[str, Any]:
        """
        转录音频文件
        """
        import time
        start_time = time.time()
        
        print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] Starting transcription for {audio_path}")
        
        # 加载音频
        load_start = time.time()
        audio, sampling_rate = librosa.load(audio_path, sr=16000)
        load_time = time.time() - load_start
        audio_duration = len(audio) / sampling_rate
        print(f"[DEBUG] Audio loading time: {load_time:.2f}s, Duration: {audio_duration:.2f}s")
        
        # 预处理音频
        preprocess_start = time.time()
        input_features = self.processor(
            audio, 
            sampling_rate=sampling_rate, 
            return_tensors="pt"
        ).input_features.to(self.device)
        preprocess_time = time.time() - preprocess_start
        print(f"[DEBUG] Audio preprocessing time: {preprocess_time:.2f}s")
        
        # 生成转录
        generate_start = time.time()
        forced_decoder_ids = self.processor.get_decoder_prompt_ids(language=language, task="transcribe")
        predicted_ids = self.model.generate(input_features, forced_decoder_ids=forced_decoder_ids)
        generate_time = time.time() - generate_start
        print(f"[DEBUG] Model generation time: {generate_time:.2f}s")
        
        # 解码结果
        decode_start = time.time()
        transcription = self.processor.batch_decode(predicted_ids, skip_special_tokens=True)
        decode_time = time.time() - decode_start
        print(f"[DEBUG] Decoding time: {decode_time:.2f}s")
        
        total_time = time.time() - start_time
        realtime_factor = total_time / audio_duration if audio_duration > 0 else 0
        print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] Transcription completed in {total_time:.2f}s, Real-time factor: {realtime_factor:.2f}x")
        
        return {
            "text": transcription[0],
            "language": language,
            "performance": {
                "total_time": round(total_time, 2),
                "load_time": round(load_time, 2),
                "preprocess_time": round(preprocess_time, 2),
                "generate_time": round(generate_time, 2),
                "decode_time": round(decode_time, 2),
                "realtime_factor": round(realtime_factor, 2)
            }
        }
        
    def transcribe_with_timestamps(self, audio_path: str, language: str = "zh") -> Dict[str, Any]:
        """
        带时间戳的转录
        """
        import time
        start_time = time.time()
        
        print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] Starting timestamped transcription for {audio_path}")
        
        # 加载音频
        load_start = time.time()
        audio, sampling_rate = librosa.load(audio_path, sr=16000)
        load_time = time.time() - load_start
        audio_duration = len(audio) / sampling_rate
        print(f"[DEBUG] Audio loading time: {load_time:.2f}s, Duration: {audio_duration:.2f}s")
        
        # 预处理音频
        preprocess_start = time.time()
        input_features = self.processor(
            audio, 
            sampling_rate=sampling_rate, 
            return_tensors="pt"
        ).input_features.to(self.device)
        preprocess_time = time.time() - preprocess_start
        print(f"[DEBUG] Audio preprocessing time: {preprocess_time:.2f}s")
        
        # 生成带时间戳的转录
        generate_start = time.time()
        forced_decoder_ids = self.processor.get_decoder_prompt_ids(language=language, task="transcribe")
        generated_ids = self.model.generate(
            input_features,
            forced_decoder_ids=forced_decoder_ids,
            return_timestamps=True
        )
        generate_time = time.time() - generate_start
        print(f"[DEBUG] Model generation time: {generate_time:.2f}s")
        
        # 解码结果
        decode_start = time.time()
        transcription = self.processor.batch_decode(generated_ids, decode_with_timestamps=True)
        decode_time = time.time() - decode_start
        print(f"[DEBUG] Decoding time: {decode_time:.2f}s")
        
        total_time = time.time() - start_time
        realtime_factor = total_time / audio_duration if audio_duration > 0 else 0
        print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] Timestamped transcription completed in {total_time:.2f}s, Real-time factor: {realtime_factor:.2f}x")
        
        return {
            "text_with_timestamps": transcription[0],
            "language": language,
            "performance": {
                "total_time": round(total_time, 2),
                "load_time": round(load_time, 2),
                "preprocess_time": round(preprocess_time, 2),
                "generate_time": round(generate_time, 2),
                "decode_time": round(decode_time, 2),
                "realtime_factor": round(realtime_factor, 2)
            }
        }
    
    def transcribe_to_srt(self, audio_path: str, language: str = "zh") -> str:
        """
        将音频转录为SRT格式
        """
        import time
        start_time = time.time()
        
        print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] Starting SRT transcription for {audio_path}")
        
        # 加载音频
        load_start = time.time()
        audio, sampling_rate = librosa.load(audio_path, sr=16000)
        load_time = time.time() - load_start
        audio_duration = len(audio) / sampling_rate
        print(f"[DEBUG] Audio loading time: {load_time:.2f}s, Duration: {audio_duration:.2f}s")
        
        # 检查音频长度，如果超过30秒则使用分块处理
        if audio_duration > 30:
            print("Audio is long, using chunked processing...")
            result = self._transcribe_long_audio_to_srt(audio, sampling_rate, language)
            total_time = time.time() - start_time
            print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] SRT transcription completed in {total_time:.2f}s")
            return result
        
        # 预处理音频
        preprocess_start = time.time()
        input_features = self.processor(
            audio, 
            sampling_rate=sampling_rate, 
            return_tensors="pt"
        ).input_features.to(self.device)
        preprocess_time = time.time() - preprocess_start
        print(f"[DEBUG] Audio preprocessing time: {preprocess_time:.2f}s")
        
        # 生成带时间戳的转录
        generate_start = time.time()
        forced_decoder_ids = self.processor.get_decoder_prompt_ids(language=language, task="transcribe")
        generated_ids = self.model.generate(
            input_features,
            forced_decoder_ids=forced_decoder_ids,
            return_timestamps=True
        )
        generate_time = time.time() - generate_start
        print(f"[DEBUG] Model generation time: {generate_time:.2f}s")
        
        # 解码结果（带时间戳）
        decode_start = time.time()
        # 直接使用processor.decode获取offsets信息
        decoded_result = self.processor.decode(generated_ids[0], output_offsets=True)
        decode_time = time.time() - decode_start
        print(f"[DEBUG] Decoding time: {decode_time:.2f}s")
        
        total_time = time.time() - start_time
        print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] SRT transcription completed in {total_time:.2f}s")
        
        # 直接使用offsets中的时间戳信息
        if "offsets" in decoded_result:
            print(f"Number of offset chunks: {len(decoded_result['offsets'])}")
            # 生成SRT格式
            srt_content = self._generate_srt_from_chunks(decoded_result["offsets"])
            return srt_content
        else:
            print("No offsets found in decoded result")
            return ""
    
    def _format_timestamp(self, seconds: float) -> str:
        """
        将秒数格式化为SRT时间戳格式 (HH:MM:SS,mmm)
        """
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        secs = int(seconds % 60)
        millisecs = int((seconds % 1) * 1000)
        return f"{hours:02d}:{minutes:02d}:{secs:02d},{millisecs:03d}"
    
    def _generate_srt_from_chunks(self, chunks: List[Dict]) -> str:
        """
        从时间戳块生成SRT格式内容
        """
        srt_lines = []
        for i, chunk in enumerate(chunks, 1):
            start_time = self._format_timestamp(chunk["timestamp"][0])
            end_time = self._format_timestamp(chunk["timestamp"][1])
            text = chunk["text"].strip()
            
            srt_lines.append(str(i))
            srt_lines.append(f"{start_time} --> {end_time}")
            srt_lines.append(text)
            srt_lines.append("")  # 空行分隔
        
        return "\n".join(srt_lines)
    
    def transcribe_long_audio_to_srt(self, audio_path: str, language: str = "zh", max_chunk_duration: int = 30) -> str:
        """
        使用VAD检测语音活动并智能分块处理长音频文件，生成SRT字幕
        """
        import time
        start_time = time.time()
        
        print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] Starting long audio SRT transcription for {audio_path}")
        
        if not VAD_AVAILABLE:
            print("VAD not available, falling back to simple chunking")
            result = self._transcribe_with_simple_chunking(audio_path, language, max_chunk_duration)
            total_time = time.time() - start_time
            print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] Long audio SRT transcription completed in {total_time:.2f}s")
            return result
        
        load_start = time.time()
        print(f"Loading audio from {audio_path}")
        # 加载音频
        audio, sampling_rate = librosa.load(audio_path, sr=16000)
        duration = len(audio) / sampling_rate
        load_time = time.time() - load_start
        print(f"[DEBUG] Audio loading time: {load_time:.2f}s, Duration: {duration:.2f} seconds")
        
        # 如果音频较短，直接处理
        if duration <= max_chunk_duration:
            result = self.transcribe_to_srt(audio_path, language)
            total_time = time.time() - start_time
            print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] Long audio SRT transcription completed in {total_time:.2f}s")
            return result
        
        # 使用VAD检测语音活动
        vad_start = time.time()
        print("Detecting voice activity...")
        vad_segments = self._detect_voice_activity(audio_path)
        vad_time = time.time() - vad_start
        print(f"[DEBUG] VAD detection time: {vad_time:.2f}s, Found {len(vad_segments)} segments")
        
        # 根据VAD结果分块处理
        all_srt_lines = []
        global_index = 1
        chunk_processing_times = []
        
        for segment_idx, segment in enumerate(vad_segments):
            segment_start_time = time.time()
            start_time_seg, end_time_seg = segment
            segment_duration = end_time_seg - start_time_seg
            
            print(f"[DEBUG] Processing segment {segment_idx + 1}/{len(vad_segments)} ({start_time_seg:.2f}s - {end_time_seg:.2f}s, duration: {segment_duration:.2f}s)")
            
            # 如果片段小于最大持续时间，直接处理
            if segment_duration <= max_chunk_duration:
                # 提取音频片段
                start_sample = int(start_time_seg * sampling_rate)
                end_sample = int(end_time_seg * sampling_rate)
                chunk_audio = audio[start_sample:end_sample]
                
                # 创建临时文件进行处理
                with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as tmp_file:
                    sf.write(tmp_file.name, chunk_audio, sampling_rate)
                    # 处理片段
                    chunk_srt = self.transcribe_to_srt(tmp_file.name, language)
                    # 调整时间戳并重新编号
                    adjusted_srt = self._adjust_srt_timestamps_and_renumber(chunk_srt, start_time_seg, global_index)
                    if adjusted_srt.strip():
                        lines = adjusted_srt.strip().split('\n')
                        all_srt_lines.extend(lines)
                        # 更新全局序号
                        global_index += len([line for line in lines if line.strip().isdigit()])
                    # 清理临时文件
                    os.unlink(tmp_file.name)
            else:
                # 如果片段仍然太长，使用简单分块
                print(f"Segment from {start_time_seg:.2f}s to {end_time_seg:.2f}s is too long, using simple chunking")
                # 提取音频片段
                start_sample = int(start_time_seg * sampling_rate)
                end_sample = int(end_time_seg * sampling_rate)
                chunk_audio = audio[start_sample:end_sample]
                
                # 创建临时文件进行处理
                with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as tmp_file:
                    sf.write(tmp_file.name, chunk_audio, sampling_rate)
                    # 使用简单分块处理长片段
                    chunk_srt = self._transcribe_with_simple_chunking(tmp_file.name, language, max_chunk_duration)
                    # 调整时间戳并重新编号
                    adjusted_srt = self._adjust_srt_timestamps_and_renumber(chunk_srt, start_time_seg, global_index)
                    if adjusted_srt.strip():
                        lines = adjusted_srt.strip().split('\n')
                        all_srt_lines.extend(lines)
                        # 更新全局序号
                        global_index += len([line for line in lines if line.strip().isdigit()])
                    # 清理临时文件
                    os.unlink(tmp_file.name)
            
            segment_processing_time = time.time() - segment_start_time
            chunk_processing_times.append(segment_processing_time)
            print(f"[DEBUG] Segment {segment_idx + 1} processed in {segment_processing_time:.2f}s")
        
        # 合并所有行
        result = '\n'.join(all_srt_lines)
        total_time = time.time() - start_time
        avg_chunk_time = sum(chunk_processing_times) / len(chunk_processing_times) if chunk_processing_times else 0
        print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] Long audio SRT transcription completed in {total_time:.2f}s")
        print(f"[DEBUG] Average chunk processing time: {avg_chunk_time:.2f}s")
        return result
    
    def _detect_voice_activity(self, audio_path: str) -> List[tuple]:
        """
        使用VAD检测语音活动时间段
        """
        # 这里我们简化实现，使用固定长度分块作为示例
        # 在实际应用中，您可以使用pyannote.audio的VAD模型
        audio, sampling_rate = librosa.load(audio_path, sr=16000)
        duration = len(audio) / sampling_rate
        
        # 简单的基于能量的VAD检测（示例实现）
        chunk_duration = 1.0  # 1秒块
        chunk_samples = int(chunk_duration * sampling_rate)
        
        segments = []
        current_segment_start = None
        
        for i in range(0, len(audio), chunk_samples):
            chunk = audio[i:i + chunk_samples]
            # 计算块的能量
            energy = np.mean(chunk ** 2)
            
            # 如果能量超过阈值，认为有语音活动
            if energy > 0.001:  # 阈值可以根据需要调整
                if current_segment_start is None:
                    current_segment_start = i / sampling_rate
            else:
                if current_segment_start is not None:
                    segment_end = i / sampling_rate
                    segments.append((current_segment_start, segment_end))
                    current_segment_start = None
        
        # 处理最后一个片段
        if current_segment_start is not None:
            segments.append((current_segment_start, duration))
        
        # 合并接近的片段
        if segments:
            merged_segments = [segments[0]]
            for i in range(1, len(segments)):
                prev_start, prev_end = merged_segments[-1]
                curr_start, curr_end = segments[i]
                
                # 如果片段间隔小于1秒，合并它们
                if curr_start - prev_end < 1.0:
                    merged_segments[-1] = (prev_start, curr_end)
                else:
                    merged_segments.append(segments[i])
            
            return merged_segments
        
        return segments
    
    def _transcribe_with_simple_chunking(self, audio_path: str, language: str, max_chunk_duration: int) -> str:
        """
        使用简单分块处理音频
        """
        import time
        start_time = time.time()
        
        print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] Starting simple chunking for {audio_path}")
        
        load_start = time.time()
        print(f"Loading audio from {audio_path}")
        audio, sampling_rate = librosa.load(audio_path, sr=16000)
        duration = len(audio) / sampling_rate
        load_time = time.time() - load_start
        print(f"[DEBUG] Audio loading time: {load_time:.2f}s, Duration: {duration:.2f} seconds")
        
        # 分块处理
        chunk_samples = max_chunk_duration * sampling_rate
        all_srt_lines = []
        global_index = 1
        chunk_processing_times = []
        
        for chunk_idx, i in enumerate(range(0, len(audio), chunk_samples)):
            chunk_start_time = time.time()
            end_index = min(i + chunk_samples, len(audio))
            chunk = audio[i:end_index]
            
            print(f"[DEBUG] Processing chunk {chunk_idx + 1} ({i/sampling_rate:.2f}s - {end_index/sampling_rate:.2f}s)")
            
            # 创建临时文件进行处理
            with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as tmp_file:
                sf.write(tmp_file.name, chunk, sampling_rate)
                # 处理块
                chunk_srt = self.transcribe_to_srt(tmp_file.name, language)
                # 调整时间戳并重新编号
                global_offset = i / sampling_rate
                adjusted_srt = self._adjust_srt_timestamps_and_renumber(chunk_srt, global_offset, global_index)
                if adjusted_srt.strip():
                    lines = adjusted_srt.strip().split('\n')
                    all_srt_lines.extend(lines)
                    # 更新全局序号
                    global_index += len([line for line in lines if line.strip().isdigit()])
                # 清理临时文件
                os.unlink(tmp_file.name)
            
            chunk_processing_time = time.time() - chunk_start_time
            chunk_processing_times.append(chunk_processing_time)
            print(f"[DEBUG] Chunk {chunk_idx + 1} processed in {chunk_processing_time:.2f}s")
        
        # 合并所有块
        result = '\n'.join(all_srt_lines)
        total_time = time.time() - start_time
        avg_chunk_time = sum(chunk_processing_times) / len(chunk_processing_times) if chunk_processing_times else 0
        print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] Simple chunking completed in {total_time:.2f}s")
        print(f"[DEBUG] Average chunk processing time: {avg_chunk_time:.2f}s")
        return result
    
    def _adjust_srt_timestamps_and_renumber(self, srt_content: str, time_offset: float, start_index: int) -> str:
        """
        调整SRT内容中的时间戳并重新编号
        """
        if not srt_content.strip():
            return srt_content
        
        lines = srt_content.strip().split('\n')
        adjusted_lines = []
        current_index = start_index
        
        i = 0
        while i < len(lines):
            line = lines[i]
            
            # 检查是否是序号行（纯数字）
            if line.strip().isdigit():
                # 更新序号
                adjusted_lines.append(str(current_index))
                current_index += 1
            # 检查是否是时间戳行
            elif '-->' in line:
                try:
                    # 解析时间戳
                    start_time_str, end_time_str = line.split('-->')
                    start_time_str = start_time_str.strip()
                    end_time_str = end_time_str.strip()
                    
                    # 转换为秒
                    start_seconds = self._parse_srt_timestamp(start_time_str)
                    end_seconds = self._parse_srt_timestamp(end_time_str)
                    
                    # 添加偏移量
                    adjusted_start = start_seconds + time_offset
                    adjusted_end = end_seconds + time_offset
                    
                    # 更新时间戳
                    adjusted_time_line = f"{self._format_timestamp(adjusted_start)} --> {self._format_timestamp(adjusted_end)}"
                    adjusted_lines.append(adjusted_time_line)
                except Exception as e:
                    print(f"Error adjusting timestamp: {e}")
                    adjusted_lines.append(line)
            else:
                adjusted_lines.append(line)
            
            i += 1
        
        return '\n'.join(adjusted_lines)
    
    def _parse_srt_timestamp(self, timestamp_str: str) -> float:
        """
        将SRT时间戳字符串解析为秒数
        """
        # 格式: HH:MM:SS,mmm
        try:
            time_parts = timestamp_str.replace(',', ':').split(':')
            if len(time_parts) == 4:
                h, m, s, ms = time_parts
                return int(h) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000
            elif len(time_parts) == 3:
                h, m, s = time_parts
                return int(h) * 3600 + int(m) * 60 + float(s)
        except Exception as e:
            print(f"Error parsing timestamp {timestamp_str}: {e}")
            return 0.0
        
        return 0.0


# 使用示例
if __name__ == "__main__":
    # 初始化模型
    asr = WhisperASR()
    
    # 转录音频
    result = asr.transcribe_audio("path/to/audio.wav", language="zh")
    print(f"转录结果: {result['text']}")