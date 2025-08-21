import time
import requests

def test_performance():
    """测试ASR服务的性能"""
    url = "http://localhost:5000/transcribe"
    
    # 准备音频文件
    audio_file_path = "55.wav"
    
    # 准备请求数据
    files = {
        'audio': (audio_file_path, open(audio_file_path, 'rb')),
    }
    data = {
        'language': 'zh'
    }
    
    print("Testing ASR performance...")
    
    # 记录开始时间
    start_time = time.time()
    
    # 发送POST请求
    response = requests.post(url, files=files, data=data)
    
    # 记录结束时间
    end_time = time.time()
    
    # 关闭文件
    files['audio'][1].close()
    
    # 计算处理时间
    processing_time = end_time - start_time
    
    # 输出结果
    if response.status_code == 200:
        result = response.json()
        print(f"Transcription: {result['text']}")
        print(f"Processing time: {processing_time:.2f} seconds")
        print(f"Audio duration: ~55 seconds")
        print(f"Real-time factor: {processing_time/55:.2f}")
    else:
        print(f"Request failed with status code: {response.status_code}")
        print(response.text)

if __name__ == "__main__":
    test_performance()