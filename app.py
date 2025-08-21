from flask import Flask, request, jsonify, Response
import tempfile
import os
from asr_service.whisper_asr import WhisperASR

app = Flask(__name__)

# 获取环境变量中的模型名称，如果没有设置则使用默认值
model_name = os.environ.get('WHISPER_MODEL', 'openai/whisper-large-v3')

# 初始化Whisper ASR模型（启用性能优化）
asr = WhisperASR(
    model_name=model_name,
    use_flash_attention=True, 
    use_torch_compile=True, 
    use_bettertransformer=True
)

@app.route('/asr', methods=['POST'])
def asr_endpoint():
    """将音频转录为SRT格式（使用VAD分块处理长音频）"""
    if 'audio' not in request.files:
        return jsonify({'error': 'No audio file provided'}), 400
    
    audio_file = request.files['audio']
    language = request.form.get('language', 'zh')
    
    # 保存上传的音频文件到临时位置
    with tempfile.NamedTemporaryFile(delete=False, suffix='.wav') as temp_file:
        audio_file.save(temp_file.name)
        temp_path = temp_file.name
    
    try:
        # 使用Whisper进行长音频转录并生成SRT
        srt_content = asr.transcribe_long_audio_to_srt(temp_path, language)
        return Response(srt_content, mimetype='text/plain')
    except Exception as e:
        return jsonify({'error': str(e)}), 500
    finally:
        # 清理临时文件
        if os.path.exists(temp_path):
            os.unlink(temp_path)

@app.route('/health', methods=['GET'])
def health():
    """健康检查接口"""
    return jsonify({'status': 'healthy'})

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)