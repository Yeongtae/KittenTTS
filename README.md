# KittenTTS Enhanced 😻

KittenTTS는 15백만 파라미터로 구성된 오픈소스 고품질 텍스트-음성 변환 모델입니다. 초경량 배포와 고품질 음성 합성을 위해 설계되었으며, 이 저장소는 원본 KittenTTS에 모델 분석, Fine-tuning 프레임워크, 성능 측정 도구 등을 추가한 확장 버전입니다.

*Enhanced version with analysis tools and fine-tuning framework*

[Join our discord](https://discord.com/invite/VJ86W4SURW)

[For custom support - fill this form](https://docs.google.com/forms/d/e/1FAIpQLSc49erSr7jmh3H2yeqH4oZyRRuXm0ROuQdOgWguTzx6SMdUnQ/viewform?usp=preview)

Email the creators with any questions: info@stellonlabs.com

## ✨ Enhanced Features

### 🎵 **Core KittenTTS Features**
- **Ultra-lightweight**: 모델 크기 25MB 미만
- **CPU-optimized**: GPU 없이 모든 디바이스에서 실행 가능
- **High-quality voices**: 8가지 프리미엄 음성 옵션 제공
- **Fast inference**: 실시간 음성 합성에 최적화

### 🔍 **Model Analysis Tools**
- **ONNX Model Analysis**: 모델 구조 및 아키텍처 분석
- **Performance Measurement**: 실시간 비율(RTF) 측정
- **Audio Quality Analysis**: 생성된 오디오 파일 분석
- **Abstract Workflow Analysis**: 추상화된 연산 순서 분석

### 🎯 **Fine-tuning Framework**
- **PyTorch-based Training**: ONNX 모델을 PyTorch로 변환하여 Fine-tuning
- **Multi-dataset Support**: LibriSpeech, LJSpeech 데이터셋 지원
- **Advanced Loss Functions**: L1, L2, Perceptual, Duration, Style Loss
- **Mixed Precision Training**: 메모리 효율적인 학습
- **Comprehensive Monitoring**: TensorBoard, 로깅, 체크포인트 관리

### 📊 **Data Processing**
- **Automated Data Preparation**: 자동 데이터 전처리 및 변환
- **Audio Conversion**: 다양한 오디오 포맷 지원 (FLAC → WAV)
- **Text Preprocessing**: 텍스트 정규화 및 토큰화
- **Metadata Generation**: 자동 메타데이터 생성

## 🚀 Quick Start

### Installation

```bash
# 가상환경 생성 및 활성화
python3 -m venv venv
source venv/bin/activate  # macOS/Linux
# 또는
venv\Scripts\activate     # Windows

# 기본 KittenTTS 설치
pip install https://github.com/KittenML/KittenTTS/releases/download/0.1/kittentts-0.1.0-py3-none-any.whl

# 추가 의존성 설치
pip install -r requirements.txt
```

### Basic Usage

```python
from kittentts import KittenTTS
import soundfile as sf

# 모델 초기화
m = KittenTTS("KittenML/kitten-tts-nano-0.2")

# 음성 생성
audio = m.generate("This high quality TTS model works without a GPU", voice='expr-voice-2-f')

# 사용 가능한 음성들
available_voices = [
    'expr-voice-2-m', 'expr-voice-2-f',
    'expr-voice-3-m', 'expr-voice-3-f',
    'expr-voice-4-m', 'expr-voice-4-f',
    'expr-voice-5-m', 'expr-voice-5-f'
]

# 오디오 저장
sf.write('output.wav', audio, 24000)
```

## 📁 Project Structure

```
KittenTTS/
├── kittentts/                 # 원본 KittenTTS 모듈
├── analysis/                  # 모델 분석 도구
│   ├── analyze_model.py      # ONNX 모델 구조 분석
│   ├── analyze_audio.py      # 오디오 파일 분석
│   └── abstract_workflow_analysis.py  # 추상화된 워크플로우 분석
├── finetune/                 # Fine-tuning 프레임워크
│   ├── configs/              # 설정 파일
│   ├── models/               # 모델 및 손실 함수
│   ├── utils/                # 유틸리티 도구
│   ├── train.py              # 메인 학습 스크립트
│   └── prepare_data.py       # 데이터 준비 스크립트
├── generate_audio.py         # 음성 생성 및 성능 측정
├── requirements.txt          # 프로젝트 의존성
└── README.md                 # 이 파일
```

## 🔍 Model Analysis

### 모델 구조 분석
```bash
python analysis/analyze_model.py
```

### 성능 측정
```bash
python generate_audio.py
python analysis/analyze_audio.py
```

### 추상화된 워크플로우 분석
```bash
python analysis/abstract_workflow_analysis.py
```

## 🎯 Fine-tuning Framework

### 데이터 준비

#### LibriSpeech 데이터셋
```bash
cd finetune
python prepare_data.py --mode librispeech --input_path /path/to/librispeech --output_path data/
```

#### LJSpeech 데이터셋
```bash
python prepare_data.py --mode ljspeech --input_path /path/to/ljspeech --output_path data/
```

#### 커스텀 데이터셋
```bash
python prepare_data.py --mode custom --input_path /path/to/custom --output_path data/
```

### Fine-tuning 실행
```bash
# 기본 설정으로 학습
python train.py

# 커스텀 설정으로 학습
python train.py --config configs/custom_config.yaml
```

### 설정 파일 예시
```yaml
# finetune/configs/config.yaml
model:
  onnx_path: "KittenML/kitten-tts-nano-0.2"
  hidden_size: 256
  num_layers: 4
  dropout: 0.1

training:
  batch_size: 8
  num_epochs: 100
  learning_rate: 1e-4
  mixed_precision: true

data:
  sample_rate: 24000
  max_text_length: 200
  max_audio_length: 10.0
```

## 📊 Performance Analysis

### Real Time Factor (RTF) 계산
```
RTF = 오디오 길이 / 생성 시간
- RTF > 1: 실시간보다 빠름
- RTF = 1: 실시간
- RTF < 1: 실시간보다 느림
```

### 모델 아키텍처 특징
- **Hybrid Architecture**: CNN + LSTM + Attention
- **Quantization**: INT8 양자화로 메모리 효율성 향상
- **CPU Optimization**: GPU 없이도 고성능 실행

## 💻 System Requirements

### 최소 요구사항
- **Python**: 3.8+
- **RAM**: 4GB+
- **Storage**: 1GB+ (모델 및 데이터 포함)

### 권장사항 (Fine-tuning)
- **GPU**: NVIDIA RTX 4060+ (8GB+ VRAM)
- **RAM**: 16GB+
- **Storage**: 10GB+ (데이터셋 포함)

## 🛠️ Development

### 브랜치 구조
- `main`: 안정 버전
- `develop`: 개발 버전

### 기여 방법
1. Fork 저장소
2. Feature 브랜치 생성
3. 변경사항 커밋
4. Pull Request 생성

## 📚 Documentation

- [데이터 준비 가이드](finetune/DATA_PREPARATION.md)
- [Fine-tuning 가이드](finetune/README.md)
- [모델 분석 결과](analysis/)

## 🤝 Contributing

프로젝트에 기여하고 싶으시다면:
1. 이슈 등록
2. Fork 후 개발
3. Pull Request 제출

## 📄 License

Apache-2.0 License

## 🙏 Acknowledgments

- [KittenML/KittenTTS](https://github.com/KittenML/KittenTTS) - 원본 프로젝트
- LibriSpeech 데이터셋
- LJSpeech 데이터셋

## 📞 Contact

- **Discord**: [Join our community](https://discord.com/invite/VJ86W4SURW)
- **Email**: info@stellonlabs.com
- **Support Form**: [Custom support request](https://docs.google.com/forms/d/e/1FAIpQLSc49erSr7jmh3H2yeqH4oZyRRuXm0ROuQdOgWguTzx6SMdUnQ/viewform?usp=preview)

---

**State-of-the-art TTS model under 25MB with enhanced analysis and fine-tuning capabilities 😻**

