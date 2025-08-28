# 데이터 준비 가이드

KittenTTS Fine-tuning을 위한 데이터 준비 방법을 설명합니다.

## 📁 데이터 구조

### 기본 디렉토리 구조
```
finetune/data/
├── train/
│   ├── metadata.json
│   ├── sample_0001.wav
│   ├── sample_0002.wav
│   └── ...
├── val/
│   ├── metadata.json
│   ├── sample_0001.wav
│   ├── sample_0002.wav
│   └── ...
└── test/
    ├── metadata.json
    ├── sample_0001.wav
    ├── sample_0002.wav
    └── ...
```

### metadata.json 형식
```json
[
  {
    "text": "Hello, this is a sample text for TTS training.",
    "audio_file": "sample_0001.wav",
    "style": "default",
    "speed": 1.0,
    "duration": 3.2,
    "speaker_id": "speaker_001"
  },
  {
    "text": "The quick brown fox jumps over the lazy dog.",
    "audio_file": "sample_0002.wav",
    "style": "male",
    "speed": 1.1,
    "duration": 2.8,
    "speaker_id": "speaker_002"
  }
]
```

## 🎵 LibriSpeech 데이터셋 사용

### 1. LibriSpeech 다운로드

LibriSpeech 데이터셋을 다운로드합니다:
- **URL**: https://www.openslr.org/12/
- **권장**: `dev-clean` (검증용), `train-clean-100` (훈련용)

```bash
# 예시 다운로드 명령어
wget https://www.openslr.org/resources/12/dev-clean.tar.gz
wget https://www.openslr.org/resources/12/train-clean-100.tar.gz

# 압축 해제
tar -xzf dev-clean.tar.gz
tar -xzf train-clean-100.tar.gz
```

### 2. LibriSpeech 데이터 처리

```bash
# LibriSpeech 데이터 처리
python prepare_data.py --mode librispeech \
    --input_path /path/to/LibriSpeech \
    --output_path finetune/data \
    --max_train 1000 \
    --max_val 100 \
    --max_test 100
```

### 3. LibriSpeech 디렉토리 구조
```
LibriSpeech/
├── dev-clean/
│   ├── 1272/
│   │   ├── 128104/
│   │   │   ├── 1272-128104-0000.flac
│   │   │   ├── 1272-128104-0001.flac
│   │   │   └── 1272-128104.trans.txt
│   │   └── ...
│   └── ...
└── train-clean-100/
    ├── 1272/
    │   ├── 128104/
    │   │   ├── 1272-128104-0000.flac
    │   │   ├── 1272-128104-0001.flac
    │   │   └── 1272-128104.trans.txt
    │   └── ...
    └── ...
```

## 🎤 LJSpeech 데이터셋 사용

### 1. LJSpeech 다운로드

LJSpeech 데이터셋을 다운로드합니다:
- **URL**: https://keithito.com/LJ-Speech-Dataset/
- **크기**: 약 2.6GB
- **특징**: 단일 여성 화자, 고품질 오디오

```bash
# 다운로드
wget https://data.keithito.com/data/speech/LJSpeech-1.1.tar.bz2

# 압축 해제
tar -xjf LJSpeech-1.1.tar.bz2
```

### 2. LJSpeech 데이터 처리

```bash
# LJSpeech 데이터 처리 (비율 기반 자동 분할)
python prepare_data.py --mode ljspeech \
    --input_path /path/to/LJSpeech-1.1 \
    --output_path finetune/data
```

### 3. LJSpeech 디렉토리 구조
```
LJSpeech-1.1/
├── metadata.csv
├── LJ001-0001.wav
├── LJ001-0002.wav
├── LJ001-0003.wav
└── ...
```

### 4. LJSpeech 메타데이터 형식
```csv
LJ001-0001|In January, 1929, I was living in New York City.|In January, 1929, I was living in New York City.
LJ001-0002|working as a writer for a magazine.|working as a writer for a magazine.
LJ001-0003|I had been working as a writer for a magazine.|I had been working as a writer for a magazine.
```

## 🎯 커스텀 데이터셋 사용

### 1. 커스텀 데이터 준비

자체 데이터가 있는 경우:

```bash
# 커스텀 데이터 처리
python prepare_data.py --mode custom \
    --input_path /path/to/your/data \
    --output_path finetune/data \
    --max_train 500 \
    --max_val 50 \
    --max_test 50
```

### 2. 커스텀 데이터 형식

#### 오디오 파일
- **형식**: WAV, FLAC, MP3
- **샘플링 레이트**: 24kHz (권장)
- **채널**: 모노 (1채널)
- **길이**: 1-30초 (권장)

#### 텍스트 파일
- **인코딩**: UTF-8
- **언어**: 영어 (현재 지원)
- **길이**: 10-200 단어 (권장)

### 3. 메타데이터 수동 생성

```python
import json

metadata = [
    {
        "text": "Your text here",
        "audio_file": "audio_001.wav",
        "style": "default",  # default, male, female, fast, slow
        "speed": 1.0,        # 0.8-1.2 범위
        "duration": 3.5,     # 오디오 길이 (초)
        "speaker_id": "speaker_001"
    }
]

with open('metadata.json', 'w', encoding='utf-8') as f:
    json.dump(metadata, f, indent=2, ensure_ascii=False)
```

## 🔍 데이터 검증

### 1. 데이터 구조 검증

```bash
# 데이터 구조 검증
python prepare_data.py --mode validate --input_path finetune/data
```

### 2. 데이터 정보 확인

```bash
# 데이터 정보 표시
python prepare_data.py --mode info --input_path finetune/data
```

## 📊 데이터 요구사항

### 최소 요구사항
- **훈련 데이터**: 100개 이상 샘플
- **검증 데이터**: 10개 이상 샘플
- **테스트 데이터**: 10개 이상 샘플

### 권장 사항
- **훈련 데이터**: 1,000-10,000개 샘플
- **검증 데이터**: 100-1,000개 샘플
- **테스트 데이터**: 100-1,000개 샘플

### 오디오 품질
- **샘플링 레이트**: 24kHz
- **비트 깊이**: 16-bit
- **채널**: 모노
- **노이즈**: 최소화
- **음량**: 일정하게 정규화

### 텍스트 품질
- **정확성**: 오디오와 정확히 일치
- **대소문자**: 일관성 있게 처리
- **특수 문자**: 최소화
- **길이**: 오디오 길이와 비례

## 🛠️ 데이터 전처리 팁

### 1. 오디오 전처리
```python
import librosa
import soundfile as sf

# 오디오 로드 및 리샘플링
audio, sr = librosa.load('input.wav', sr=24000)

# 정규화
audio = audio / np.max(np.abs(audio))

# 저장
sf.write('output.wav', audio, 24000)
```

### 2. 텍스트 전처리
```python
import re

def preprocess_text(text):
    # 대문자로 변환
    text = text.upper()
    
    # 특수 문자 제거
    text = re.sub(r'[^\w\s]', '', text)
    
    # 연속 공백 제거
    text = re.sub(r'\s+', ' ', text).strip()
    
    return text
```

### 3. 데이터 증강
```python
# 속도 변형
def change_speed(audio, speed_factor):
    return librosa.effects.time_stretch(audio, rate=speed_factor)

# 피치 변형
def change_pitch(audio, pitch_factor):
    return librosa.effects.pitch_shift(audio, sr=24000, n_steps=pitch_factor)
```

## 🚨 주의사항

1. **저작권**: 사용하는 데이터의 라이선스 확인
2. **품질**: 오디오와 텍스트의 품질 검증
3. **일관성**: 데이터 형식의 일관성 유지
4. **백업**: 원본 데이터 백업
5. **검증**: 학습 전 데이터 구조 검증

## 📝 체크리스트

- [ ] 오디오 파일이 WAV 형식인가?
- [ ] 샘플링 레이트가 24kHz인가?
- [ ] 텍스트가 UTF-8 인코딩인가?
- [ ] metadata.json 형식이 올바른가?
- [ ] 오디오와 텍스트가 일치하는가?
- [ ] 데이터 구조가 검증되었는가?

---

**데이터 준비가 완료되면 `python train.py`로 학습을 시작할 수 있습니다! 🎵**
