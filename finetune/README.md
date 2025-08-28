# KittenTTS Fine-tuning

ONNX 기반 KittenTTS 모델을 PyTorch로 변환하여 fine-tuning할 수 있는 프로젝트입니다.

## 🚀 주요 기능

- **ONNX → PyTorch 변환**: 기존 ONNX 모델을 PyTorch로 변환
- **하이브리드 아키텍처**: CNN + LSTM + Attention 기반 모델
- **다양한 손실 함수**: L1, L2, Perceptual, Duration, Style Loss
- **Mixed Precision**: GPU 메모리 효율적 학습
- **실시간 모니터링**: TensorBoard 지원
- **체크포인트 관리**: 학습 중단/재개 지원

## 📁 프로젝트 구조

```
finetune/
├── configs/
│   └── config.yaml          # 설정 파일
├── models/
│   ├── losses.py            # 손실 함수들
│   └── trainer.py           # 학습 관리자
├── utils/
│   ├── onnx_converter.py    # ONNX 변환기
│   └── data_loader.py       # 데이터 로더
├── data/                    # 데이터 디렉토리
├── logs/                    # 로그 및 체크포인트
├── requirements.txt         # 의존성 패키지
├── train.py                 # 메인 학습 스크립트
└── README.md               # 이 파일
```

## 🛠️ 설치

### 1. 의존성 설치

```bash
# 가상환경 활성화
source venv/bin/activate

# Fine-tuning 패키지 설치
cd finetune
pip install -r requirements.txt
```

### 2. 데이터 준비

#### LibriSpeech 데이터셋 사용
```bash
# LibriSpeech 다운로드 (https://www.openslr.org/12/)
wget https://www.openslr.org/resources/12/dev-clean.tar.gz
tar -xzf dev-clean.tar.gz

# LibriSpeech 데이터 처리
python prepare_data.py --mode librispeech \
    --input_path /path/to/LibriSpeech \
    --output_path finetune/data \
    --max_train 1000 \
    --max_val 100 \
    --max_test 100
```

#### LJSpeech 데이터셋 사용 (권장)
```bash
# LJSpeech 다운로드 (https://keithito.com/LJ-Speech-Dataset/)
wget https://data.keithito.com/data/speech/LJSpeech-1.1.tar.bz2
tar -xjf LJSpeech-1.1.tar.bz2

# LJSpeech 데이터 처리 (비율 기반 자동 분할)
python prepare_data.py --mode ljspeech \
    --input_path /path/to/LJSpeech-1.1 \
    --output_path finetune/data
```

#### 커스텀 데이터 사용
```bash
# 커스텀 데이터 처리
python prepare_data.py --mode custom \
    --input_path /path/to/your/data \
    --output_path finetune/data \
    --max_train 500 \
    --max_val 50 \
    --max_test 50
```

#### 데이터 검증
```bash
# 데이터 구조 검증
python prepare_data.py --mode validate --input_path finetune/data

# 데이터 정보 확인
python prepare_data.py --mode info --input_path finetune/data
```

자세한 데이터 준비 방법은 [DATA_PREPARATION.md](DATA_PREPARATION.md)를 참조하세요.

## 🎯 사용법

### 기본 학습

```bash
# 기본 설정으로 학습 시작
python train.py

# 커스텀 설정 파일 사용
python train.py --config configs/custom_config.yaml

# 체크포인트에서 재개
python train.py --resume checkpoints/best_model.pth

# 디버그 모드
python train.py --debug
```

### 설정 파일 수정

`configs/config.yaml` 파일에서 다음 설정들을 조정할 수 있습니다:

```yaml
# 모델 설정
model:
  hidden_size: 256
  num_layers: 4
  dropout: 0.1

# 학습 설정
training:
  batch_size: 8
  num_epochs: 100
  learning_rate: 1e-4

# 하드웨어 설정
hardware:
  device: "cuda"  # 또는 "cpu"
  mixed_precision: true
```

## 📊 모니터링

### TensorBoard

```bash
# TensorBoard 실행
tensorboard --logdir logs

# 브라우저에서 http://localhost:6006 접속
```

### 로그 파일

- `logs/training.log`: 상세한 학습 로그
- `logs/checkpoints/`: 모델 체크포인트
- `logs/audio_samples/`: 생성된 오디오 샘플

## 🔧 주요 컴포넌트

### 1. ONNX 변환기 (`utils/onnx_converter.py`)

- ONNX 모델 구조 분석
- PyTorch 모델로 변환
- 레이어 매핑 추출

### 2. 데이터 로더 (`utils/data_loader.py`)

- 텍스트 및 오디오 전처리
- 배치 생성 및 정렬
- 스타일 임베딩 생성

### 3. 손실 함수 (`models/losses.py`)

- **L1 Loss**: 파형 재구성
- **L2 Loss**: 스펙트로그램 재구성
- **Perceptual Loss**: 고수준 특성 보존
- **Duration Loss**: 지속 시간 정확도
- **Style Loss**: 스타일 일관성

### 4. 트레이너 (`models/trainer.py`)

- 학습 루프 관리
- 검증 및 평가
- 체크포인트 저장/로드
- Mixed Precision 지원

## 📈 성능 최적화

### GPU 메모리 최적화

- **Mixed Precision**: FP16/FP32 혼합 정밀도
- **Gradient Accumulation**: 큰 배치 사이즈 시뮬레이션
- **Gradient Clipping**: 그래디언트 폭발 방지

### 학습 안정성

- **Learning Rate Scheduling**: 코사인 어닐링
- **Early Stopping**: 과적합 방지
- **Model Checkpointing**: 정기 저장

## 🎵 오디오 품질 메트릭

- **SNR**: Signal-to-Noise Ratio
- **PESQ**: Perceptual Evaluation of Speech Quality
- **STOI**: Short-Time Objective Intelligibility
- **RTF**: Real Time Factor

## 🔄 체크포인트 관리

### 저장된 체크포인트

- `best_model.pth`: 최고 성능 모델
- `final_model.pth`: 최종 모델
- `checkpoint_epoch_N.pth`: N번째 에포크 모델

### 체크포인트 내용

```python
checkpoint = {
    'epoch': epoch,
    'global_step': global_step,
    'model_state_dict': model.state_dict(),
    'optimizer_state_dict': optimizer.state_dict(),
    'scheduler_state_dict': scheduler.state_dict(),
    'best_val_loss': best_val_loss,
    'config': config
}
```

## 🚨 주의사항

1. **데이터 형식**: WAV 파일과 메타데이터 JSON 필요
2. **GPU 메모리**: 4060 GPU 기준 배치 크기 8 권장
3. **학습 시간**: 에포크당 약 10-30분 (데이터 크기에 따라)
4. **저장 공간**: 체크포인트와 로그를 위한 충분한 공간 필요

## 🐛 문제 해결

### 일반적인 오류

1. **CUDA 메모리 부족**
   - 배치 크기 줄이기
   - Mixed Precision 활성화
   - Gradient Accumulation 증가

2. **데이터 로딩 오류**
   - 파일 경로 확인
   - 오디오 파일 형식 확인
   - 메타데이터 JSON 형식 확인

3. **모델 변환 오류**
   - ONNX 파일 경로 확인
   - PyTorch 버전 호환성 확인

## 📝 라이선스

이 프로젝트는 KittenTTS의 라이선스를 따릅니다.

## 🤝 기여

버그 리포트나 기능 제안은 이슈로 등록해주세요.

---

**Happy Fine-tuning! 🎵**
