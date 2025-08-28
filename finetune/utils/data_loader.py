import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import soundfile as sf
import librosa
import numpy as np
import json
import os
from typing import Dict, List, Tuple, Optional
import logging
from transformers import AutoTokenizer
import random

logger = logging.getLogger(__name__)

class TTSDataset(Dataset):
    """TTS 데이터셋 클래스"""
    
    def __init__(self, data_path: str, config: Dict, split: str = "train"):
        self.data_path = data_path
        self.config = config
        self.split = split
        
        # 데이터 파일 목록 로드
        self.data_files = self._load_data_files()
        
        # 토크나이저 초기화
        self.tokenizer = self._init_tokenizer()
        
        # 오디오 전처리 설정
        self.sample_rate = config['data']['sample_rate']
        self.max_text_length = config['data']['max_text_length']
        self.max_audio_length = config['data']['max_audio_length']
        
        logger.info(f"{split} 데이터셋 로드 완료: {len(self.data_files)}개 샘플")
    
    def _load_data_files(self) -> List[Dict]:
        """데이터 파일 목록을 로드합니다."""
        data_files = []
        
        # 메타데이터 파일이 있는 경우
        metadata_path = os.path.join(self.data_path, "metadata.json")
        if os.path.exists(metadata_path):
            with open(metadata_path, 'r', encoding='utf-8') as f:
                metadata = json.load(f)
            
            for item in metadata:
                audio_path = os.path.join(self.data_path, item['audio_file'])
                if os.path.exists(audio_path):
                    data_files.append({
                        'text': item['text'],
                        'audio_file': audio_path,
                        'style': item.get('style', 'default'),
                        'speed': item.get('speed', 1.0)
                    })
        else:
            # 디렉토리에서 직접 파일 찾기
            for file in os.listdir(self.data_path):
                if file.endswith('.wav'):
                    # 간단한 텍스트 생성 (실제로는 메타데이터 필요)
                    text = f"Sample audio {len(data_files)}"
                    data_files.append({
                        'text': text,
                        'audio_file': os.path.join(self.data_path, file),
                        'style': 'default',
                        'speed': 1.0
                    })
        
        return data_files
    
    def _init_tokenizer(self):
        """토크나이저를 초기화합니다."""
        try:
            # 기존 토크나이저 사용
            tokenizer = AutoTokenizer.from_pretrained("gpt2")
        except:
            # 간단한 토크나이저 생성
            tokenizer = SimpleTokenizer()
        
        return tokenizer
    
    def _preprocess_text(self, text: str) -> torch.Tensor:
        """텍스트를 전처리합니다."""
        # 토크나이징
        if hasattr(self.tokenizer, 'encode'):
            tokens = self.tokenizer.encode(text, max_length=self.max_text_length, truncation=True)
        else:
            tokens = self.tokenizer.tokenize(text)[:self.max_text_length]
        
        # 패딩
        if len(tokens) < self.max_text_length:
            tokens = tokens + [0] * (self.max_text_length - len(tokens))
        
        return torch.tensor(tokens, dtype=torch.long)
    
    def _preprocess_audio(self, audio_path: str) -> torch.Tensor:
        """오디오를 전처리합니다."""
        try:
            # 오디오 로드
            audio, sr = sf.read(audio_path)
            
            # 샘플링 레이트 변환
            if sr != self.sample_rate:
                audio = librosa.resample(audio, orig_sr=sr, target_sr=self.sample_rate)
            
            # 스테레오를 모노로 변환
            if len(audio.shape) > 1:
                audio = np.mean(audio, axis=1)
            
            # 길이 제한
            max_samples = int(self.max_audio_length * self.sample_rate)
            if len(audio) > max_samples:
                audio = audio[:max_samples]
            
            # 정규화
            audio = audio / np.max(np.abs(audio)) if np.max(np.abs(audio)) > 0 else audio
            
            return torch.tensor(audio, dtype=torch.float32)
            
        except Exception as e:
            logger.warning(f"오디오 전처리 실패 {audio_path}: {e}")
            # 더미 오디오 생성
            dummy_audio = torch.zeros(int(self.max_audio_length * self.sample_rate))
            return dummy_audio
    
    def _generate_style_embedding(self, style: str) -> torch.Tensor:
        """스타일 임베딩을 생성합니다."""
        # 간단한 스타일 임베딩 생성 (실제로는 학습된 임베딩 사용)
        style_embeddings = {
            'default': torch.randn(256),
            'male': torch.randn(256),
            'female': torch.randn(256),
            'fast': torch.randn(256),
            'slow': torch.randn(256)
        }
        
        return style_embeddings.get(style, style_embeddings['default'])
    
    def __len__(self) -> int:
        return len(self.data_files)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """데이터 샘플을 가져옵니다."""
        item = self.data_files[idx]
        
        # 텍스트 전처리
        input_ids = self._preprocess_text(item['text'])
        
        # 오디오 전처리
        audio = self._preprocess_audio(item['audio_file'])
        
        # 스타일 임베딩 생성
        style = self._generate_style_embedding(item['style'])
        
        # 속도 제어
        speed = torch.tensor([item['speed']], dtype=torch.float32)
        
        return {
            'input_ids': input_ids,
            'audio': audio,
            'style': style,
            'speed': speed,
            'text': item['text']
        }

class SimpleTokenizer:
    """간단한 토크나이저"""
    
    def __init__(self):
        self.vocab = {'<pad>': 0, '<unk>': 1, '<sos>': 2, '<eos>': 3}
        self.vocab_size = 4
    
    def tokenize(self, text: str) -> List[int]:
        """텍스트를 토큰화합니다."""
        # 간단한 공백 기반 토큰화
        words = text.lower().split()
        tokens = []
        
        for word in words:
            if word not in self.vocab:
                self.vocab[word] = self.vocab_size
                self.vocab_size += 1
            tokens.append(self.vocab[word])
        
        return tokens

class TTSDataLoader:
    """TTS 데이터 로더"""
    
    def __init__(self, config: Dict):
        self.config = config
        
    def create_dataloaders(self) -> Tuple[DataLoader, DataLoader, DataLoader]:
        """데이터 로더들을 생성합니다."""
        
        # 훈련 데이터셋
        train_dataset = TTSDataset(
            self.config['data']['train_data_path'],
            self.config,
            split="train"
        )
        
        # 검증 데이터셋
        val_dataset = TTSDataset(
            self.config['data']['val_data_path'],
            self.config,
            split="val"
        )
        
        # 테스트 데이터셋
        test_dataset = TTSDataset(
            self.config['data']['test_data_path'],
            self.config,
            split="test"
        )
        
        # 데이터 로더 생성
        train_loader = DataLoader(
            train_dataset,
            batch_size=self.config['training']['batch_size'],
            shuffle=True,
            num_workers=self.config['hardware']['num_workers'],
            pin_memory=self.config['hardware']['pin_memory'],
            collate_fn=self._collate_fn
        )
        
        val_loader = DataLoader(
            val_dataset,
            batch_size=self.config['training']['batch_size'],
            shuffle=False,
            num_workers=self.config['hardware']['num_workers'],
            pin_memory=self.config['hardware']['pin_memory'],
            collate_fn=self._collate_fn
        )
        
        test_loader = DataLoader(
            test_dataset,
            batch_size=self.config['training']['batch_size'],
            shuffle=False,
            num_workers=self.config['hardware']['num_workers'],
            pin_memory=self.config['hardware']['pin_memory'],
            collate_fn=self._collate_fn
        )
        
        return train_loader, val_loader, test_loader
    
    def _collate_fn(self, batch: List[Dict]) -> Dict[str, torch.Tensor]:
        """배치 데이터를 정리합니다."""
        # 배치 크기
        batch_size = len(batch)
        
        # 텍스트 길이 맞추기
        max_text_length = max(item['input_ids'].size(0) for item in batch)
        max_audio_length = max(item['audio'].size(0) for item in batch)
        
        # 배치 텐서 생성
        input_ids = torch.zeros(batch_size, max_text_length, dtype=torch.long)
        audio = torch.zeros(batch_size, max_audio_length, dtype=torch.float32)
        style = torch.zeros(batch_size, 256, dtype=torch.float32)
        speed = torch.zeros(batch_size, 1, dtype=torch.float32)
        texts = []
        
        for i, item in enumerate(batch):
            # 텍스트
            text_length = item['input_ids'].size(0)
            input_ids[i, :text_length] = item['input_ids']
            
            # 오디오
            audio_length = item['audio'].size(0)
            audio[i, :audio_length] = item['audio']
            
            # 스타일
            style[i] = item['style']
            
            # 속도
            speed[i] = item['speed']
            
            # 텍스트 (디버깅용)
            texts.append(item['text'])
        
        return {
            'input_ids': input_ids,
            'audio': audio,
            'style': style,
            'speed': speed,
            'texts': texts
        }

def create_sample_data(data_path: str, num_samples: int = 100):
    """샘플 데이터를 생성합니다."""
    os.makedirs(data_path, exist_ok=True)
    
    # 샘플 텍스트들
    sample_texts = [
        "Hello, this is a sample text for TTS training.",
        "The quick brown fox jumps over the lazy dog.",
        "Machine learning is transforming the world.",
        "Text to speech technology is amazing.",
        "We are training a neural network for speech synthesis."
    ]
    
    # 메타데이터 생성
    metadata = []
    
    for i in range(num_samples):
        text = random.choice(sample_texts)
        audio_file = f"sample_{i:04d}.wav"
        
        # 더미 오디오 파일 생성 (실제로는 실제 오디오 필요)
        sample_rate = 24000
        duration = 3.0  # 3초
        audio = np.random.randn(int(sample_rate * duration)) * 0.1
        sf.write(os.path.join(data_path, audio_file), audio, sample_rate)
        
        metadata.append({
            'text': text,
            'audio_file': audio_file,
            'style': random.choice(['default', 'male', 'female']),
            'speed': random.uniform(0.8, 1.2)
        })
    
    # 메타데이터 저장
    with open(os.path.join(data_path, "metadata.json"), 'w', encoding='utf-8') as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)
    
    logger.info(f"샘플 데이터 생성 완료: {num_samples}개 샘플")
