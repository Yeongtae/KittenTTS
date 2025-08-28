import os
import json
import logging
from pathlib import Path
from typing import List, Dict, Tuple
import random
from tqdm import tqdm
import librosa
import soundfile as sf
import numpy as np
import re

logger = logging.getLogger(__name__)

class LJSpeechProcessor:
    """LJSpeech 데이터셋을 처리하는 클래스"""
    
    def __init__(self, ljspeech_path: str, output_path: str, sample_rate: int = 24000):
        self.ljspeech_path = Path(ljspeech_path)
        self.output_path = Path(output_path)
        self.sample_rate = sample_rate
        
        # 출력 디렉토리 생성
        for split in ['train', 'val', 'test']:
            (self.output_path / split).mkdir(parents=True, exist_ok=True)
    
    def process_dataset(self, train_ratio: float = 0.8, val_ratio: float = 0.1, test_ratio: float = 0.1):
        """LJSpeech 데이터셋을 처리합니다."""
        logger.info("LJSpeech 데이터셋 처리 시작")
        
        # 메타데이터 파일 확인
        metadata_file = self.ljspeech_path / 'metadata.csv'
        if not metadata_file.exists():
            logger.error(f"metadata.csv 파일을 찾을 수 없습니다: {metadata_file}")
            return
        
        # 메타데이터 읽기
        metadata_entries = self._read_metadata(metadata_file)
        logger.info(f"총 {len(metadata_entries)}개 샘플 발견")
        
        # 데이터 분할
        train_data, val_data, test_data = self._split_data(metadata_entries, train_ratio, val_ratio, test_ratio)
        
        # 각 스플릿 처리
        self._process_split('train', train_data)
        self._process_split('val', val_data)
        self._process_split('test', test_data)
        
        logger.info("LJSpeech 데이터셋 처리 완료!")
    
    def _read_metadata(self, metadata_file: Path) -> List[Dict]:
        """메타데이터 파일을 읽습니다."""
        metadata_entries = []
        
        with open(metadata_file, 'r', encoding='utf-8') as f:
            for line_num, line in enumerate(f, 1):
                try:
                    # LJSpeech 형식: "ID|NORMALIZED_TEXT|ORIGINAL_TEXT"
                    parts = line.strip().split('|')
                    if len(parts) >= 2:
                        file_id = parts[0]
                        normalized_text = parts[1]
                        original_text = parts[2] if len(parts) > 2 else normalized_text
                        
                        # 오디오 파일 경로
                        audio_file = self.ljspeech_path / f"{file_id}.wav"
                        
                        if audio_file.exists():
                            metadata_entries.append({
                                'file_id': file_id,
                                'normalized_text': normalized_text,
                                'original_text': original_text,
                                'audio_file': audio_file
                            })
                        else:
                            logger.warning(f"오디오 파일을 찾을 수 없습니다: {audio_file}")
                    
                except Exception as e:
                    logger.warning(f"메타데이터 라인 {line_num} 처리 실패: {e}")
                    continue
        
        return metadata_entries
    
    def _split_data(self, data: List[Dict], train_ratio: float, val_ratio: float, test_ratio: float) -> Tuple[List, List, List]:
        """데이터를 훈련/검증/테스트로 분할합니다."""
        # 비율 검증
        total_ratio = train_ratio + val_ratio + test_ratio
        if abs(total_ratio - 1.0) > 1e-6:
            logger.warning(f"분할 비율의 합이 1이 아닙니다: {total_ratio}")
        
        # 데이터 셔플
        random.shuffle(data)
        
        # 분할
        total_samples = len(data)
        train_end = int(total_samples * train_ratio)
        val_end = train_end + int(total_samples * val_ratio)
        
        train_data = data[:train_end]
        val_data = data[train_end:val_end]
        test_data = data[val_end:]
        
        logger.info(f"데이터 분할: 훈련 {len(train_data)}개, 검증 {len(val_data)}개, 테스트 {len(test_data)}개")
        
        return train_data, val_data, test_data
    
    def _process_split(self, split: str, data: List[Dict]):
        """특정 스플릿을 처리합니다."""
        logger.info(f"{split} 스플릿 처리 시작 ({len(data)}개 샘플)")
        
        metadata = []
        
        for item in tqdm(data, desc=f"처리 중: {split}"):
            try:
                # 텍스트 전처리
                processed_text = self._preprocess_text(item['normalized_text'])
                
                # 오디오 파일 처리
                processed_audio_path = self._process_audio_file(item['audio_file'], split, item['file_id'])
                
                if processed_audio_path and processed_text:
                    # 메타데이터 항목 생성
                    metadata_item = {
                        'text': processed_text,
                        'audio_file': processed_audio_path.name,
                        'style': self._generate_style(),
                        'speed': self._generate_speed(),
                        'duration': self._get_audio_duration(processed_audio_path),
                        'speaker_id': 'ljspeech',
                        'original_text': item['original_text'],
                        'file_id': item['file_id']
                    }
                    metadata.append(metadata_item)
                
            except Exception as e:
                logger.warning(f"파일 처리 실패 {item['file_id']}: {e}")
                continue
        
        # 메타데이터 저장
        metadata_path = self.output_path / split / 'metadata.json'
        with open(metadata_path, 'w', encoding='utf-8') as f:
            json.dump(metadata, f, indent=2, ensure_ascii=False)
        
        logger.info(f"{split} 스플릿 처리 완료: {len(metadata)}개 샘플")
    
    def _preprocess_text(self, text: str) -> str:
        """텍스트를 전처리합니다."""
        # 대문자로 변환
        text = text.upper()
        
        # 특수 문자 정리
        text = re.sub(r'[^\w\s]', '', text)
        
        # 연속 공백 제거
        text = re.sub(r'\s+', ' ', text).strip()
        
        # 빈 텍스트 확인
        if not text:
            return ""
        
        return text
    
    def _process_audio_file(self, audio_file: Path, split: str, file_id: str) -> Path:
        """오디오 파일을 처리합니다."""
        try:
            # 오디오 로드
            audio, sr = librosa.load(audio_file, sr=self.sample_rate)
            
            # 정규화
            audio = audio / np.max(np.abs(audio)) if np.max(np.abs(audio)) > 0 else audio
            
            # 출력 파일명 생성
            output_filename = f"{split}_{file_id}.wav"
            output_path = self.output_path / split / output_filename
            
            # WAV 파일로 저장
            sf.write(output_path, audio, self.sample_rate)
            
            return output_path
            
        except Exception as e:
            logger.warning(f"오디오 파일 처리 실패 {audio_file}: {e}")
            return None
    
    def _generate_style(self) -> str:
        """스타일을 생성합니다."""
        styles = ['default', 'female', 'clear', 'natural']
        return random.choice(styles)
    
    def _generate_speed(self) -> float:
        """속도를 생성합니다."""
        return random.uniform(0.9, 1.1)
    
    def _get_audio_duration(self, audio_path: Path) -> float:
        """오디오 지속 시간을 가져옵니다."""
        try:
            audio, sr = librosa.load(audio_path, sr=None)
            return len(audio) / sr
        except:
            return 0.0

def download_ljspeech_sample():
    """LJSpeech 샘플 데이터를 다운로드합니다."""
    import urllib.request
    import zipfile
    
    # LJSpeech 다운로드 URL
    ljspeech_url = "https://data.keithito.com/data/speech/LJSpeech-1.1.tar.bz2"
    
    logger.info("LJSpeech 다운로드 시작...")
    logger.info("전체 LJSpeech 데이터셋은 https://keithito.com/LJ-Speech-Dataset/ 에서 다운로드하세요.")
    
    # 실제 구현에서는 전체 데이터셋 다운로드 로직 필요
    pass

def create_ljspeech_metadata_example():
    """LJSpeech 메타데이터 예시를 생성합니다."""
    example_metadata = [
        {
            "text": "IN JANUARY 1929 I WAS LIVING IN NEW YORK CITY",
            "audio_file": "train_LJ001-0001.wav",
            "style": "female",
            "speed": 1.0,
            "duration": 3.2,
            "speaker_id": "ljspeech",
            "original_text": "In January, 1929, I was living in New York City.",
            "file_id": "LJ001-0001"
        },
        {
            "text": "WORKING AS A WRITER FOR A MAGAZINE",
            "audio_file": "train_LJ001-0002.wav",
            "style": "female",
            "speed": 1.05,
            "duration": 2.8,
            "speaker_id": "ljspeech",
            "original_text": "working as a writer for a magazine.",
            "file_id": "LJ001-0002"
        }
    ]
    
    return example_metadata

def process_ljspeech_dataset(ljspeech_path: str, output_path: str, 
                            train_ratio: float = 0.8, val_ratio: float = 0.1, test_ratio: float = 0.1):
    """LJSpeech 데이터셋을 처리하는 메인 함수"""
    
    # 프로세서 초기화
    processor = LJSpeechProcessor(ljspeech_path, output_path)
    
    # 데이터셋 처리
    processor.process_dataset(train_ratio, val_ratio, test_ratio)
    
    logger.info("LJSpeech 데이터셋 처리 완료!")

if __name__ == "__main__":
    # 사용 예시
    import argparse
    
    parser = argparse.ArgumentParser(description='LJSpeech 데이터셋 처리')
    parser.add_argument('--ljspeech_path', type=str, required=True,
                       help='LJSpeech 데이터셋 경로')
    parser.add_argument('--output_path', type=str, default='finetune/data',
                       help='출력 경로')
    parser.add_argument('--train_ratio', type=float, default=0.8,
                       help='훈련 데이터 비율')
    parser.add_argument('--val_ratio', type=float, default=0.1,
                       help='검증 데이터 비율')
    parser.add_argument('--test_ratio', type=float, default=0.1,
                       help='테스트 데이터 비율')
    
    args = parser.parse_args()
    
    process_ljspeech_dataset(args.ljspeech_path, args.output_path, 
                           args.train_ratio, args.val_ratio, args.test_ratio)
