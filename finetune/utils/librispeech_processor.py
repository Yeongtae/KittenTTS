import os
import json
import shutil
import logging
from pathlib import Path
from typing import List, Dict, Tuple
import random
from tqdm import tqdm
import librosa
import soundfile as sf
import numpy as np

logger = logging.getLogger(__name__)

class LibriSpeechProcessor:
    """LibriSpeech 데이터셋을 처리하는 클래스"""
    
    def __init__(self, librispeech_path: str, output_path: str, sample_rate: int = 24000):
        self.librispeech_path = Path(librispeech_path)
        self.output_path = Path(output_path)
        self.sample_rate = sample_rate
        
        # 출력 디렉토리 생성
        for split in ['train', 'val', 'test']:
            (self.output_path / split).mkdir(parents=True, exist_ok=True)
    
    def process_dataset(self, max_samples_per_split: Dict[str, int] = None):
        """LibriSpeech 데이터셋을 처리합니다."""
        if max_samples_per_split is None:
            max_samples_per_split = {
                'train': 1000,
                'val': 100,
                'test': 100
            }
        
        logger.info("LibriSpeech 데이터셋 처리 시작")
        
        # LibriSpeech 디렉토리 구조 확인
        available_splits = self._get_available_splits()
        logger.info(f"사용 가능한 스플릿: {available_splits}")
        
        for split in ['train', 'val', 'test']:
            if split in available_splits:
                self._process_split(split, max_samples_per_split[split])
            else:
                logger.warning(f"스플릿 {split}을 찾을 수 없습니다. 건너뜁니다.")
    
    def _get_available_splits(self) -> List[str]:
        """사용 가능한 스플릿을 확인합니다."""
        available_splits = []
        
        # LibriSpeech 디렉토리 구조 확인
        for item in self.librispeech_path.iterdir():
            if item.is_dir():
                if 'train' in item.name.lower():
                    available_splits.append('train')
                elif 'dev' in item.name.lower() or 'validation' in item.name.lower():
                    available_splits.append('val')
                elif 'test' in item.name.lower():
                    available_splits.append('test')
        
        return list(set(available_splits))
    
    def _process_split(self, split: str, max_samples: int):
        """특정 스플릿을 처리합니다."""
        logger.info(f"{split} 스플릿 처리 시작 (최대 {max_samples}개 샘플)")
        
        # LibriSpeech 스플릿 디렉토리 찾기
        split_dir = self._find_split_directory(split)
        if not split_dir:
            logger.error(f"{split} 스플릿 디렉토리를 찾을 수 없습니다.")
            return
        
        # 오디오 파일과 텍스트 파일 수집
        audio_files, text_files = self._collect_files(split_dir)
        
        # 샘플 수 제한
        if len(audio_files) > max_samples:
            indices = random.sample(range(len(audio_files)), max_samples)
            audio_files = [audio_files[i] for i in indices]
            text_files = [text_files[i] for i in indices]
        
        # 메타데이터 생성
        metadata = []
        
        for audio_file, text_file in tqdm(zip(audio_files, text_files), 
                                        total=len(audio_files), 
                                        desc=f"처리 중: {split}"):
            try:
                # 텍스트 읽기
                text = self._read_text_file(text_file)
                
                # 오디오 파일 처리
                processed_audio_path = self._process_audio_file(audio_file, split)
                
                if processed_audio_path and text:
                    # 메타데이터 항목 생성
                    metadata_item = {
                        'text': text,
                        'audio_file': processed_audio_path.name,
                        'style': self._generate_style(),
                        'speed': self._generate_speed(),
                        'duration': self._get_audio_duration(processed_audio_path),
                        'speaker_id': self._extract_speaker_id(audio_file),
                        'original_path': str(audio_file)
                    }
                    metadata.append(metadata_item)
                
            except Exception as e:
                logger.warning(f"파일 처리 실패 {audio_file}: {e}")
                continue
        
        # 메타데이터 저장
        metadata_path = self.output_path / split / 'metadata.json'
        with open(metadata_path, 'w', encoding='utf-8') as f:
            json.dump(metadata, f, indent=2, ensure_ascii=False)
        
        logger.info(f"{split} 스플릿 처리 완료: {len(metadata)}개 샘플")
    
    def _find_split_directory(self, split: str) -> Path:
        """스플릿 디렉토리를 찾습니다."""
        split_patterns = {
            'train': ['train-clean-100', 'train-clean-360', 'train-other-500'],
            'val': ['dev-clean', 'dev-other'],
            'test': ['test-clean', 'test-other']
        }
        
        for pattern in split_patterns[split]:
            pattern_path = self.librispeech_path / pattern
            if pattern_path.exists():
                return pattern_path
        
        return None
    
    def _collect_files(self, split_dir: Path) -> Tuple[List[Path], List[Path]]:
        """오디오 파일과 텍스트 파일을 수집합니다."""
        audio_files = []
        text_files = []
        
        # LibriSpeech 구조: speaker_id/chapter_id/
        for speaker_dir in split_dir.iterdir():
            if not speaker_dir.is_dir():
                continue
            
            for chapter_dir in speaker_dir.iterdir():
                if not chapter_dir.is_dir():
                    continue
                
                # FLAC 파일과 TXT 파일 수집
                for file_path in chapter_dir.iterdir():
                    if file_path.suffix == '.flac':
                        audio_files.append(file_path)
                    elif file_path.suffix == '.txt':
                        text_files.append(file_path)
        
        # 파일 수 확인
        logger.info(f"수집된 파일: {len(audio_files)}개 오디오, {len(text_files)}개 텍스트")
        
        return audio_files, text_files
    
    def _read_text_file(self, text_file: Path) -> str:
        """텍스트 파일을 읽습니다."""
        try:
            with open(text_file, 'r', encoding='utf-8') as f:
                lines = f.readlines()
            
            # LibriSpeech 형식: "ID TEXT"
            texts = []
            for line in lines:
                parts = line.strip().split(' ', 1)
                if len(parts) == 2:
                    texts.append(parts[1])
            
            return ' '.join(texts)
        except Exception as e:
            logger.warning(f"텍스트 파일 읽기 실패 {text_file}: {e}")
            return ""
    
    def _process_audio_file(self, audio_file: Path, split: str) -> Path:
        """오디오 파일을 처리합니다."""
        try:
            # 오디오 로드
            audio, sr = librosa.load(audio_file, sr=self.sample_rate)
            
            # 정규화
            audio = audio / np.max(np.abs(audio)) if np.max(np.abs(audio)) > 0 else audio
            
            # 출력 파일명 생성
            output_filename = f"{split}_{audio_file.stem}.wav"
            output_path = self.output_path / split / output_filename
            
            # WAV 파일로 저장
            sf.write(output_path, audio, self.sample_rate)
            
            return output_path
            
        except Exception as e:
            logger.warning(f"오디오 파일 처리 실패 {audio_file}: {e}")
            return None
    
    def _generate_style(self) -> str:
        """스타일을 생성합니다."""
        styles = ['default', 'male', 'female', 'fast', 'slow']
        return random.choice(styles)
    
    def _generate_speed(self) -> float:
        """속도를 생성합니다."""
        return random.uniform(0.8, 1.2)
    
    def _get_audio_duration(self, audio_path: Path) -> float:
        """오디오 지속 시간을 가져옵니다."""
        try:
            audio, sr = librosa.load(audio_path, sr=None)
            return len(audio) / sr
        except:
            return 0.0
    
    def _extract_speaker_id(self, audio_file: Path) -> str:
        """스피커 ID를 추출합니다."""
        # LibriSpeech 경로: speaker_id/chapter_id/file.flac
        parts = audio_file.parts
        if len(parts) >= 2:
            return parts[-3]  # speaker_id
        return "unknown"

def download_librispeech_sample():
    """LibriSpeech 샘플 데이터를 다운로드합니다."""
    import urllib.request
    import zipfile
    
    # LibriSpeech 샘플 URL (실제로는 전체 데이터셋 다운로드 필요)
    sample_url = "https://www.openslr.org/resources/12/dev-clean-2.tar.gz"
    
    logger.info("LibriSpeech 샘플 다운로드 시작...")
    logger.warning("전체 LibriSpeech 데이터셋은 https://www.openslr.org/12/ 에서 다운로드하세요.")
    
    # 실제 구현에서는 전체 데이터셋 다운로드 로직 필요
    pass

def create_librispeech_metadata_example():
    """LibriSpeech 메타데이터 예시를 생성합니다."""
    example_metadata = [
        {
            "text": "CHAPTER ONE THE BOY WHO LIVED MR AND MRS DURSLEY OF NUMBER FOUR PRIVET DRIVE",
            "audio_file": "train_1272-128104-0000.wav",
            "style": "male",
            "speed": 1.0,
            "duration": 3.2,
            "speaker_id": "1272"
        },
        {
            "text": "WERE PROUD TO SAY THAT THEY WERE PERFECTLY NORMAL THANK YOU VERY MUCH",
            "audio_file": "train_1272-128104-0001.wav",
            "style": "male",
            "speed": 1.1,
            "duration": 2.8,
            "speaker_id": "1272"
        }
    ]
    
    return example_metadata

def process_librispeech_dataset(librispeech_path: str, output_path: str, 
                               max_samples: Dict[str, int] = None):
    """LibriSpeech 데이터셋을 처리하는 메인 함수"""
    
    if max_samples is None:
        max_samples = {
            'train': 1000,
            'val': 100,
            'test': 100
        }
    
    # 프로세서 초기화
    processor = LibriSpeechProcessor(librispeech_path, output_path)
    
    # 데이터셋 처리
    processor.process_dataset(max_samples)
    
    logger.info("LibriSpeech 데이터셋 처리 완료!")

if __name__ == "__main__":
    # 사용 예시
    import argparse
    
    parser = argparse.ArgumentParser(description='LibriSpeech 데이터셋 처리')
    parser.add_argument('--librispeech_path', type=str, required=True,
                       help='LibriSpeech 데이터셋 경로')
    parser.add_argument('--output_path', type=str, default='finetune/data',
                       help='출력 경로')
    parser.add_argument('--max_train', type=int, default=1000,
                       help='최대 훈련 샘플 수')
    parser.add_argument('--max_val', type=int, default=100,
                       help='최대 검증 샘플 수')
    parser.add_argument('--max_test', type=int, default=100,
                       help='최대 테스트 샘플 수')
    
    args = parser.parse_args()
    
    max_samples = {
        'train': args.max_train,
        'val': args.max_val,
        'test': args.max_test
    }
    
    process_librispeech_dataset(args.librispeech_path, args.output_path, max_samples)
