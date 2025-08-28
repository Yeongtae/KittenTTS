#!/usr/bin/env python3
"""
데이터 준비 스크립트
LibriSpeech 또는 커스텀 데이터셋을 처리하여 fine-tuning에 사용할 수 있도록 준비합니다.
"""

import os
import argparse
import logging
from pathlib import Path
from typing import Dict, List

# 로컬 모듈 import
from utils.librispeech_processor import process_librispeech_dataset, LibriSpeechProcessor
from utils.ljspeech_processor import process_ljspeech_dataset, LJSpeechProcessor
from utils.data_loader import create_sample_data

def setup_logging():
    """로깅 설정"""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )

def prepare_librispeech_data(librispeech_path: str, output_path: str, 
                            max_samples: Dict[str, int]):
    """LibriSpeech 데이터를 준비합니다."""
    print("🎵 LibriSpeech 데이터 준비 시작")
    
    # 출력 디렉토리 생성
    os.makedirs(output_path, exist_ok=True)
    
    # LibriSpeech 처리
    process_librispeech_dataset(librispeech_path, output_path, max_samples)
    
    print("✅ LibriSpeech 데이터 준비 완료!")

def prepare_ljspeech_data(ljspeech_path: str, output_path: str, 
                         max_samples: Dict[str, int]):
    """LJSpeech 데이터를 준비합니다."""
    print("🎵 LJSpeech 데이터 준비 시작")
    
    # 출력 디렉토리 생성
    os.makedirs(output_path, exist_ok=True)
    
    # LJSpeech 처리 (비율 기반 분할)
    train_ratio = 0.8
    val_ratio = 0.1
    test_ratio = 0.1
    
    process_ljspeech_dataset(ljspeech_path, output_path, train_ratio, val_ratio, test_ratio)
    
    print("✅ LJSpeech 데이터 준비 완료!")

def prepare_custom_data(data_path: str, output_path: str, 
                       max_samples: Dict[str, int]):
    """커스텀 데이터를 준비합니다."""
    print("🎵 커스텀 데이터 준비 시작")
    
    # 출력 디렉토리 생성
    for split in ['train', 'val', 'test']:
        split_path = os.path.join(output_path, split)
        os.makedirs(split_path, exist_ok=True)
        
        # 샘플 데이터 생성
        create_sample_data(split_path, num_samples=max_samples[split])
    
    print("✅ 커스텀 데이터 준비 완료!")

def validate_data_structure(data_path: str):
    """데이터 구조를 검증합니다."""
    print("🔍 데이터 구조 검증 중...")
    
    data_path = Path(data_path)
    required_splits = ['train', 'val', 'test']
    
    for split in required_splits:
        split_path = data_path / split
        if not split_path.exists():
            print(f"❌ {split} 디렉토리가 없습니다: {split_path}")
            return False
        
        # metadata.json 확인
        metadata_path = split_path / 'metadata.json'
        if not metadata_path.exists():
            print(f"❌ {split}/metadata.json이 없습니다")
            return False
        
        # 오디오 파일 확인
        audio_files = list(split_path.glob('*.wav'))
        if not audio_files:
            print(f"❌ {split}에 오디오 파일이 없습니다")
            return False
        
        print(f"✅ {split}: {len(audio_files)}개 오디오 파일")
    
    print("✅ 데이터 구조 검증 완료!")
    return True

def show_data_info(data_path: str):
    """데이터 정보를 표시합니다."""
    print("📊 데이터 정보:")
    
    data_path = Path(data_path)
    total_samples = 0
    
    for split in ['train', 'val', 'test']:
        split_path = data_path / split
        if split_path.exists():
            audio_files = list(split_path.glob('*.wav'))
            metadata_path = split_path / 'metadata.json'
            
            if metadata_path.exists():
                import json
                with open(metadata_path, 'r', encoding='utf-8') as f:
                    metadata = json.load(f)
                
                print(f"  {split}: {len(metadata)}개 샘플, {len(audio_files)}개 오디오 파일")
                total_samples += len(metadata)
            else:
                print(f"  {split}: {len(audio_files)}개 오디오 파일 (메타데이터 없음)")
    
    print(f"  총 샘플 수: {total_samples}개")

def main():
    """메인 함수"""
    parser = argparse.ArgumentParser(description='TTS Fine-tuning 데이터 준비')
    parser.add_argument('--mode', type=str, choices=['librispeech', 'ljspeech', 'custom', 'validate', 'info'],
                       required=True, help='데이터 준비 모드')
    parser.add_argument('--input_path', type=str, help='입력 데이터 경로')
    parser.add_argument('--output_path', type=str, default='finetune/data',
                       help='출력 데이터 경로')
    parser.add_argument('--max_train', type=int, default=1000,
                       help='최대 훈련 샘플 수')
    parser.add_argument('--max_val', type=int, default=100,
                       help='최대 검증 샘플 수')
    parser.add_argument('--max_test', type=int, default=100,
                       help='최대 테스트 샘플 수')
    
    args = parser.parse_args()
    
    # 로깅 설정
    setup_logging()
    
    max_samples = {
        'train': args.max_train,
        'val': args.max_val,
        'test': args.max_test
    }
    
    if args.mode == 'librispeech':
        if not args.input_path:
            print("❌ LibriSpeech 모드에서는 --input_path가 필요합니다.")
            return
        
        prepare_librispeech_data(args.input_path, args.output_path, max_samples)
        
    elif args.mode == 'ljspeech':
        if not args.input_path:
            print("❌ LJSpeech 모드에서는 --input_path가 필요합니다.")
            return
        
        prepare_ljspeech_data(args.input_path, args.output_path, max_samples)
        
    elif args.mode == 'custom':
        if not args.input_path:
            print("❌ Custom 모드에서는 --input_path가 필요합니다.")
            return
        
        prepare_custom_data(args.input_path, args.output_path, max_samples)
        
    elif args.mode == 'validate':
        if not args.input_path:
            args.input_path = args.output_path
        
        validate_data_structure(args.input_path)
        
    elif args.mode == 'info':
        if not args.input_path:
            args.input_path = args.output_path
        
        show_data_info(args.input_path)

if __name__ == "__main__":
    main()
