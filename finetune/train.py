import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import yaml
import os
import logging
import time
from tqdm import tqdm
import numpy as np
from typing import Dict, Any
import argparse

# 로컬 모듈 import
from utils.onnx_converter import convert_onnx_to_pytorch
from utils.data_loader import TTSDataLoader, create_sample_data
from models.losses import TTSLoss, AudioMetrics, compute_rtf
from models.trainer import TTSTrainer

def setup_logging(log_dir: str):
    """로깅 설정"""
    os.makedirs(log_dir, exist_ok=True)
    
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(os.path.join(log_dir, 'training.log')),
            logging.StreamHandler()
        ]
    )

def load_config(config_path: str) -> Dict[str, Any]:
    """설정 파일을 로드합니다."""
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    return config

def setup_device(config: Dict[str, Any]) -> torch.device:
    """디바이스를 설정합니다."""
    device_name = config['hardware']['device']
    
    if device_name == 'cuda' and torch.cuda.is_available():
        device = torch.device('cuda')
        logging.info(f"CUDA 사용: {torch.cuda.get_device_name()}")
        logging.info(f"GPU 메모리: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    else:
        device = torch.device('cpu')
        logging.info("CPU 사용")
    
    return device

def create_model(config: Dict[str, Any], device: torch.device):
    """모델을 생성합니다."""
    logging.info("모델 생성 중...")
    
    # ONNX 모델을 PyTorch로 변환
    model = convert_onnx_to_pytorch(config['model']['onnx_path'], config)
    
    # 디바이스로 이동
    model = model.to(device)
    
    # 모델 정보 출력
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    logging.info(f"모델 생성 완료")
    logging.info(f"총 파라미터: {total_params:,}")
    logging.info(f"학습 가능 파라미터: {trainable_params:,}")
    
    return model

def create_optimizer(model: nn.Module, config: Dict[str, Any]):
    """옵티마이저를 생성합니다."""
    optimizer_config = config['optimizer']
    
    if optimizer_config['type'].lower() == 'adamw':
        optimizer = optim.AdamW(
            model.parameters(),
            lr=optimizer_config['lr'],
            betas=tuple(optimizer_config['betas']),
            eps=optimizer_config['eps'],
            weight_decay=config['training']['weight_decay']
        )
    elif optimizer_config['type'].lower() == 'adam':
        optimizer = optim.Adam(
            model.parameters(),
            lr=optimizer_config['lr'],
            betas=tuple(optimizer_config['betas']),
            eps=optimizer_config['eps'],
            weight_decay=config['training']['weight_decay']
        )
    else:
        raise ValueError(f"지원하지 않는 옵티마이저: {optimizer_config['type']}")
    
    return optimizer

def create_scheduler(optimizer, config: Dict[str, Any]):
    """스케줄러를 생성합니다."""
    scheduler_config = config['scheduler']
    
    if scheduler_config['type'].lower() == 'cosine':
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=scheduler_config['max_steps'],
            eta_min=1e-6
        )
    elif scheduler_config['type'].lower() == 'step':
        scheduler = optim.lr_scheduler.StepLR(
            optimizer,
            step_size=scheduler_config.get('step_size', 1000),
            gamma=scheduler_config.get('gamma', 0.9)
        )
    else:
        scheduler = None
    
    return scheduler

def prepare_data(config: Dict[str, Any]):
    """데이터를 준비합니다."""
    logging.info("데이터 준비 중...")
    
    # 데이터 디렉토리 생성
    for data_path in [config['data']['train_data_path'], 
                     config['data']['val_data_path'], 
                     config['data']['test_data_path']]:
        os.makedirs(data_path, exist_ok=True)
        
        # 샘플 데이터 생성 (실제 데이터가 없는 경우)
        if not os.listdir(data_path):
            logging.info(f"샘플 데이터 생성: {data_path}")
            create_sample_data(data_path, num_samples=50)
    
    # 데이터 로더 생성
    data_loader = TTSDataLoader(config)
    train_loader, val_loader, test_loader = data_loader.create_dataloaders()
    
    logging.info(f"데이터 준비 완료")
    logging.info(f"훈련 샘플: {len(train_loader.dataset)}")
    logging.info(f"검증 샘플: {len(val_loader.dataset)}")
    logging.info(f"테스트 샘플: {len(test_loader.dataset)}")
    
    return train_loader, val_loader, test_loader

def main():
    """메인 함수"""
    parser = argparse.ArgumentParser(description='KittenTTS Fine-tuning')
    parser.add_argument('--config', type=str, default='configs/config.yaml',
                       help='설정 파일 경로')
    parser.add_argument('--resume', type=str, default=None,
                       help='재개할 체크포인트 경로')
    parser.add_argument('--debug', action='store_true',
                       help='디버그 모드')
    
    args = parser.parse_args()
    
    # 설정 로드
    config = load_config(args.config)
    
    # 로깅 설정
    setup_logging(config['logging']['log_dir'])
    logging.info("KittenTTS Fine-tuning 시작")
    
    # 디바이스 설정
    device = setup_device(config)
    
    # 데이터 준비
    train_loader, val_loader, test_loader = prepare_data(config)
    
    # 모델 생성
    model = create_model(config, device)
    
    # 손실 함수 생성
    criterion = TTSLoss(config).to(device)
    
    # 옵티마이저 생성
    optimizer = create_optimizer(model, config)
    
    # 스케줄러 생성
    scheduler = create_scheduler(optimizer, config)
    
    # 메트릭 계산기 생성
    metrics_calculator = AudioMetrics(config['data']['sample_rate'])
    
    # 트레이너 생성
    trainer = TTSTrainer(
        model=model,
        criterion=criterion,
        optimizer=optimizer,
        scheduler=scheduler,
        device=device,
        config=config,
        metrics_calculator=metrics_calculator
    )
    
    # 체크포인트에서 재개
    if args.resume:
        logging.info(f"체크포인트에서 재개: {args.resume}")
        trainer.load_checkpoint(args.resume)
    
    # 학습 시작
    logging.info("학습 시작")
    trainer.train(train_loader, val_loader, test_loader)
    
    logging.info("학습 완료")

if __name__ == "__main__":
    main()
