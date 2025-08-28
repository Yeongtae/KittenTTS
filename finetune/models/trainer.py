import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import os
import logging
import time
from tqdm import tqdm
import numpy as np
from typing import Dict, Any, Optional
import json
import soundfile as sf
from torch.utils.tensorboard import SummaryWriter

from .losses import compute_rtf, compute_metrics_summary

logger = logging.getLogger(__name__)

class TTSTrainer:
    """TTS 학습을 관리하는 트레이너 클래스"""
    
    def __init__(self, model: nn.Module, criterion: nn.Module, optimizer: optim.Optimizer,
                 scheduler: Optional[optim.lr_scheduler._LRScheduler], device: torch.device,
                 config: Dict[str, Any], metrics_calculator):
        self.model = model
        self.criterion = criterion
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = device
        self.config = config
        self.metrics_calculator = metrics_calculator
        
        # 학습 상태
        self.epoch = 0
        self.global_step = 0
        self.best_val_loss = float('inf')
        
        # 로깅 설정
        self.log_dir = config['logging']['log_dir']
        self.save_dir = config['logging']['save_dir']
        os.makedirs(self.save_dir, exist_ok=True)
        
        # TensorBoard 설정
        if config['logging']['use_tensorboard']:
            self.writer = SummaryWriter(log_dir=self.log_dir)
        else:
            self.writer = None
        
        # 학습 설정
        self.log_interval = config['logging']['log_interval']
        self.save_interval = config['logging']['save_interval']
        self.eval_interval = config['logging']['eval_interval']
        self.max_grad_norm = config['training']['max_grad_norm']
        self.gradient_accumulation_steps = config['training']['gradient_accumulation_steps']
        
        # Mixed precision 설정
        self.use_mixed_precision = config['hardware']['mixed_precision']
        if self.use_mixed_precision:
            self.scaler = torch.cuda.amp.GradScaler()
        
        logger.info("TTSTrainer 초기화 완료")
    
    def train(self, train_loader: DataLoader, val_loader: DataLoader, 
              test_loader: DataLoader):
        """학습을 실행합니다."""
        logger.info("학습 시작")
        
        for epoch in range(self.config['training']['num_epochs']):
            self.epoch = epoch
            
            # 훈련 에포크
            train_loss = self._train_epoch(train_loader)
            
            # 검증
            if epoch % self.config['logging']['eval_interval'] == 0:
                val_loss, val_metrics = self._validate(val_loader)
                
                # 모델 저장
                if val_loss < self.best_val_loss:
                    self.best_val_loss = val_loss
                    self._save_checkpoint('best_model.pth')
                
                # 로깅
                self._log_metrics({
                    'train_loss': train_loss,
                    'val_loss': val_loss,
                    **val_metrics
                }, epoch)
            
            # 정기 저장
            if epoch % self.save_interval == 0:
                self._save_checkpoint(f'checkpoint_epoch_{epoch}.pth')
            
            # 스케줄러 업데이트
            if self.scheduler is not None:
                self.scheduler.step()
        
        # 최종 테스트
        test_loss, test_metrics = self._validate(test_loader)
        logger.info(f"최종 테스트 결과: {test_metrics}")
        
        # 최종 모델 저장
        self._save_checkpoint('final_model.pth')
        
        if self.writer:
            self.writer.close()
    
    def _train_epoch(self, train_loader: DataLoader) -> float:
        """한 에포크를 훈련합니다."""
        self.model.train()
        total_loss = 0.0
        num_batches = len(train_loader)
        
        progress_bar = tqdm(train_loader, desc=f'Epoch {self.epoch}')
        
        for batch_idx, batch in enumerate(progress_bar):
            # 배치를 디바이스로 이동
            batch = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v 
                    for k, v in batch.items()}
            
            # Forward pass
            if self.use_mixed_precision:
                with torch.cuda.amp.autocast():
                    predictions = self.model(
                        input_ids=batch['input_ids'],
                        style=batch['style'],
                        speed=batch['speed']
                    )
                    losses = self.criterion(predictions, batch)
                    loss = losses['total']
            else:
                predictions = self.model(
                    input_ids=batch['input_ids'],
                    style=batch['style'],
                    speed=batch['speed']
                )
                losses = self.criterion(predictions, batch)
                loss = losses['total']
            
            # Backward pass
            if self.use_mixed_precision:
                self.scaler.scale(loss).backward()
            else:
                loss.backward()
            
            # Gradient accumulation
            if (batch_idx + 1) % self.gradient_accumulation_steps == 0:
                # Gradient clipping
                if self.use_mixed_precision:
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
                    self.optimizer.step()
                
                self.optimizer.zero_grad()
                self.global_step += 1
            
            # 손실 누적
            total_loss += loss.item()
            
            # 진행률 업데이트
            progress_bar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'avg_loss': f'{total_loss / (batch_idx + 1):.4f}'
            })
            
            # 로깅
            if self.global_step % self.log_interval == 0:
                self._log_training_step(losses, batch_idx)
        
        return total_loss / num_batches
    
    def _validate(self, val_loader: DataLoader) -> tuple:
        """검증을 실행합니다."""
        self.model.eval()
        total_loss = 0.0
        all_metrics = []
        
        with torch.no_grad():
            for batch in tqdm(val_loader, desc='Validation'):
                # 배치를 디바이스로 이동
                batch = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v 
                        for k, v in batch.items()}
                
                # Forward pass
                predictions = self.model(
                    input_ids=batch['input_ids'],
                    style=batch['style'],
                    speed=batch['speed']
                )
                
                # 손실 계산
                losses = self.criterion(predictions, batch)
                total_loss += losses['total'].item()
                
                # 메트릭 계산
                if 'waveform' in predictions and 'audio' in batch:
                    metrics = self.metrics_calculator.compute_metrics(
                        predictions['waveform'], batch['audio']
                    )
                    all_metrics.append(metrics)
        
        avg_loss = total_loss / len(val_loader)
        
        # 메트릭 요약
        if all_metrics:
            metrics_summary = compute_metrics_summary(all_metrics)
        else:
            metrics_summary = {}
        
        return avg_loss, metrics_summary
    
    def _log_training_step(self, losses: Dict[str, torch.Tensor], batch_idx: int):
        """훈련 단계를 로깅합니다."""
        if self.writer:
            for loss_name, loss_value in losses.items():
                self.writer.add_scalar(f'train/{loss_name}', loss_value.item(), self.global_step)
            
            # 학습률 로깅
            current_lr = self.optimizer.param_groups[0]['lr']
            self.writer.add_scalar('train/learning_rate', current_lr, self.global_step)
    
    def _log_metrics(self, metrics: Dict[str, float], epoch: int):
        """메트릭을 로깅합니다."""
        # 콘솔 출력
        logger.info(f"Epoch {epoch} - " + " - ".join([f"{k}: {v:.4f}" for k, v in metrics.items()]))
        
        # TensorBoard 로깅
        if self.writer:
            for metric_name, metric_value in metrics.items():
                self.writer.add_scalar(f'val/{metric_name}', metric_value, epoch)
    
    def _save_checkpoint(self, filename: str):
        """체크포인트를 저장합니다."""
        checkpoint = {
            'epoch': self.epoch,
            'global_step': self.global_step,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict() if self.scheduler else None,
            'best_val_loss': self.best_val_loss,
            'config': self.config
        }
        
        if self.use_mixed_precision:
            checkpoint['scaler_state_dict'] = self.scaler.state_dict()
        
        checkpoint_path = os.path.join(self.save_dir, filename)
        torch.save(checkpoint, checkpoint_path)
        logger.info(f"체크포인트 저장: {checkpoint_path}")
    
    def load_checkpoint(self, checkpoint_path: str):
        """체크포인트를 로드합니다."""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        if checkpoint['scheduler_state_dict'] and self.scheduler:
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        
        if 'scaler_state_dict' in checkpoint and self.use_mixed_precision:
            self.scaler.load_state_dict(checkpoint['scaler_state_dict'])
        
        self.epoch = checkpoint['epoch']
        self.global_step = checkpoint['global_step']
        self.best_val_loss = checkpoint['best_val_loss']
        
        logger.info(f"체크포인트 로드 완료: {checkpoint_path}")
        logger.info(f"에포크: {self.epoch}, 스텝: {self.global_step}")
    
    def generate_sample(self, text: str, style: str = 'default', speed: float = 1.0):
        """샘플을 생성합니다."""
        self.model.eval()
        
        # 텍스트 전처리 (간단한 구현)
        tokens = text.lower().split()
        input_ids = torch.tensor([hash(token) % 1000 for token in tokens], dtype=torch.long)
        input_ids = input_ids.unsqueeze(0).to(self.device)
        
        # 스타일 임베딩
        style_embedding = torch.randn(1, 256).to(self.device)
        
        # 속도
        speed_tensor = torch.tensor([[speed]], dtype=torch.float32).to(self.device)
        
        # 생성
        with torch.no_grad():
            start_time = time.time()
            predictions = self.model(input_ids, style_embedding, speed_tensor)
            generation_time = time.time() - start_time
        
        # RTF 계산
        audio_duration = len(predictions['waveform'][0]) / self.config['data']['sample_rate']
        rtf = compute_rtf(generation_time, audio_duration)
        
        return {
            'waveform': predictions['waveform'][0].cpu().numpy(),
            'duration': predictions['duration'].item(),
            'generation_time': generation_time,
            'rtf': rtf
        }
    
    def save_audio_sample(self, waveform: np.ndarray, filename: str):
        """오디오 샘플을 저장합니다."""
        audio_path = os.path.join(self.log_dir, filename)
        sf.write(audio_path, waveform, self.config['data']['sample_rate'])
        logger.info(f"오디오 샘플 저장: {audio_path}")
