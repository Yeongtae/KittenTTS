import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio
import numpy as np
from typing import Dict, Tuple

class TTSLoss(nn.Module):
    """TTS 학습을 위한 종합 손실 함수"""
    
    def __init__(self, config: Dict):
        super().__init__()
        self.config = config
        self.loss_weights = config['training']['loss_weights']
        
        # 개별 손실 함수들
        self.l1_loss = nn.L1Loss()
        self.l2_loss = nn.MSELoss()
        
        # 오디오 특성 추출을 위한 mel spectrogram
        self.mel_transform = torchaudio.transforms.MelSpectrogram(
            sample_rate=config['data']['sample_rate'],
            n_fft=config['data']['audio']['n_fft'],
            hop_length=config['data']['audio']['hop_length'],
            win_length=config['data']['audio']['win_length'],
            n_mels=config['data']['audio']['mel_channels'],
            f_min=config['data']['audio']['mel_fmin'],
            f_max=config['data']['audio']['mel_fmax']
        )
        
    def forward(self, predictions: Dict[str, torch.Tensor], 
                targets: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """손실을 계산합니다."""
        
        losses = {}
        
        # 1. L1 Loss (파형 재구성)
        if 'waveform' in predictions and 'audio' in targets:
            l1_loss = self.l1_loss(predictions['waveform'], targets['audio'])
            losses['l1'] = l1_loss
        
        # 2. L2 Loss (스펙트로그램 재구성)
        if 'waveform' in predictions and 'audio' in targets:
            # 예측된 파형의 mel spectrogram
            pred_mel = self.mel_transform(predictions['waveform'])
            # 타겟 파형의 mel spectrogram
            target_mel = self.mel_transform(targets['audio'])
            
            l2_loss = self.l2_loss(pred_mel, target_mel)
            losses['l2'] = l2_loss
        
        # 3. Perceptual Loss (고수준 특성)
        if 'waveform' in predictions and 'audio' in targets:
            perceptual_loss = self._compute_perceptual_loss(
                predictions['waveform'], targets['audio']
            )
            losses['perceptual'] = perceptual_loss
        
        # 4. Duration Loss (지속 시간 정확도)
        if 'duration' in predictions and 'duration' in targets:
            duration_loss = self.l1_loss(predictions['duration'], targets['duration'])
            losses['duration'] = duration_loss
        
        # 5. Style Loss (스타일 일관성)
        if 'style' in predictions and 'style' in targets:
            style_loss = self._compute_style_loss(
                predictions.get('style_features', None),
                targets.get('style_features', None)
            )
            losses['style'] = style_loss
        
        # 가중 손실 계산
        total_loss = 0.0
        for loss_name, loss_value in losses.items():
            weight = self.loss_weights.get(loss_name, 1.0)
            total_loss += weight * loss_value
        
        losses['total'] = total_loss
        
        return losses
    
    def _compute_perceptual_loss(self, pred_audio: torch.Tensor, 
                                target_audio: torch.Tensor) -> torch.Tensor:
        """Perceptual loss를 계산합니다."""
        # 간단한 구현: 고주파 성분의 차이
        # 실제로는 VGG나 다른 사전 훈련된 모델 사용
        
        # 고주파 필터 적용
        high_pass_filter = torch.tensor([-0.1, 0.2, -0.1], dtype=torch.float32)
        high_pass_filter = high_pass_filter.view(1, 1, -1).to(pred_audio.device)
        
        pred_high = F.conv1d(pred_audio.unsqueeze(1), high_pass_filter, padding=1)
        target_high = F.conv1d(target_audio.unsqueeze(1), high_pass_filter, padding=1)
        
        perceptual_loss = F.mse_loss(pred_high, target_high)
        
        return perceptual_loss
    
    def _compute_style_loss(self, pred_style: torch.Tensor, 
                           target_style: torch.Tensor) -> torch.Tensor:
        """스타일 손실을 계산합니다."""
        if pred_style is None or target_style is None:
            return torch.tensor(0.0, device=pred_style.device if pred_style is not None else 'cpu')
        
        # 코사인 유사도 기반 손실
        cos_sim = F.cosine_similarity(pred_style, target_style, dim=-1)
        style_loss = 1.0 - cos_sim.mean()
        
        return style_loss

class AudioMetrics:
    """오디오 품질 메트릭 계산"""
    
    def __init__(self, sample_rate: int = 24000):
        self.sample_rate = sample_rate
        
    def compute_metrics(self, pred_audio: torch.Tensor, 
                       target_audio: torch.Tensor) -> Dict[str, float]:
        """오디오 품질 메트릭을 계산합니다."""
        metrics = {}
        
        # 1. SNR (Signal-to-Noise Ratio)
        snr = self._compute_snr(pred_audio, target_audio)
        metrics['snr'] = snr
        
        # 2. PESQ (Perceptual Evaluation of Speech Quality)
        pesq = self._compute_pesq(pred_audio, target_audio)
        metrics['pesq'] = pesq
        
        # 3. STOI (Short-Time Objective Intelligibility)
        stoi = self._compute_stoi(pred_audio, target_audio)
        metrics['stoi'] = stoi
        
        return metrics
    
    def _compute_snr(self, pred_audio: torch.Tensor, 
                    target_audio: torch.Tensor) -> float:
        """SNR을 계산합니다."""
        noise = pred_audio - target_audio
        signal_power = torch.mean(target_audio ** 2)
        noise_power = torch.mean(noise ** 2)
        
        if noise_power == 0:
            return float('inf')
        
        snr = 10 * torch.log10(signal_power / noise_power)
        return snr.item()
    
    def _compute_pesq(self, pred_audio: torch.Tensor, 
                     target_audio: torch.Tensor) -> float:
        """PESQ를 계산합니다 (간단한 근사)."""
        # 실제 PESQ는 복잡한 알고리즘이므로 간단한 근사 사용
        mse = F.mse_loss(pred_audio, target_audio)
        pesq = 4.5 - 2.5 * torch.log10(mse + 1e-8)
        return torch.clamp(pesq, 1.0, 4.5).item()
    
    def _compute_stoi(self, pred_audio: torch.Tensor, 
                     target_audio: torch.Tensor) -> float:
        """STOI를 계산합니다 (간단한 근사)."""
        # 실제 STOI는 복잡한 알고리즘이므로 간단한 근사 사용
        correlation = torch.corrcoef(
            torch.stack([pred_audio.flatten(), target_audio.flatten()])
        )[0, 1]
        stoi = (correlation + 1) / 2  # 0~1 범위로 정규화
        return stoi.item()

class DurationLoss(nn.Module):
    """지속 시간 손실"""
    
    def __init__(self):
        super().__init__()
        self.l1_loss = nn.L1Loss()
        self.l2_loss = nn.MSELoss()
    
    def forward(self, pred_duration: torch.Tensor, 
                target_duration: torch.Tensor) -> torch.Tensor:
        """지속 시간 손실을 계산합니다."""
        l1_loss = self.l1_loss(pred_duration, target_duration)
        l2_loss = self.l2_loss(pred_duration, target_duration)
        
        # L1과 L2의 조합
        total_loss = 0.7 * l1_loss + 0.3 * l2_loss
        
        return total_loss

class StyleConsistencyLoss(nn.Module):
    """스타일 일관성 손실"""
    
    def __init__(self):
        super().__init__()
        self.cosine_loss = nn.CosineEmbeddingLoss()
    
    def forward(self, pred_style: torch.Tensor, 
                target_style: torch.Tensor) -> torch.Tensor:
        """스타일 일관성 손실을 계산합니다."""
        # 코사인 임베딩 손실
        target_ones = torch.ones(pred_style.size(0), device=pred_style.device)
        loss = self.cosine_loss(pred_style, target_style, target_ones)
        
        return loss

def compute_rtf(generation_time: float, audio_duration: float) -> float:
    """Real Time Factor를 계산합니다."""
    if audio_duration == 0:
        return float('inf')
    return generation_time / audio_duration

def compute_metrics_summary(metrics_list: list) -> Dict[str, float]:
    """메트릭들의 요약 통계를 계산합니다."""
    if not metrics_list:
        return {}
    
    summary = {}
    for metric_name in metrics_list[0].keys():
        values = [m[metric_name] for m in metrics_list if metric_name in m]
        if values:
            summary[f"{metric_name}_mean"] = np.mean(values)
            summary[f"{metric_name}_std"] = np.std(values)
            summary[f"{metric_name}_min"] = np.min(values)
            summary[f"{metric_name}_max"] = np.max(values)
    
    return summary
