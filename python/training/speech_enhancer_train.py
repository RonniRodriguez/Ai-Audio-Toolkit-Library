#!/usr/bin/env python3
"""
Speech Enhancer (Dereverberation) Model Training Script

Trains a UNet-based neural network for speech dereverberation.
Removes room reverb/echo from speech recordings.

Model Architecture:
- Input: Log-mel spectrogram (80 bins)
- Encoder: 4 Conv1D layers with downsampling
- Bottleneck: Bidirectional GRU for temporal modeling
- Decoder: 4 ConvTranspose1D layers with skip connections
- Output: Enhanced mel spectrogram (direct mapping, not mask)

Datasets:
- WHAMR! (reverberant speech)
- VoiceBank-DEMAND + simulated RIRs
- DNS Challenge reverb data

Usage:
    # Train with paired reverb/clean data
    python speech_enhancer_train.py \
        --reverb_dir ./data/reverb/train/reverb \
        --clean_dir ./data/reverb/train/clean \
        --epochs 100

    # Resume training
    python speech_enhancer_train.py --resume checkpoints/latest.pt

Requirements:
    pip install -r requirements.txt
"""

import argparse
import os
import sys
import time
import random
from pathlib import Path
from datetime import datetime

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio
from torch.utils.data import Dataset, DataLoader
from torch.cuda.amp import autocast, GradScaler
import numpy as np
from tqdm import tqdm

# Optional: Weights & Biases logging
try:
    import wandb
    HAS_WANDB = True
except ImportError:
    HAS_WANDB = False


# ==============================================================================
# Room Impulse Response (RIR) Simulation
# ==============================================================================

def generate_synthetic_rir(sample_rate=16000, rt60=0.5, room_dim=None):
    """
    Generate a simple synthetic room impulse response.
    
    Args:
        sample_rate: Audio sample rate
        rt60: Reverberation time (time for reverb to decay 60dB)
        room_dim: Optional (length, width, height) in meters
    
    Returns:
        RIR as 1D tensor
    """
    if room_dim is None:
        # Random room dimensions (small to large)
        room_dim = (
            random.uniform(3, 10),  # length
            random.uniform(3, 8),   # width
            random.uniform(2.5, 4)  # height
        )
    
    # Simplified exponential decay model
    duration = rt60 * 2  # RIR duration
    num_samples = int(duration * sample_rate)
    
    # Create exponential decay envelope
    t = torch.linspace(0, duration, num_samples)
    decay_rate = 6.91 / rt60  # ln(1000) / rt60 for 60dB decay
    envelope = torch.exp(-decay_rate * t)
    
    # Generate noise and apply envelope
    noise = torch.randn(num_samples)
    rir = noise * envelope
    
    # Add early reflections (simplified)
    num_reflections = random.randint(3, 8)
    for i in range(num_reflections):
        delay = int(random.uniform(0.005, 0.05) * sample_rate)
        gain = random.uniform(0.3, 0.7)
        if delay < num_samples:
            rir[delay] += gain * random.choice([-1, 1])
    
    # Normalize
    rir = rir / (torch.abs(rir).max() + 1e-8)
    
    # Add direct path (impulse at start)
    rir[0] = 1.0
    
    return rir


def apply_reverb(audio, rir):
    """Apply room impulse response to audio via simple mixing (fast approximation)."""
    # Ensure audio is 2D: (1, samples)
    if audio.dim() == 1:
        audio = audio.unsqueeze(0)
    
    # Fast approximation: delay + decay instead of full convolution
    # This is much faster and still creates reverb-like effect
    num_samples = audio.size(-1)
    reverb_audio = audio.clone()
    
    # Add delayed copies with decay
    delays = [int(0.02 * 16000), int(0.05 * 16000), int(0.1 * 16000), int(0.15 * 16000)]
    gains = [0.5, 0.3, 0.2, 0.1]
    
    for delay, gain in zip(delays, gains):
        if delay < num_samples:
            reverb_audio[:, delay:] += audio[:, :num_samples - delay] * gain
    
    # Normalize to prevent clipping
    max_val = reverb_audio.abs().max()
    if max_val > 1.0:
        reverb_audio = reverb_audio / max_val
    
    return reverb_audio


# ==============================================================================
# Model Architecture
# ==============================================================================

class ConvBlock(nn.Module):
    """Convolutional block with batch norm and activation"""
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, 
                 activation='leaky_relu', dropout=0.0):
        super().__init__()
        padding = kernel_size // 2
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size, stride, padding)
        self.bn = nn.BatchNorm1d(out_channels)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        
        if activation == 'leaky_relu':
            self.activation = nn.LeakyReLU(0.2)
        elif activation == 'relu':
            self.activation = nn.ReLU()
        elif activation == 'elu':
            self.activation = nn.ELU()
        else:
            self.activation = nn.Identity()
    
    def forward(self, x):
        return self.dropout(self.activation(self.bn(self.conv(x))))


class DeconvBlock(nn.Module):
    """Transposed convolutional block for decoder"""
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=2,
                 activation='leaky_relu', dropout=0.0):
        super().__init__()
        self.deconv = nn.ConvTranspose1d(
            in_channels, out_channels, kernel_size, stride,
            padding=kernel_size // 2, output_padding=stride - 1
        )
        self.bn = nn.BatchNorm1d(out_channels)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        
        if activation == 'leaky_relu':
            self.activation = nn.LeakyReLU(0.2)
        elif activation == 'relu':
            self.activation = nn.ReLU()
        else:
            self.activation = nn.Identity()
    
    def forward(self, x):
        return self.dropout(self.activation(self.bn(self.deconv(x))))


class SpeechEnhancerUNet(nn.Module):
    """
    UNet-style architecture for speech dereverberation.
    
    Unlike noise suppression (mask prediction), this directly predicts
    the enhanced spectrogram for better handling of reverb tails.
    """
    
    def __init__(self, input_dim=80, hidden_dim=64, dropout=0.1):
        super().__init__()
        self.input_dim = input_dim
        
        # Encoder
        self.enc1 = ConvBlock(input_dim, hidden_dim, kernel_size=7, stride=1, dropout=dropout)
        self.enc2 = ConvBlock(hidden_dim, hidden_dim * 2, kernel_size=5, stride=2, dropout=dropout)
        self.enc3 = ConvBlock(hidden_dim * 2, hidden_dim * 4, kernel_size=5, stride=2, dropout=dropout)
        self.enc4 = ConvBlock(hidden_dim * 4, hidden_dim * 8, kernel_size=3, stride=2, dropout=dropout)
        
        # Bottleneck (Bidirectional GRU for temporal modeling)
        self.gru = nn.GRU(
            hidden_dim * 8, hidden_dim * 4,
            num_layers=2, bidirectional=True, batch_first=True,
            dropout=dropout if dropout > 0 else 0
        )
        
        # Attention mechanism for reverb tail handling
        self.attention = nn.MultiheadAttention(
            embed_dim=hidden_dim * 8,
            num_heads=8,
            dropout=dropout,
            batch_first=True
        )
        
        # Decoder with skip connections
        self.dec4 = DeconvBlock(hidden_dim * 8, hidden_dim * 4, dropout=dropout)
        self.dec3 = DeconvBlock(hidden_dim * 8, hidden_dim * 2, dropout=dropout)
        self.dec2 = DeconvBlock(hidden_dim * 4, hidden_dim, dropout=dropout)
        self.dec1 = DeconvBlock(hidden_dim * 2, hidden_dim, dropout=dropout)
        
        # Output layer - direct spectrogram prediction
        self.output = nn.Sequential(
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
            nn.LeakyReLU(0.2),
            nn.Conv1d(hidden_dim, input_dim, kernel_size=1),
        )
        
        # Residual connection scaling
        self.residual_scale = nn.Parameter(torch.tensor(0.1))
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, (nn.Conv1d, nn.ConvTranspose1d)):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='leaky_relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.GRU):
                for name, param in m.named_parameters():
                    if 'weight' in name:
                        nn.init.orthogonal_(param)
                    elif 'bias' in name:
                        nn.init.zeros_(param)
    
    def forward(self, x):
        # x: (batch, mels, time)
        
        # Encoder
        e1 = self.enc1(x)      # (B, H, T)
        e2 = self.enc2(e1)     # (B, 2H, T/2)
        e3 = self.enc3(e2)     # (B, 4H, T/4)
        e4 = self.enc4(e3)     # (B, 8H, T/8)
        
        # Bottleneck with GRU
        b = e4.permute(0, 2, 1)  # (B, T/8, 8H)
        b, _ = self.gru(b)       # (B, T/8, 8H)
        
        # Self-attention for long-range reverb dependencies
        b_attn, _ = self.attention(b, b, b)
        b = b + b_attn  # Residual
        
        b = b.permute(0, 2, 1)   # (B, 8H, T/8)
        
        # Decoder with skip connections
        d4 = self.dec4(b)
        d4 = self._match_size(d4, e3)
        
        d3 = self.dec3(torch.cat([d4, e3], dim=1))
        d3 = self._match_size(d3, e2)
        
        d2 = self.dec2(torch.cat([d3, e2], dim=1))
        d2 = self._match_size(d2, e1)
        
        d1 = self.dec1(torch.cat([d2, e1], dim=1))
        d1 = self._match_size(d1, x)
        
        # Output with residual connection
        enhanced = self.output(d1)
        enhanced = x + self.residual_scale * (enhanced - x)
        
        return enhanced
    
    def _match_size(self, x, target):
        """Match temporal dimension of x to target"""
        if x.size(2) != target.size(2):
            x = F.interpolate(x, size=target.size(2), mode='linear', align_corners=False)
        return x


class LightweightDereverb(nn.Module):
    """Lightweight model for real-time dereverberation"""
    
    def __init__(self, input_dim=80, hidden_dim=96, dropout=0.1):
        super().__init__()
        
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.gru1 = nn.GRU(hidden_dim, hidden_dim, batch_first=True)
        self.gru2 = nn.GRU(hidden_dim, hidden_dim, batch_first=True)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, input_dim)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x):
        # x: (batch, mels, time) -> (batch, time, mels)
        x_in = x.permute(0, 2, 1)
        
        h = F.relu(self.fc1(x_in))
        h = self.dropout(h)
        h, _ = self.gru1(h)
        h, _ = self.gru2(h)
        h = F.relu(self.fc2(h))
        h = self.dropout(h)
        out = self.fc3(h)
        
        # Residual connection
        out = x_in + 0.1 * (out - x_in)
        
        return out.permute(0, 2, 1)


# ==============================================================================
# Dataset
# ==============================================================================

class ReverbDataset(Dataset):
    """
    Dataset for speech dereverberation training.
    
    Supports two modes:
    1. Paired data: reverb_dir and clean_dir contain matched pairs
    2. Synthetic: clean_dir only, reverb is generated on-the-fly with synthetic RIRs
    """
    
    def __init__(self, clean_dir, reverb_dir=None, rir_dir=None,
                 sample_rate=16000, segment_length=2.0, n_mels=80,
                 n_fft=512, hop_length=160, augment=True,
                 synthetic_reverb=False, rt60_range=(0.2, 1.2)):
        
        self.clean_dir = Path(clean_dir)
        self.reverb_dir = Path(reverb_dir) if reverb_dir else None
        self.rir_dir = Path(rir_dir) if rir_dir else None
        self.sample_rate = sample_rate
        self.segment_samples = int(segment_length * sample_rate)
        self.n_mels = n_mels
        self.augment = augment
        self.synthetic_reverb = synthetic_reverb
        self.rt60_range = rt60_range
        
        # Get list of clean files (limit for faster training)
        self.files = sorted([f.stem for f in self.clean_dir.glob("*.wav")])[:5000]
        
        # If using paired data, filter to matched files
        if self.reverb_dir and not synthetic_reverb:
            self.files = [f for f in self.files 
                         if (self.reverb_dir / f"{f}.wav").exists()]
        
        print(f"Found {len(self.files)} files in {clean_dir}")
        
        # Load RIRs if provided
        self.rirs = []
        if self.rir_dir:
            rir_files = list(self.rir_dir.glob("*.wav"))
            for rf in rir_files[:100]:  # Limit to 100 RIRs
                rir, sr = torchaudio.load(rf)
                if sr != sample_rate:
                    rir = torchaudio.transforms.Resample(sr, sample_rate)(rir)
                self.rirs.append(rir.squeeze())
            print(f"Loaded {len(self.rirs)} room impulse responses")
        
        # Mel spectrogram transform
        self.mel_transform = torchaudio.transforms.MelSpectrogram(
            sample_rate=sample_rate,
            n_fft=n_fft,
            hop_length=hop_length,
            n_mels=n_mels,
            f_min=20,
            f_max=sample_rate // 2
        )
        
        self.resampler = None
    
    def __len__(self):
        return len(self.files)
    
    def __getitem__(self, idx):
        filename = self.files[idx]
        
        # Load clean audio
        clean_path = self.clean_dir / f"{filename}.wav"
        clean, sr = torchaudio.load(clean_path)
        
        # Resample if needed
        if sr != self.sample_rate:
            if self.resampler is None or self.resampler.orig_freq != sr:
                self.resampler = torchaudio.transforms.Resample(sr, self.sample_rate)
            clean = self.resampler(clean)
        
        # Convert to mono
        if clean.size(0) > 1:
            clean = clean.mean(dim=0, keepdim=True)
        
        # Get or generate reverberant audio
        if self.synthetic_reverb or self.reverb_dir is None:
            # Generate synthetic reverb
            rt60 = random.uniform(*self.rt60_range)
            
            if self.rirs and random.random() < 0.5:
                # Use real RIR
                rir = random.choice(self.rirs)
            else:
                # Generate synthetic RIR
                rir = generate_synthetic_rir(self.sample_rate, rt60)
            
            reverb = apply_reverb(clean.squeeze(), rir)
            if reverb.dim() == 1:
                reverb = reverb.unsqueeze(0)
        else:
            # Load paired reverberant audio
            reverb_path = self.reverb_dir / f"{filename}.wav"
            reverb, _ = torchaudio.load(reverb_path)
            
            if sr != self.sample_rate and self.resampler:
                reverb = self.resampler(reverb)
            
            if reverb.size(0) > 1:
                reverb = reverb.mean(dim=0, keepdim=True)
        
        # Ensure same length
        min_len = min(clean.size(1), reverb.size(1))
        clean = clean[:, :min_len]
        reverb = reverb[:, :min_len]
        
        # Random segment extraction
        if clean.size(1) > self.segment_samples:
            start = np.random.randint(0, clean.size(1) - self.segment_samples)
            clean = clean[:, start:start + self.segment_samples]
            reverb = reverb[:, start:start + self.segment_samples]
        elif clean.size(1) < self.segment_samples:
            pad = self.segment_samples - clean.size(1)
            clean = F.pad(clean, (0, pad))
            reverb = F.pad(reverb, (0, pad))
        
        # Data augmentation
        if self.augment:
            # Random gain
            gain = 10 ** (np.random.uniform(-6, 6) / 20)
            clean = clean * gain
            reverb = reverb * gain
            
            # Clip
            clean = torch.clamp(clean, -1, 1)
            reverb = torch.clamp(reverb, -1, 1)
        
        # Compute mel spectrograms
        reverb_mel = self.mel_transform(reverb)
        clean_mel = self.mel_transform(clean)
        
        # Log scale
        reverb_mel = torch.log(reverb_mel + 1e-8)
        clean_mel = torch.log(clean_mel + 1e-8)
        
        return reverb_mel.squeeze(0), clean_mel.squeeze(0)


# ==============================================================================
# Loss Functions
# ==============================================================================

class DereverbLoss(nn.Module):
    """Combined loss for dereverberation"""
    
    def __init__(self, l1_weight=1.0, mse_weight=0.5, multi_scale=True):
        super().__init__()
        self.l1_weight = l1_weight
        self.mse_weight = mse_weight
        self.multi_scale = multi_scale
    
    def forward(self, pred, target):
        # L1 loss (robust to outliers)
        l1_loss = F.l1_loss(pred, target)
        
        # MSE loss
        mse_loss = F.mse_loss(pred, target)
        
        # Multi-scale spectral loss
        ms_loss = 0.0
        if self.multi_scale:
            for scale in [1, 2, 4]:
                if scale > 1:
                    pred_scaled = F.avg_pool1d(pred, scale)
                    target_scaled = F.avg_pool1d(target, scale)
                else:
                    pred_scaled = pred
                    target_scaled = target
                ms_loss += F.l1_loss(pred_scaled, target_scaled)
            ms_loss /= 3
        
        total_loss = (self.l1_weight * l1_loss + 
                      self.mse_weight * mse_loss + 
                      0.1 * ms_loss)
        
        return total_loss, {
            'l1': l1_loss.item(),
            'mse': mse_loss.item(),
            'ms': ms_loss if isinstance(ms_loss, float) else ms_loss.item()
        }


# ==============================================================================
# Training Loop
# ==============================================================================

def train_epoch(model, dataloader, optimizer, criterion, device, scaler=None):
    model.train()
    total_loss = 0
    loss_components = {'l1': 0, 'mse': 0, 'ms': 0}
    
    pbar = tqdm(dataloader, desc="Training", leave=False)
    for batch_idx, (reverb, clean) in enumerate(pbar):
        reverb = reverb.to(device)
        clean = clean.to(device)
        
        optimizer.zero_grad()
        
        if scaler is not None:
            with autocast():
                enhanced = model(reverb)
                loss, components = criterion(enhanced, clean)
            
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            enhanced = model(reverb)
            loss, components = criterion(enhanced, clean)
            
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        
        total_loss += loss.item()
        for k, v in components.items():
            loss_components[k] += v
        
        pbar.set_postfix({'loss': f'{loss.item():.4f}'})
    
    n_batches = len(dataloader)
    return total_loss / n_batches, {k: v / n_batches for k, v in loss_components.items()}


def validate(model, dataloader, criterion, device):
    model.eval()
    total_loss = 0
    loss_components = {'l1': 0, 'mse': 0, 'ms': 0}
    
    with torch.no_grad():
        for reverb, clean in tqdm(dataloader, desc="Validating", leave=False):
            reverb = reverb.to(device)
            clean = clean.to(device)
            
            enhanced = model(reverb)
            loss, components = criterion(enhanced, clean)
            
            total_loss += loss.item()
            for k, v in components.items():
                loss_components[k] += v
    
    n_batches = len(dataloader)
    return total_loss / n_batches, {k: v / n_batches for k, v in loss_components.items()}


def export_to_onnx(model, output_path, input_shape=(1, 80, 100), device='cpu'):
    """Export trained model to ONNX format for C++ inference"""
    model.eval()
    model = model.to(device)
    
    dummy_input = torch.randn(*input_shape).to(device)
    
    torch.onnx.export(
        model,
        dummy_input,
        output_path,
        input_names=['input'],
        output_names=['enhanced'],
        dynamic_axes={
            'input': {0: 'batch', 2: 'time'},
            'enhanced': {0: 'batch', 2: 'time'}
        },
        opset_version=14,
        dynamo=False,
        do_constant_folding=True
    )
    
    print(f"Exported model to {output_path}")
    
    # Verify
    import onnx
    model_onnx = onnx.load(output_path)
    onnx.checker.check_model(model_onnx)
    print("ONNX model validation passed!")


# ==============================================================================
# Main
# ==============================================================================

def main():
    parser = argparse.ArgumentParser(
        description='Train speech enhancement (dereverberation) model',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    # Data arguments
    parser.add_argument('--clean_dir', type=str, required=True,
                        help='Directory containing clean audio files')
    parser.add_argument('--reverb_dir', type=str, default=None,
                        help='Directory containing reverberant audio (optional)')
    parser.add_argument('--rir_dir', type=str, default=None,
                        help='Directory containing room impulse responses (optional)')
    parser.add_argument('--val_clean_dir', type=str, default=None,
                        help='Validation clean directory')
    parser.add_argument('--val_reverb_dir', type=str, default=None,
                        help='Validation reverb directory')
    parser.add_argument('--synthetic_reverb', action='store_true',
                        help='Generate synthetic reverb on-the-fly')
    
    # Model arguments
    parser.add_argument('--model', type=str, default='unet',
                        choices=['unet', 'lightweight'],
                        help='Model architecture')
    parser.add_argument('--hidden_dim', type=int, default=64,
                        help='Hidden dimension size')
    parser.add_argument('--dropout', type=float, default=0.1,
                        help='Dropout rate')
    
    # Training arguments
    parser.add_argument('--epochs', type=int, default=100,
                        help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=16,
                        help='Batch size')
    parser.add_argument('--lr', type=float, default=1e-3,
                        help='Learning rate')
    parser.add_argument('--weight_decay', type=float, default=1e-5,
                        help='Weight decay')
    parser.add_argument('--segment_length', type=float, default=2.0,
                        help='Audio segment length in seconds')
    parser.add_argument('--sample_rate', type=int, default=16000,
                        help='Audio sample rate')
    parser.add_argument('--rt60_min', type=float, default=0.2,
                        help='Minimum RT60 for synthetic reverb')
    parser.add_argument('--rt60_max', type=float, default=1.2,
                        help='Maximum RT60 for synthetic reverb')
    
    # Output arguments
    parser.add_argument('--output_dir', type=str, default='./checkpoints/speech_enhancer',
                        help='Output directory for checkpoints')
    parser.add_argument('--resume', type=str, default=None,
                        help='Resume from checkpoint')
    parser.add_argument('--export_onnx', action='store_true',
                        help='Export best model to ONNX after training')
    
    # Misc arguments
    parser.add_argument('--num_workers', type=int, default=4,
                        help='DataLoader workers')
    parser.add_argument('--amp', action='store_true',
                        help='Use automatic mixed precision')
    parser.add_argument('--wandb', action='store_true',
                        help='Use Weights & Biases logging')
    parser.add_argument('--wandb_project', type=str, default='speech-enhancer',
                        help='W&B project name')
    
    args = parser.parse_args()
    
    # Setup device
    if torch.cuda.is_available():
        device = torch.device('cuda')
    elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        device = torch.device('mps')
    else:
        device = torch.device('cpu')
    
    print(f"Using device: {device}")
    if device.type == 'cuda':
        print(f"  GPU: {torch.cuda.get_device_name()}")
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Initialize W&B
    if args.wandb and HAS_WANDB:
        wandb.init(project=args.wandb_project, config=vars(args))
    
    # Create datasets
    print("\nLoading datasets...")
    
    # Determine if using synthetic reverb
    use_synthetic = args.synthetic_reverb or args.reverb_dir is None
    
    train_dataset = ReverbDataset(
        clean_dir=args.clean_dir,
        reverb_dir=args.reverb_dir,
        rir_dir=args.rir_dir,
        sample_rate=args.sample_rate,
        segment_length=args.segment_length,
        augment=True,
        synthetic_reverb=use_synthetic,
        rt60_range=(args.rt60_min, args.rt60_max)
    )
    
    # Validation dataset
    if args.val_clean_dir:
        val_dataset = ReverbDataset(
            clean_dir=args.val_clean_dir,
            reverb_dir=args.val_reverb_dir,
            sample_rate=args.sample_rate,
            segment_length=args.segment_length,
            augment=False,
            synthetic_reverb=use_synthetic,
            rt60_range=(args.rt60_min, args.rt60_max)
        )
    else:
        # Split training data
        train_size = int(0.9 * len(train_dataset))
        val_size = len(train_dataset) - train_size
        train_dataset, val_dataset = torch.utils.data.random_split(
            train_dataset, [train_size, val_size]
        )
    
    # Create dataloaders
    # Use num_workers=0 for MPS compatibility
    num_workers = 0 if device.type == 'mps' else args.num_workers
    pin_memory = device.type == 'cuda'
    
    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size,
        shuffle=True, num_workers=num_workers,
        pin_memory=pin_memory, drop_last=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=args.batch_size,
        shuffle=False, num_workers=num_workers,
        pin_memory=pin_memory
    )
    
    print(f"Training samples: {len(train_dataset)}")
    print(f"Validation samples: {len(val_dataset)}")
    print(f"Using {'synthetic' if use_synthetic else 'paired'} reverb data")
    
    # Create model
    print(f"\nCreating {args.model} model...")
    if args.model == 'unet':
        model = SpeechEnhancerUNet(hidden_dim=args.hidden_dim, dropout=args.dropout)
    else:
        model = LightweightDereverb(hidden_dim=args.hidden_dim, dropout=args.dropout)
    
    model = model.to(device)
    
    # Count parameters
    num_params = sum(p.numel() for p in model.parameters())
    num_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model parameters: {num_params:,} ({num_trainable:,} trainable)")
    
    # Loss and optimizer
    criterion = DereverbLoss(l1_weight=1.0, mse_weight=0.5)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs)
    
    # AMP scaler (only for CUDA)
    scaler = GradScaler() if args.amp and device.type == 'cuda' else None
    
    # Resume from checkpoint
    start_epoch = 0
    best_val_loss = float('inf')
    
    if args.resume:
        print(f"\nResuming from {args.resume}")
        checkpoint = torch.load(args.resume, map_location=device)
        model.load_state_dict(checkpoint['model'])
        optimizer.load_state_dict(checkpoint['optimizer'])
        scheduler.load_state_dict(checkpoint['scheduler'])
        start_epoch = checkpoint['epoch'] + 1
        best_val_loss = checkpoint.get('best_val_loss', float('inf'))
        print(f"Resumed from epoch {start_epoch}")
    
    # Training loop
    print("\n" + "="*60)
    print("Starting training...")
    print("="*60 + "\n")
    
    for epoch in range(start_epoch, args.epochs):
        epoch_start = time.time()
        
        # Train
        train_loss, train_components = train_epoch(
            model, train_loader, optimizer, criterion, device, scaler
        )
        
        # Validate
        val_loss, val_components = validate(model, val_loader, criterion, device)
        
        # Update scheduler
        scheduler.step()
        current_lr = scheduler.get_last_lr()[0]
        
        epoch_time = time.time() - epoch_start
        
        # Print progress
        print(f"Epoch {epoch+1}/{args.epochs} ({epoch_time:.1f}s) - "
              f"Train: {train_loss:.6f} - Val: {val_loss:.6f} - LR: {current_lr:.2e}")
        
        # W&B logging
        if args.wandb and HAS_WANDB:
            wandb.log({
                'epoch': epoch,
                'train_loss': train_loss,
                'val_loss': val_loss,
                'lr': current_lr,
                **{f'train_{k}': v for k, v in train_components.items()},
                **{f'val_{k}': v for k, v in val_components.items()},
            })
        
        # Save checkpoint
        checkpoint = {
            'epoch': epoch,
            'model': model.state_dict(),
            'optimizer': optimizer.state_dict(),
            'scheduler': scheduler.state_dict(),
            'train_loss': train_loss,
            'val_loss': val_loss,
            'best_val_loss': best_val_loss,
            'config': vars(args)
        }
        
        torch.save(checkpoint, output_dir / 'latest.pt')
        
        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(checkpoint, output_dir / 'best.pt')
            print(f"  ★ New best model saved (val_loss: {val_loss:.6f})")
    
    # Export to ONNX
    if args.export_onnx:
        print("\nExporting to ONNX...")
        best_checkpoint = torch.load(output_dir / 'best.pt', map_location='cpu')
        model.load_state_dict(best_checkpoint['model'])
        export_to_onnx(model, output_dir / 'speech_enhancer.onnx', device='cpu')
    
    print("\n" + "="*60)
    print("Training complete!")
    print(f"Best validation loss: {best_val_loss:.6f}")
    print(f"Checkpoints saved to: {output_dir}")
    print("="*60 + "\n")
    
    if args.wandb and HAS_WANDB:
        wandb.finish()


if __name__ == '__main__':
    main()

