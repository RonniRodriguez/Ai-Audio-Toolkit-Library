#!/usr/bin/env python3
"""
Noise Suppressor Model Training Script

Trains a UNet-based neural network for spectral mask prediction
used in real-time noise suppression. Optimized for VoiceBank-DEMAND dataset.

Model Architecture:
- Input: Log-mel spectrogram (80 bins)
- Encoder: 4 Conv1D layers with downsampling
- Bottleneck: Bidirectional GRU (RNNoise-style) or LSTM
- Decoder: 4 ConvTranspose1D layers with skip connections
- Output: Spectral mask (same size as input spectrum)

Usage:
    # Train with VoiceBank-DEMAND
    python noise_suppressor_train.py \
        --noisy_dir ./data/voicebank-demand/train/noisy \
        --clean_dir ./data/voicebank-demand/train/clean \
        --epochs 100

    # Resume training
    python noise_suppressor_train.py --resume checkpoints/latest.pt

Requirements:
    pip install -r requirements.txt
"""

import argparse
import os
import sys
import time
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


class NoiseSuppressorUNet(nn.Module):
    """UNet-style architecture for spectral mask prediction"""
    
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
        
        # Decoder with skip connections
        self.dec4 = DeconvBlock(hidden_dim * 8, hidden_dim * 4, dropout=dropout)
        self.dec3 = DeconvBlock(hidden_dim * 8, hidden_dim * 2, dropout=dropout)  # + skip from enc3
        self.dec2 = DeconvBlock(hidden_dim * 4, hidden_dim, dropout=dropout)       # + skip from enc2
        self.dec1 = DeconvBlock(hidden_dim * 2, hidden_dim, dropout=dropout)       # + skip from enc1
        
        # Output layer - predicts mask
        self.output = nn.Sequential(
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
            nn.LeakyReLU(0.2),
            nn.Conv1d(hidden_dim, input_dim, kernel_size=1),
            nn.Sigmoid()  # Mask values between 0 and 1
        )
        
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
        # x: (batch, channels/mels, time)
        
        # Encoder
        e1 = self.enc1(x)      # (B, H, T)
        e2 = self.enc2(e1)     # (B, 2H, T/2)
        e3 = self.enc3(e2)     # (B, 4H, T/4)
        e4 = self.enc4(e3)     # (B, 8H, T/8)
        
        # Bottleneck
        b = e4.permute(0, 2, 1)  # (B, T/8, 8H)
        b, _ = self.gru(b)       # (B, T/8, 8H) - bidirectional output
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
        
        # Output mask
        mask = self.output(d1)
        
        return mask
    
    def _match_size(self, x, target):
        """Match temporal dimension of x to target"""
        if x.size(2) != target.size(2):
            x = F.interpolate(x, size=target.size(2), mode='linear', align_corners=False)
        return x


class RNNoiseStyle(nn.Module):
    """RNNoise-style lightweight architecture (faster, for real-time)"""
    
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
        x = x.permute(0, 2, 1)
        
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x, _ = self.gru1(x)
        x, _ = self.gru2(x)
        x = F.relu(self.fc2(x))
        x = self.dropout(x)
        x = torch.sigmoid(self.fc3(x))
        
        return x.permute(0, 2, 1)  # Back to (batch, mels, time)


# ==============================================================================
# Dataset
# ==============================================================================

class VoiceBankDemandDataset(Dataset):
    """Dataset for VoiceBank-DEMAND noisy/clean audio pairs"""
    
    def __init__(self, noisy_dir, clean_dir, sample_rate=16000, 
                 segment_length=2.0, n_mels=80, n_fft=512, hop_length=160,
                 augment=True):
        self.noisy_dir = Path(noisy_dir)
        self.clean_dir = Path(clean_dir)
        self.sample_rate = sample_rate
        self.segment_samples = int(segment_length * sample_rate)
        self.n_mels = n_mels
        self.augment = augment
        
        # Get list of files
        self.files = sorted([f.stem for f in self.noisy_dir.glob("*.wav")])
        
        # Filter to only include files that exist in both directories
        self.files = [f for f in self.files if (self.clean_dir / f"{f}.wav").exists()]
        
        print(f"Found {len(self.files)} matched pairs in {noisy_dir}")
        
        # Mel spectrogram transform
        self.mel_transform = torchaudio.transforms.MelSpectrogram(
            sample_rate=sample_rate,
            n_fft=n_fft,
            hop_length=hop_length,
            n_mels=n_mels,
            f_min=20,
            f_max=sample_rate // 2
        )
        
        # Resampler (VoiceBank-DEMAND is 48kHz, we use 16kHz)
        self.resampler = None
    
    def __len__(self):
        return len(self.files)
    
    def __getitem__(self, idx):
        filename = self.files[idx]
        
        # Load audio
        noisy_path = self.noisy_dir / f"{filename}.wav"
        clean_path = self.clean_dir / f"{filename}.wav"
        
        noisy, sr = torchaudio.load(noisy_path)
        clean, _ = torchaudio.load(clean_path)
        
        # Resample if needed
        if sr != self.sample_rate:
            if self.resampler is None or self.resampler.orig_freq != sr:
                self.resampler = torchaudio.transforms.Resample(sr, self.sample_rate)
            noisy = self.resampler(noisy)
            clean = self.resampler(clean)
        
        # Convert to mono
        if noisy.size(0) > 1:
            noisy = noisy.mean(dim=0, keepdim=True)
            clean = clean.mean(dim=0, keepdim=True)
        
        # Random segment extraction
        if noisy.size(1) > self.segment_samples:
            start = np.random.randint(0, noisy.size(1) - self.segment_samples)
            noisy = noisy[:, start:start + self.segment_samples]
            clean = clean[:, start:start + self.segment_samples]
        elif noisy.size(1) < self.segment_samples:
            # Pad if too short
            pad = self.segment_samples - noisy.size(1)
            noisy = F.pad(noisy, (0, pad))
            clean = F.pad(clean, (0, pad))
        
        # Data augmentation
        if self.augment:
            # Random gain
            gain = 10 ** (np.random.uniform(-6, 6) / 20)
            noisy = noisy * gain
            clean = clean * gain
            
            # Clip to prevent overflow
            noisy = torch.clamp(noisy, -1, 1)
            clean = torch.clamp(clean, -1, 1)
        
        # Compute mel spectrograms
        noisy_mel = self.mel_transform(noisy)
        clean_mel = self.mel_transform(clean)
        
        # Log scale with floor
        noisy_mel = torch.log(noisy_mel + 1e-8)
        clean_mel = torch.log(clean_mel + 1e-8)
        
        # Compute ideal ratio mask (IRM)
        # IRM = |S|^2 / (|S|^2 + |N|^2) where S=clean, N=noise
        clean_power = torch.exp(clean_mel * 2)
        noisy_power = torch.exp(noisy_mel * 2)
        noise_power = torch.clamp(noisy_power - clean_power, min=1e-8)
        
        irm = clean_power / (clean_power + noise_power + 1e-8)
        irm = torch.clamp(irm, 0, 1)
        
        return noisy_mel.squeeze(0), irm.squeeze(0), clean_mel.squeeze(0)


# ==============================================================================
# Loss Functions
# ==============================================================================

class CombinedLoss(nn.Module):
    """Combined loss for mask estimation"""
    
    def __init__(self, mse_weight=1.0, l1_weight=0.0):
        super().__init__()
        self.mse_weight = mse_weight
        self.l1_weight = l1_weight
    
    def forward(self, pred_mask, target_mask, noisy_mel=None, clean_mel=None):
        # Mask MSE loss
        mse_loss = F.mse_loss(pred_mask, target_mask)
        
        # Mask L1 loss
        l1_loss = F.l1_loss(pred_mask, target_mask)
        
        # Optional: spectral loss (apply mask and compare to clean)
        spec_loss = 0.0
        if noisy_mel is not None and clean_mel is not None:
            enhanced_mel = noisy_mel * pred_mask
            spec_loss = F.mse_loss(enhanced_mel, clean_mel * target_mask)
        
        total_loss = (self.mse_weight * mse_loss + 
                      self.l1_weight * l1_loss + 
                      0.1 * spec_loss)
        
        return total_loss, {
            'mse': mse_loss.item(),
            'l1': l1_loss.item(),
            'spec': spec_loss if isinstance(spec_loss, float) else spec_loss.item()
        }


# ==============================================================================
# Training Loop
# ==============================================================================

def train_epoch(model, dataloader, optimizer, criterion, device, scaler=None):
    model.train()
    total_loss = 0
    loss_components = {'mse': 0, 'l1': 0, 'spec': 0}
    
    pbar = tqdm(dataloader, desc="Training", leave=False)
    for batch_idx, (noisy, mask, clean) in enumerate(pbar):
        noisy = noisy.to(device)
        mask = mask.to(device)
        clean = clean.to(device)
        
        optimizer.zero_grad()
        
        # Mixed precision training
        if scaler is not None:
            with autocast():
                pred_mask = model(noisy)
                loss, components = criterion(pred_mask, mask, noisy, clean)
            
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            pred_mask = model(noisy)
            loss, components = criterion(pred_mask, mask, noisy, clean)
            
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
    loss_components = {'mse': 0, 'l1': 0, 'spec': 0}
    
    with torch.no_grad():
        for noisy, mask, clean in tqdm(dataloader, desc="Validating", leave=False):
            noisy = noisy.to(device)
            mask = mask.to(device)
            clean = clean.to(device)
            
            pred_mask = model(noisy)
            loss, components = criterion(pred_mask, mask, noisy, clean)
            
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
        output_names=['mask'],
        dynamic_axes={
            'input': {0: 'batch', 2: 'time'},
            'mask': {0: 'batch', 2: 'time'}
        },
        opset_version=14,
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
        description='Train noise suppressor model on VoiceBank-DEMAND',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    # Data arguments
    parser.add_argument('--noisy_dir', type=str, required=True,
                        help='Directory containing noisy audio files')
    parser.add_argument('--clean_dir', type=str, required=True,
                        help='Directory containing clean audio files')
    parser.add_argument('--val_noisy_dir', type=str, default=None,
                        help='Validation noisy directory (optional)')
    parser.add_argument('--val_clean_dir', type=str, default=None,
                        help='Validation clean directory (optional)')
    
    # Model arguments
    parser.add_argument('--model', type=str, default='unet',
                        choices=['unet', 'rnnoise'],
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
    
    # Output arguments
    parser.add_argument('--output_dir', type=str, default='./checkpoints',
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
    parser.add_argument('--wandb_project', type=str, default='noise-suppressor',
                        help='W&B project name')
    
    args = parser.parse_args()
    
    # Setup device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    if device.type == 'cuda':
        print(f"  GPU: {torch.cuda.get_device_name()}")
        print(f"  Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Initialize W&B
    if args.wandb and HAS_WANDB:
        wandb.init(project=args.wandb_project, config=vars(args))
    
    # Create datasets
    print("\nLoading datasets...")
    train_dataset = VoiceBankDemandDataset(
        args.noisy_dir, args.clean_dir,
        sample_rate=args.sample_rate,
        segment_length=args.segment_length,
        augment=True
    )
    
    # Validation dataset
    if args.val_noisy_dir and args.val_clean_dir:
        val_dataset = VoiceBankDemandDataset(
            args.val_noisy_dir, args.val_clean_dir,
            sample_rate=args.sample_rate,
            segment_length=args.segment_length,
            augment=False
        )
    else:
        # Split training data
        train_size = int(0.9 * len(train_dataset))
        val_size = len(train_dataset) - train_size
        train_dataset, val_dataset = torch.utils.data.random_split(
            train_dataset, [train_size, val_size]
        )
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size,
        shuffle=True, num_workers=args.num_workers,
        pin_memory=True, drop_last=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=args.batch_size,
        shuffle=False, num_workers=args.num_workers,
        pin_memory=True
    )
    
    print(f"Training samples: {len(train_dataset)}")
    print(f"Validation samples: {len(val_dataset)}")
    
    # Create model
    print(f"\nCreating {args.model} model...")
    if args.model == 'unet':
        model = NoiseSuppressorUNet(hidden_dim=args.hidden_dim, dropout=args.dropout)
    else:
        model = RNNoiseStyle(hidden_dim=args.hidden_dim, dropout=args.dropout)
    
    model = model.to(device)
    
    # Count parameters
    num_params = sum(p.numel() for p in model.parameters())
    num_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model parameters: {num_params:,} ({num_trainable:,} trainable)")
    
    # Loss and optimizer
    criterion = CombinedLoss(mse_weight=1.0, l1_weight=0.1)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs)
    
    # AMP scaler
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
        export_to_onnx(model, output_dir / 'noise_suppressor.onnx', device='cpu')
    
    print("\n" + "="*60)
    print("Training complete!")
    print(f"Best validation loss: {best_val_loss:.6f}")
    print(f"Checkpoints saved to: {output_dir}")
    print("="*60 + "\n")
    
    if args.wandb and HAS_WANDB:
        wandb.finish()


if __name__ == '__main__':
    main()
