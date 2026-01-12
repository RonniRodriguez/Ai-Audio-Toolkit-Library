#!/usr/bin/env python3
"""
Music Separator Model Training Script

Trains a simplified Demucs-style model for music source separation.
Separates mixed music into stems: vocals, drums, bass, other.

Model Architecture:
- Encoder: 4-layer Conv1D with strided downsampling
- Bottleneck: Bidirectional LSTM
- Decoder: 4-layer ConvTranspose1D
- Mask-based separation in time domain

Datasets:
- MUSDB18 (primary - 150 full songs with stems)
- MUSDB18-HQ (high quality version)
- MedleyDB (additional training data)

Usage:
    python separator_train.py \
        --data_dir ./data/musdb18 \
        --epochs 100

Note: Full Demucs training requires significant GPU memory (16GB+)
This is a simplified version suitable for smaller GPUs.
"""

import argparse
import os
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import torchaudio
import numpy as np
from tqdm import tqdm

# Stem names
STEMS = ['vocals', 'drums', 'bass', 'other']


# ==============================================================================
# Model Architecture
# ==============================================================================

class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size=8, stride=4):
        super().__init__()
        self.conv = nn.Conv1d(in_ch, out_ch, kernel_size, stride, padding=kernel_size//2)
        self.norm = nn.GroupNorm(1, out_ch)
        self.act = nn.GELU()
    
    def forward(self, x):
        return self.act(self.norm(self.conv(x)))


class DeconvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size=8, stride=4):
        super().__init__()
        self.deconv = nn.ConvTranspose1d(in_ch, out_ch, kernel_size, stride, 
                                          padding=kernel_size//2, output_padding=stride//2)
        self.norm = nn.GroupNorm(1, out_ch)
        self.act = nn.GELU()
    
    def forward(self, x):
        return self.act(self.norm(self.deconv(x)))


class SimplifiedDemucs(nn.Module):
    """Simplified Demucs for music source separation"""
    
    def __init__(self, sources=4, audio_channels=2, channels=64, depth=4):
        super().__init__()
        self.sources = sources
        self.audio_channels = audio_channels
        self.depth = depth
        
        # Encoder
        self.encoder = nn.ModuleList()
        in_ch = audio_channels
        for i in range(depth):
            out_ch = channels * (2 ** i)
            self.encoder.append(ConvBlock(in_ch, out_ch))
            in_ch = out_ch
        
        # Bottleneck LSTM
        self.lstm = nn.LSTM(in_ch, in_ch // 2, num_layers=2, 
                           bidirectional=True, batch_first=True)
        
        # Decoder (with skip connections)
        self.decoder = nn.ModuleList()
        for i in range(depth - 1, -1, -1):
            in_ch_dec = channels * (2 ** i) * 2 if i < depth - 1 else channels * (2 ** i)
            out_ch = channels * (2 ** max(0, i - 1)) if i > 0 else audio_channels * sources
            self.decoder.append(DeconvBlock(in_ch_dec, out_ch))
        
        # Final output
        self.output = nn.Conv1d(audio_channels * sources, audio_channels * sources, 1)
    
    def forward(self, x):
        # x: (batch, channels, samples)
        batch, channels, length = x.shape
        
        # Encoder with skip connections
        skips = []
        for enc in self.encoder:
            x = enc(x)
            skips.append(x)
        
        # LSTM bottleneck
        x = x.permute(0, 2, 1)  # (B, T, C)
        x, _ = self.lstm(x)
        x = x.permute(0, 2, 1)  # (B, C, T)
        
        # Decoder with skip connections
        for i, dec in enumerate(self.decoder):
            if i > 0:
                skip = skips[-(i+1)]
                # Match dimensions
                if x.size(2) != skip.size(2):
                    x = F.interpolate(x, size=skip.size(2), mode='linear', align_corners=False)
                x = torch.cat([x, skip], dim=1)
            x = dec(x)
        
        # Match original length
        if x.size(2) != length:
            x = F.interpolate(x, size=length, mode='linear', align_corners=False)
        
        x = self.output(x)
        
        # Reshape to (batch, sources, channels, samples)
        x = x.view(batch, self.sources, self.audio_channels, length)
        
        return x


class LightweightSeparator(nn.Module):
    """Very lightweight separator for real-time use"""
    
    def __init__(self, sources=4, channels=32):
        super().__init__()
        self.sources = sources
        
        self.encoder = nn.Sequential(
            nn.Conv1d(2, channels, 7, padding=3),
            nn.ReLU(),
            nn.Conv1d(channels, channels * 2, 7, 2, 3),
            nn.ReLU(),
            nn.Conv1d(channels * 2, channels * 4, 7, 2, 3),
            nn.ReLU(),
        )
        
        self.middle = nn.GRU(channels * 4, channels * 2, num_layers=2, 
                            bidirectional=True, batch_first=True)
        
        self.decoder = nn.Sequential(
            nn.ConvTranspose1d(channels * 4, channels * 2, 8, 2, 3),
            nn.ReLU(),
            nn.ConvTranspose1d(channels * 2, channels, 8, 2, 3),
            nn.ReLU(),
            nn.Conv1d(channels, 2 * sources, 7, padding=3)
        )
    
    def forward(self, x):
        batch, channels, length = x.shape
        
        enc = self.encoder(x)
        
        mid = enc.permute(0, 2, 1)
        mid, _ = self.middle(mid)
        mid = mid.permute(0, 2, 1)
        
        dec = self.decoder(mid)
        
        if dec.size(2) != length:
            dec = F.interpolate(dec, size=length, mode='linear', align_corners=False)
        
        return dec.view(batch, self.sources, 2, length)


# ==============================================================================
# Dataset
# ==============================================================================

class MUSDB18Dataset(Dataset):
    """Dataset for MUSDB18 music separation"""
    
    def __init__(self, root_dir, split='train', sample_rate=44100, 
                 segment_length=5.0, stems=STEMS):
        self.root_dir = Path(root_dir)
        self.split = split
        self.sample_rate = sample_rate
        self.segment_samples = int(segment_length * sample_rate)
        self.stems = stems
        
        # Find all tracks
        split_dir = self.root_dir / split
        self.tracks = sorted([d for d in split_dir.iterdir() if d.is_dir()])
        
        print(f"Found {len(self.tracks)} tracks in {split} split")
    
    def __len__(self):
        return len(self.tracks)
    
    def __getitem__(self, idx):
        track_dir = self.tracks[idx]
        
        # Load mixture
        mixture_path = track_dir / "mixture.wav"
        mixture, sr = torchaudio.load(mixture_path)
        
        if sr != self.sample_rate:
            mixture = torchaudio.functional.resample(mixture, sr, self.sample_rate)
        
        # Load stems
        stems = []
        for stem_name in self.stems:
            stem_path = track_dir / f"{stem_name}.wav"
            if stem_path.exists():
                stem, _ = torchaudio.load(stem_path)
                if sr != self.sample_rate:
                    stem = torchaudio.functional.resample(stem, sr, self.sample_rate)
            else:
                # Create silent stem if missing
                stem = torch.zeros_like(mixture)
            stems.append(stem)
        
        stems = torch.stack(stems, dim=0)  # (4, 2, samples)
        
        # Random segment
        if mixture.size(1) > self.segment_samples:
            start = np.random.randint(0, mixture.size(1) - self.segment_samples)
            mixture = mixture[:, start:start + self.segment_samples]
            stems = stems[:, :, start:start + self.segment_samples]
        elif mixture.size(1) < self.segment_samples:
            pad = self.segment_samples - mixture.size(1)
            mixture = F.pad(mixture, (0, pad))
            stems = F.pad(stems, (0, pad))
        
        # Normalize
        ref = mixture.abs().max()
        if ref > 0:
            mixture = mixture / ref
            stems = stems / ref
        
        return mixture, stems


# ==============================================================================
# Losses
# ==============================================================================

class MultiResolutionSTFTLoss(nn.Module):
    """Multi-resolution STFT loss for audio quality"""
    
    def __init__(self, fft_sizes=[512, 1024, 2048], hop_sizes=[50, 120, 240]):
        super().__init__()
        self.fft_sizes = fft_sizes
        self.hop_sizes = hop_sizes
    
    def forward(self, pred, target):
        loss = 0
        
        for fft_size, hop_size in zip(self.fft_sizes, self.hop_sizes):
            # Compute STFT
            pred_stft = torch.stft(pred.reshape(-1, pred.size(-1)), 
                                   n_fft=fft_size, hop_length=hop_size,
                                   return_complex=True)
            target_stft = torch.stft(target.reshape(-1, target.size(-1)), 
                                     n_fft=fft_size, hop_length=hop_size,
                                     return_complex=True)
            
            # Magnitude loss
            pred_mag = pred_stft.abs()
            target_mag = target_stft.abs()
            
            loss += F.l1_loss(pred_mag, target_mag)
            loss += F.mse_loss(torch.log(pred_mag + 1e-8), torch.log(target_mag + 1e-8))
        
        return loss / len(self.fft_sizes)


def separation_loss(pred_stems, target_stems):
    """Combined loss for separation"""
    # L1 loss
    l1 = F.l1_loss(pred_stems, target_stems)
    
    # MSE loss
    mse = F.mse_loss(pred_stems, target_stems)
    
    return l1 + 0.5 * mse


# ==============================================================================
# Training
# ==============================================================================

def train_epoch(model, dataloader, optimizer, device, use_amp=False):
    model.train()
    total_loss = 0
    scaler = torch.cuda.amp.GradScaler() if use_amp else None
    
    for mixture, stems in tqdm(dataloader, desc="Training", leave=False):
        mixture = mixture.to(device)
        stems = stems.to(device)
        
        optimizer.zero_grad()
        
        if use_amp:
            with torch.cuda.amp.autocast():
                pred_stems = model(mixture)
                loss = separation_loss(pred_stems, stems)
            
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            pred_stems = model(mixture)
            loss = separation_loss(pred_stems, stems)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        
        total_loss += loss.item()
    
    return total_loss / len(dataloader)


def validate(model, dataloader, device):
    model.eval()
    total_sdr = {stem: 0 for stem in STEMS}
    count = 0
    
    with torch.no_grad():
        for mixture, stems in tqdm(dataloader, desc="Validating", leave=False):
            mixture = mixture.to(device)
            stems = stems.to(device)
            
            pred_stems = model(mixture)
            
            # Calculate SDR for each stem
            for i, stem_name in enumerate(STEMS):
                sdr = compute_sdr(pred_stems[:, i], stems[:, i])
                total_sdr[stem_name] += sdr
            
            count += 1
    
    return {k: v / count for k, v in total_sdr.items()}


def compute_sdr(pred, target, eps=1e-8):
    """Compute Signal-to-Distortion Ratio"""
    # pred, target: (batch, channels, samples)
    
    # Flatten
    pred = pred.reshape(pred.size(0), -1)
    target = target.reshape(target.size(0), -1)
    
    # SDR
    noise = pred - target
    s_target = (target ** 2).sum(dim=1)
    s_noise = (noise ** 2).sum(dim=1)
    
    sdr = 10 * torch.log10(s_target / (s_noise + eps) + eps)
    
    return sdr.mean().item()


def export_to_onnx(model, output_path, sample_rate=44100, device='cpu'):
    model.eval()
    model = model.to(device)
    
    # 5 second input
    dummy_input = torch.randn(1, 2, sample_rate * 5).to(device)
    
    torch.onnx.export(
        model, dummy_input, output_path,
        input_names=['mixture'],
        output_names=['stems'],
        dynamic_axes={
            'mixture': {0: 'batch', 2: 'samples'},
            'stems': {0: 'batch', 3: 'samples'}
        },
        opset_version=14
    )
    print(f"Exported to {output_path}")


def main():
    parser = argparse.ArgumentParser(description='Train music separator')
    parser.add_argument('--data_dir', type=str, required=True,
                        help='Path to MUSDB18 dataset')
    parser.add_argument('--output_dir', type=str, default='./checkpoints')
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--batch_size', type=int, default=4)
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--model', type=str, default='simplified',
                        choices=['simplified', 'lightweight'])
    parser.add_argument('--amp', action='store_true', help='Use mixed precision')
    args = parser.parse_args()
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Create datasets
    train_dataset = MUSDB18Dataset(args.data_dir, split='train')
    val_dataset = MUSDB18Dataset(args.data_dir, split='test')
    
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, 
                              shuffle=True, num_workers=4)
    val_loader = DataLoader(val_dataset, batch_size=1)
    
    # Create model
    if args.model == 'simplified':
        model = SimplifiedDemucs().to(device)
    else:
        model = LightweightSeparator().to(device)
    
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs)
    
    best_sdr = -float('inf')
    
    for epoch in range(args.epochs):
        train_loss = train_epoch(model, train_loader, optimizer, device, args.amp)
        val_sdr = validate(model, val_loader, device)
        scheduler.step()
        
        avg_sdr = sum(val_sdr.values()) / len(val_sdr)
        
        print(f"Epoch {epoch+1}/{args.epochs} - Loss: {train_loss:.4f} - "
              f"SDR: {avg_sdr:.2f}dB (V:{val_sdr['vocals']:.2f}, D:{val_sdr['drums']:.2f}, "
              f"B:{val_sdr['bass']:.2f}, O:{val_sdr['other']:.2f})")
        
        if avg_sdr > best_sdr:
            best_sdr = avg_sdr
            torch.save(model.state_dict(), f"{args.output_dir}/separator_best.pt")
    
    # Export
    model.load_state_dict(torch.load(f"{args.output_dir}/separator_best.pt"))
    export_to_onnx(model, f"{args.output_dir}/separator.onnx")
    print(f"\nBest average SDR: {best_sdr:.2f}dB")


if __name__ == '__main__':
    main()



