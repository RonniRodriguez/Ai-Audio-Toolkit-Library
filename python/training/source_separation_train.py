#!/usr/bin/env python3
"""
Source Separation Model Training Script

Trains a neural network to separate audio into stems:
- vocals, drums, bass, other

Model Architecture:
- U-Net style encoder-decoder with skip connections
- Operates on complex spectrogram (magnitude + phase)
- Multi-head output for each stem

Training:
- Input: Mixed audio spectrogram
- Target: Individual stem spectrograms
- Loss: L1 + Multi-resolution STFT loss

Usage:
    python source_separation_train.py \
        --data_dir ./datasets/musdb18 \
        --epochs 100

Requirements:
    pip install -r requirements.txt musdb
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
import numpy as np
from tqdm import tqdm

# Optional: musdb for loading MUSDB18
try:
    import musdb
    HAS_MUSDB = True
except ImportError:
    HAS_MUSDB = False


# ==============================================================================
# Model Architecture - Simplified U-Net for Source Separation
# ==============================================================================

class ConvBlock(nn.Module):
    """Encoder conv block"""
    def __init__(self, in_ch, out_ch, kernel_size=5, stride=2):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size, stride=stride, 
                              padding=kernel_size//2)
        self.bn = nn.BatchNorm2d(out_ch)
        self.act = nn.LeakyReLU(0.2)
    
    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class DeconvBlock(nn.Module):
    """Decoder deconv block with skip connection"""
    def __init__(self, in_ch, out_ch, kernel_size=5, stride=2, dropout=0.0):
        super().__init__()
        self.deconv = nn.ConvTranspose2d(in_ch, out_ch, kernel_size, stride=stride,
                                          padding=kernel_size//2, output_padding=stride-1)
        self.bn = nn.BatchNorm2d(out_ch)
        self.act = nn.ReLU()
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
    
    def forward(self, x, skip=None):
        x = self.act(self.bn(self.deconv(x)))
        x = self.dropout(x)
        if skip is not None:
            # Handle size mismatch
            if x.shape != skip.shape:
                x = F.interpolate(x, size=skip.shape[2:], mode='bilinear', align_corners=False)
            x = torch.cat([x, skip], dim=1)
        return x


class SourceSeparationUNet(nn.Module):
    """
    U-Net for source separation.
    
    Separates mixed audio into 4 stems: vocals, drums, bass, other
    """
    def __init__(self, n_fft=2048, n_stems=4, hidden_channels=32):
        super().__init__()
        
        self.n_fft = n_fft
        self.n_stems = n_stems
        self.n_bins = n_fft // 2 + 1
        
        # Input: 2 channels (real + imag) or 1 channel (magnitude)
        in_ch = 2  # Complex spectrogram
        
        # Encoder
        self.enc1 = ConvBlock(in_ch, hidden_channels, stride=2)
        self.enc2 = ConvBlock(hidden_channels, hidden_channels * 2, stride=2)
        self.enc3 = ConvBlock(hidden_channels * 2, hidden_channels * 4, stride=2)
        self.enc4 = ConvBlock(hidden_channels * 4, hidden_channels * 8, stride=2)
        self.enc5 = ConvBlock(hidden_channels * 8, hidden_channels * 16, stride=2)
        
        # Bottleneck
        self.bottleneck = nn.Sequential(
            nn.Conv2d(hidden_channels * 16, hidden_channels * 16, 3, padding=1),
            nn.BatchNorm2d(hidden_channels * 16),
            nn.ReLU()
        )
        
        # Decoder (with skip connections, so input channels double)
        self.dec5 = DeconvBlock(hidden_channels * 16, hidden_channels * 8, dropout=0.5)
        self.dec4 = DeconvBlock(hidden_channels * 16, hidden_channels * 4, dropout=0.5)
        self.dec3 = DeconvBlock(hidden_channels * 8, hidden_channels * 2, dropout=0.5)
        self.dec2 = DeconvBlock(hidden_channels * 4, hidden_channels)
        self.dec1 = DeconvBlock(hidden_channels * 2, hidden_channels)
        
        # Output heads - one mask per stem
        # Each mask is applied to input to get that stem
        self.stem_heads = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(hidden_channels, hidden_channels, 3, padding=1),
                nn.ReLU(),
                nn.Conv2d(hidden_channels, in_ch, 1),
                nn.Sigmoid()  # Mask between 0-1
            ) for _ in range(n_stems)
        ])
        
    def forward(self, x):
        """
        Args:
            x: Complex spectrogram [B, 2, F, T] (real, imag stacked)
        
        Returns:
            masks: List of n_stems masks [B, 2, F, T] each
        """
        # Encoder
        e1 = self.enc1(x)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        e4 = self.enc4(e3)
        e5 = self.enc5(e4)
        
        # Bottleneck
        b = self.bottleneck(e5)
        
        # Decoder with skip connections
        d5 = self.dec5(b, e4)
        d4 = self.dec4(d5, e3)
        d3 = self.dec3(d4, e2)
        d2 = self.dec2(d3, e1)
        d1 = self.dec1(d2)
        
        # Resize to match input
        if d1.shape[2:] != x.shape[2:]:
            d1 = F.interpolate(d1, size=x.shape[2:], mode='bilinear', align_corners=False)
        
        # Generate masks for each stem
        masks = [head(d1) for head in self.stem_heads]
        
        return masks
    
    def separate(self, x):
        """
        Separate mixture into stems.
        
        Args:
            x: Complex spectrogram [B, 2, F, T]
        
        Returns:
            stems: List of separated spectrograms [B, 2, F, T] each
        """
        masks = self.forward(x)
        stems = [mask * x for mask in masks]
        return stems


class SimpleSeparator(nn.Module):
    """
    Simplified 2-stem separator (vocals vs instrumental).
    Lighter weight, easier to train.
    """
    def __init__(self, n_fft=2048, hidden_channels=32):
        super().__init__()
        
        self.n_fft = n_fft
        in_ch = 2  # Real + imag
        
        # Encoder
        self.encoder = nn.Sequential(
            ConvBlock(in_ch, hidden_channels, stride=2),
            ConvBlock(hidden_channels, hidden_channels * 2, stride=2),
            ConvBlock(hidden_channels * 2, hidden_channels * 4, stride=2),
            ConvBlock(hidden_channels * 4, hidden_channels * 8, stride=2),
        )
        
        # Decoder
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(hidden_channels * 8, hidden_channels * 4, 5, stride=2, padding=2, output_padding=1),
            nn.BatchNorm2d(hidden_channels * 4),
            nn.ReLU(),
            nn.ConvTranspose2d(hidden_channels * 4, hidden_channels * 2, 5, stride=2, padding=2, output_padding=1),
            nn.BatchNorm2d(hidden_channels * 2),
            nn.ReLU(),
            nn.ConvTranspose2d(hidden_channels * 2, hidden_channels, 5, stride=2, padding=2, output_padding=1),
            nn.BatchNorm2d(hidden_channels),
            nn.ReLU(),
            nn.ConvTranspose2d(hidden_channels, hidden_channels, 5, stride=2, padding=2, output_padding=1),
            nn.BatchNorm2d(hidden_channels),
            nn.ReLU(),
        )
        
        # Vocal mask head
        self.vocal_head = nn.Sequential(
            nn.Conv2d(hidden_channels, in_ch, 1),
            nn.Sigmoid()
        )
        
    def forward(self, x):
        """
        Args:
            x: Complex spectrogram [B, 2, F, T]
        
        Returns:
            vocal_mask: Mask for vocals [B, 2, F, T]
        """
        features = self.encoder(x)
        decoded = self.decoder(features)
        
        # Resize to match input
        if decoded.shape[2:] != x.shape[2:]:
            decoded = F.interpolate(decoded, size=x.shape[2:], mode='bilinear', align_corners=False)
        
        vocal_mask = self.vocal_head(decoded)
        return vocal_mask
    
    def separate(self, x):
        """
        Separate into vocals and instrumental.
        
        Returns:
            (vocals, instrumental): Both as complex spectrograms
        """
        vocal_mask = self.forward(x)
        vocals = vocal_mask * x
        instrumental = (1 - vocal_mask) * x
        return vocals, instrumental


# ==============================================================================
# Dataset
# ==============================================================================

class MUSDB18Dataset(Dataset):
    """Dataset for MUSDB18"""
    
    def __init__(self, root, subset='train', segment_length=3.0, sample_rate=44100,
                 n_fft=2048, hop_length=512, stems=['vocals', 'drums', 'bass', 'other']):
        """
        Args:
            root: Path to MUSDB18 directory
            subset: 'train' or 'test'
            segment_length: Length of audio segments in seconds
            sample_rate: Target sample rate
            n_fft: FFT size
            hop_length: Hop length for STFT
            stems: List of stems to load
        """
        self.root = Path(root)
        self.subset = subset
        self.segment_length = segment_length
        self.sample_rate = sample_rate
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.stems = stems
        self.segment_samples = int(segment_length * sample_rate)
        
        # Find tracks
        if HAS_MUSDB:
            self.db = musdb.DB(root=str(root), subsets=[subset], is_wav=self._is_wav())
            self.tracks = list(self.db)
        else:
            # Manual loading
            subset_dir = self.root / subset
            if not subset_dir.exists():
                # Try musdb18/train structure
                subset_dir = self.root / 'musdb18' / subset
            self.track_dirs = list(subset_dir.glob('*')) if subset_dir.exists() else []
            self.tracks = self.track_dirs
        
        print(f"Found {len(self.tracks)} tracks in {subset} set")
    
    def _is_wav(self):
        """Check if using HQ (WAV) version"""
        return (self.root / 'musdb18hq').exists()
    
    def __len__(self):
        # Multiple segments per track
        return len(self.tracks) * 10  # 10 random segments per track per epoch
    
    def __getitem__(self, idx):
        track_idx = idx % len(self.tracks)
        
        if HAS_MUSDB:
            track = self.tracks[track_idx]
            
            # Get audio
            mixture = torch.from_numpy(track.audio.T).float()  # [2, samples]
            
            # Get stems
            stem_audios = {}
            for stem in self.stems:
                stem_audio = getattr(track.targets, stem, None)
                if stem_audio is not None:
                    stem_audios[stem] = torch.from_numpy(stem_audio.audio.T).float()
        else:
            # Manual loading (for WAV files)
            track_dir = self.tracks[track_idx]
            
            # Load mixture
            mixture_path = track_dir / 'mixture.wav'
            if mixture_path.exists():
                mixture, sr = torchaudio.load(mixture_path)
                if sr != self.sample_rate:
                    mixture = torchaudio.functional.resample(mixture, sr, self.sample_rate)
            else:
                # Fallback: sum stems
                mixture = None
            
            # Load stems
            stem_audios = {}
            for stem in self.stems:
                stem_path = track_dir / f'{stem}.wav'
                if stem_path.exists():
                    audio, sr = torchaudio.load(stem_path)
                    if sr != self.sample_rate:
                        audio = torchaudio.functional.resample(audio, sr, self.sample_rate)
                    stem_audios[stem] = audio
                    
                    if mixture is None:
                        mixture = audio.clone()
                    elif mixture.shape == audio.shape:
                        pass  # mixture already loaded
            
            if mixture is None:
                # Create dummy if nothing loaded
                mixture = torch.zeros(2, self.segment_samples)
                for stem in self.stems:
                    stem_audios[stem] = torch.zeros(2, self.segment_samples)
        
        # Random segment
        if mixture.shape[-1] > self.segment_samples:
            start = random.randint(0, mixture.shape[-1] - self.segment_samples)
            mixture = mixture[..., start:start + self.segment_samples]
            for stem in stem_audios:
                stem_audios[stem] = stem_audios[stem][..., start:start + self.segment_samples]
        else:
            # Pad if too short
            pad = self.segment_samples - mixture.shape[-1]
            mixture = F.pad(mixture, (0, pad))
            for stem in stem_audios:
                stem_audios[stem] = F.pad(stem_audios[stem], (0, pad))
        
        # Convert to mono for simplicity (can change to stereo later)
        mixture = mixture.mean(dim=0, keepdim=True)  # [1, samples]
        for stem in stem_audios:
            stem_audios[stem] = stem_audios[stem].mean(dim=0, keepdim=True)
        
        # Compute STFT
        window = torch.hann_window(self.n_fft)
        
        mix_stft = torch.stft(mixture.squeeze(0), self.n_fft, self.hop_length, 
                              window=window, return_complex=True)
        mix_spec = torch.stack([mix_stft.real, mix_stft.imag], dim=0)  # [2, F, T]
        
        stem_specs = []
        for stem in self.stems:
            if stem in stem_audios:
                stem_stft = torch.stft(stem_audios[stem].squeeze(0), self.n_fft, 
                                       self.hop_length, window=window, return_complex=True)
                stem_spec = torch.stack([stem_stft.real, stem_stft.imag], dim=0)
                stem_specs.append(stem_spec)
            else:
                stem_specs.append(torch.zeros_like(mix_spec))
        
        return {
            'mixture': mix_spec,
            'stems': torch.stack(stem_specs, dim=0),  # [n_stems, 2, F, T]
        }


class SimpleVocalDataset(Dataset):
    """Simplified dataset for vocal/instrumental separation"""
    
    def __init__(self, root, subset='train', segment_length=3.0, sample_rate=44100,
                 n_fft=2048, hop_length=512):
        self.root = Path(root)
        self.subset = subset
        self.segment_length = segment_length
        self.sample_rate = sample_rate
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.segment_samples = int(segment_length * sample_rate)
        
        # Find tracks
        if HAS_MUSDB:
            self.db = musdb.DB(root=str(root), subsets=[subset])
            self.tracks = list(self.db)
        else:
            subset_dir = self.root / subset
            if not subset_dir.exists():
                subset_dir = self.root / 'musdb18' / subset
                if not subset_dir.exists():
                    subset_dir = self.root / 'musdb18hq' / subset
            self.track_dirs = list(subset_dir.glob('*')) if subset_dir.exists() else []
            self.tracks = self.track_dirs
        
        print(f"Found {len(self.tracks)} tracks in {subset} set")
    
    def __len__(self):
        return len(self.tracks) * 20  # More segments per epoch
    
    def __getitem__(self, idx):
        track_idx = idx % len(self.tracks)
        
        try:
            if HAS_MUSDB:
                track = self.tracks[track_idx]
                mixture = torch.from_numpy(track.audio.T).float()
                vocals = torch.from_numpy(track.targets['vocals'].audio.T).float()
            else:
                track_dir = self.tracks[track_idx]
                
                # Load files
                mixture, sr = torchaudio.load(track_dir / 'mixture.wav')
                vocals, _ = torchaudio.load(track_dir / 'vocals.wav')
                
                if sr != self.sample_rate:
                    mixture = torchaudio.functional.resample(mixture, sr, self.sample_rate)
                    vocals = torchaudio.functional.resample(vocals, sr, self.sample_rate)
        except Exception as e:
            # Return zeros on error
            print(f"Error loading track {track_idx}: {e}")
            zeros = torch.zeros(2, self.n_fft // 2 + 1, self.segment_samples // self.hop_length + 1)
            return {'mixture': zeros, 'vocals': zeros}
        
        # Random segment
        if mixture.shape[-1] > self.segment_samples:
            start = random.randint(0, mixture.shape[-1] - self.segment_samples)
            mixture = mixture[..., start:start + self.segment_samples]
            vocals = vocals[..., start:start + self.segment_samples]
        else:
            pad = self.segment_samples - mixture.shape[-1]
            mixture = F.pad(mixture, (0, pad))
            vocals = F.pad(vocals, (0, pad))
        
        # Mono
        mixture = mixture.mean(dim=0)
        vocals = vocals.mean(dim=0)
        
        # STFT
        window = torch.hann_window(self.n_fft)
        
        mix_stft = torch.stft(mixture, self.n_fft, self.hop_length,
                              window=window, return_complex=True)
        vox_stft = torch.stft(vocals, self.n_fft, self.hop_length,
                              window=window, return_complex=True)
        
        mix_spec = torch.stack([mix_stft.real, mix_stft.imag], dim=0)
        vox_spec = torch.stack([vox_stft.real, vox_stft.imag], dim=0)
        
        return {'mixture': mix_spec, 'vocals': vox_spec}


# ==============================================================================
# Loss Functions
# ==============================================================================

class MultiResolutionSTFTLoss(nn.Module):
    """Multi-resolution STFT loss for better audio quality"""
    
    def __init__(self, fft_sizes=[512, 1024, 2048], hop_sizes=[50, 120, 240],
                 win_lengths=[240, 600, 1200]):
        super().__init__()
        self.fft_sizes = fft_sizes
        self.hop_sizes = hop_sizes
        self.win_lengths = win_lengths
    
    def forward(self, pred, target):
        """
        Args:
            pred: Predicted waveform [B, T]
            target: Target waveform [B, T]
        """
        loss = 0
        for fft_size, hop_size, win_length in zip(self.fft_sizes, self.hop_sizes, self.win_lengths):
            window = torch.hann_window(win_length, device=pred.device)
            
            pred_stft = torch.stft(pred, fft_size, hop_size, win_length, window, return_complex=True)
            target_stft = torch.stft(target, fft_size, hop_size, win_length, window, return_complex=True)
            
            pred_mag = pred_stft.abs()
            target_mag = target_stft.abs()
            
            # Spectral convergence
            sc_loss = torch.norm(target_mag - pred_mag, p='fro') / (torch.norm(target_mag, p='fro') + 1e-8)
            
            # Log magnitude loss
            log_loss = F.l1_loss(torch.log(pred_mag + 1e-8), torch.log(target_mag + 1e-8))
            
            loss += sc_loss + log_loss
        
        return loss / len(self.fft_sizes)


class SeparationLoss(nn.Module):
    """Combined loss for source separation"""
    
    def __init__(self):
        super().__init__()
        self.l1 = nn.L1Loss()
    
    def forward(self, pred_masks, mixture, target_stems):
        """
        Args:
            pred_masks: List of predicted masks [B, 2, F, T]
            mixture: Input mixture [B, 2, F, T]
            target_stems: Target stems [B, n_stems, 2, F, T]
        """
        loss = 0
        n_stems = len(pred_masks)
        
        for i, mask in enumerate(pred_masks):
            pred_stem = mask * mixture
            target_stem = target_stems[:, i]
            
            # L1 loss on spectrogram
            loss += self.l1(pred_stem, target_stem)
        
        return loss / n_stems


# ==============================================================================
# Training Functions
# ==============================================================================

def train_epoch(model, dataloader, optimizer, device, use_simple=True):
    """Train for one epoch"""
    model.train()
    total_loss = 0
    l1_loss = nn.L1Loss()
    
    pbar = tqdm(dataloader, desc="Training")
    for batch in pbar:
        mixture = batch['mixture'].to(device)
        
        if use_simple:
            vocals = batch['vocals'].to(device)
            
            # Forward
            vocal_mask = model(mixture)
            pred_vocals = vocal_mask * mixture
            
            # Loss
            loss = l1_loss(pred_vocals, vocals)
        else:
            stems = batch['stems'].to(device)
            
            # Forward
            masks = model(mixture)
            
            # Loss
            loss = 0
            for i, mask in enumerate(masks):
                pred = mask * mixture
                loss += l1_loss(pred, stems[:, i])
            loss /= len(masks)
        
        # Backward
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        
        total_loss += loss.item()
        pbar.set_postfix(loss=f"{loss.item():.4f}")
    
    return total_loss / len(dataloader)


def validate(model, dataloader, device, use_simple=True):
    """Validate model"""
    model.eval()
    total_loss = 0
    l1_loss = nn.L1Loss()
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Validating"):
            mixture = batch['mixture'].to(device)
            
            if use_simple:
                vocals = batch['vocals'].to(device)
                vocal_mask = model(mixture)
                pred_vocals = vocal_mask * mixture
                loss = l1_loss(pred_vocals, vocals)
            else:
                stems = batch['stems'].to(device)
                masks = model(mixture)
                loss = 0
                for i, mask in enumerate(masks):
                    pred = mask * mixture
                    loss += l1_loss(pred, stems[:, i])
                loss /= len(masks)
            
            total_loss += loss.item()
    
    return total_loss / len(dataloader)


def export_to_onnx(model, output_path, n_fft=2048, device='cpu'):
    """Export model to ONNX"""
    model.eval()
    model = model.to(device)
    
    # Input shape: [B, 2, F, T] where F = n_fft//2 + 1
    n_bins = n_fft // 2 + 1
    dummy_input = torch.randn(1, 2, n_bins, 100).to(device)
    
    torch.onnx.export(
        model,
        dummy_input,
        output_path,
        input_names=['mixture_spec'],
        output_names=['vocal_mask'],
        dynamic_axes={
            'mixture_spec': {0: 'batch', 3: 'time'},
            'vocal_mask': {0: 'batch', 3: 'time'}
        },
        opset_version=14,
        dynamo=False,
        do_constant_folding=True,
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
        description='Train source separation model',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    # Data
    parser.add_argument('--data_dir', type=str, required=True,
                        help='Path to MUSDB18 directory')
    parser.add_argument('--segment_length', type=float, default=3.0,
                        help='Audio segment length in seconds')
    
    # Model
    parser.add_argument('--model', type=str, default='simple',
                        choices=['simple', 'unet'],
                        help='Model architecture')
    parser.add_argument('--hidden_channels', type=int, default=32,
                        help='Hidden channels')
    parser.add_argument('--n_fft', type=int, default=2048,
                        help='FFT size')
    parser.add_argument('--hop_length', type=int, default=512,
                        help='Hop length')
    
    # Training
    parser.add_argument('--epochs', type=int, default=100,
                        help='Number of epochs')
    parser.add_argument('--batch_size', type=int, default=8,
                        help='Batch size')
    parser.add_argument('--lr', type=float, default=1e-4,
                        help='Learning rate')
    parser.add_argument('--num_workers', type=int, default=4,
                        help='DataLoader workers')
    
    # Output
    parser.add_argument('--output_dir', type=str, default='./checkpoints/source_separation',
                        help='Output directory')
    parser.add_argument('--export_onnx', action='store_true',
                        help='Export to ONNX after training')
    
    args = parser.parse_args()
    
    # Setup
    device = torch.device('cuda' if torch.cuda.is_available() else 
                          'mps' if torch.backends.mps.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Create model
    use_simple = args.model == 'simple'
    if use_simple:
        model = SimpleSeparator(n_fft=args.n_fft, hidden_channels=args.hidden_channels)
        print("Using SimpleSeparator (vocals vs instrumental)")
    else:
        model = SourceSeparationUNet(n_fft=args.n_fft, hidden_channels=args.hidden_channels)
        print("Using SourceSeparationUNet (4 stems)")
    
    model = model.to(device)
    
    # Count parameters
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {n_params:,}")
    
    # Create datasets
    if use_simple:
        train_dataset = SimpleVocalDataset(
            args.data_dir, subset='train',
            segment_length=args.segment_length,
            n_fft=args.n_fft, hop_length=args.hop_length
        )
        val_dataset = SimpleVocalDataset(
            args.data_dir, subset='test',
            segment_length=args.segment_length,
            n_fft=args.n_fft, hop_length=args.hop_length
        )
    else:
        train_dataset = MUSDB18Dataset(
            args.data_dir, subset='train',
            segment_length=args.segment_length,
            n_fft=args.n_fft, hop_length=args.hop_length
        )
        val_dataset = MUSDB18Dataset(
            args.data_dir, subset='test',
            segment_length=args.segment_length,
            n_fft=args.n_fft, hop_length=args.hop_length
        )
    
    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size,
        shuffle=True, num_workers=args.num_workers,
        pin_memory=False
    )
    val_loader = DataLoader(
        val_dataset, batch_size=args.batch_size,
        shuffle=False, num_workers=args.num_workers,
        pin_memory=False
    )
    
    # Optimizer
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    
    # Training loop
    best_val_loss = float('inf')
    
    print(f"\nStarting training for {args.epochs} epochs...")
    print("="*60)
    
    for epoch in range(1, args.epochs + 1):
        start_time = time.time()
        
        train_loss = train_epoch(model, train_loader, optimizer, device, use_simple)
        val_loss = validate(model, val_loader, device, use_simple)
        
        scheduler.step()
        
        epoch_time = time.time() - start_time
        lr = optimizer.param_groups[0]['lr']
        
        print(f"Epoch {epoch}/{args.epochs} ({epoch_time:.1f}s) - "
              f"Train: {train_loss:.4f} - Val: {val_loss:.4f} - LR: {lr:.2e}")
        
        # Save best
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save({
                'epoch': epoch,
                'model': model.state_dict(),
                'optimizer': optimizer.state_dict(),
                'val_loss': val_loss,
                'config': vars(args)
            }, output_dir / 'best.pt')
            print(f"  ★ New best model saved (val_loss: {val_loss:.6f})")
        
        # Save latest
        torch.save({
            'epoch': epoch,
            'model': model.state_dict(),
            'optimizer': optimizer.state_dict(),
            'val_loss': val_loss,
            'config': vars(args)
        }, output_dir / 'latest.pt')
    
    print("\n" + "="*60)
    print("Training complete!")
    print(f"Best validation loss: {best_val_loss:.6f}")
    print(f"Checkpoints saved to: {output_dir}")
    print("="*60)
    
    # Export to ONNX
    if args.export_onnx:
        # Load best model
        checkpoint = torch.load(output_dir / 'best.pt', map_location='cpu')
        model.load_state_dict(checkpoint['model'])
        
        onnx_path = output_dir / 'source_separator.onnx'
        export_to_onnx(model, str(onnx_path), n_fft=args.n_fft, device='cpu')


if __name__ == '__main__':
    main()

