#!/usr/bin/env python3
"""
Audio Super-Resolution Training Script

Trains a model to upsample low-resolution audio (8kHz/16kHz) to high-resolution (48kHz).
Uses a lightweight U-Net style architecture for real-time processing.

Usage:
    python audio_super_resolution_train.py --data_dir ./datasets/super_res/data --epochs 30
"""

import argparse
import os
import sys
import random
from pathlib import Path
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import torchaudio
from tqdm import tqdm


class AudioSuperResolutionModel(nn.Module):
    """
    Lightweight U-Net for audio super-resolution.
    Takes low-res spectrogram and outputs high-res spectrogram.
    """
    def __init__(self, n_fft: int = 512, scale_factor: int = 3):
        super().__init__()
        self.n_fft = n_fft
        self.scale_factor = scale_factor  # 16kHz -> 48kHz = 3x
        
        # Input: (batch, 1, freq, time)
        # Encoder
        self.enc1 = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.LeakyReLU(0.2),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.LeakyReLU(0.2),
        )
        self.pool1 = nn.MaxPool2d(2)
        
        self.enc2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2),
        )
        self.pool2 = nn.MaxPool2d(2)
        
        # Bottleneck
        self.bottleneck = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2),
        )
        
        # Decoder with upsampling
        self.up2 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.dec2 = nn.Sequential(
            nn.Conv2d(128, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2),
        )
        
        self.up1 = nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2)
        self.dec1 = nn.Sequential(
            nn.Conv2d(64, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.LeakyReLU(0.2),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.LeakyReLU(0.2),
        )
        
        # Super-resolution upsampling (frequency dimension)
        self.sr_upsample = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.LeakyReLU(0.2),
            nn.Conv2d(64, scale_factor, kernel_size=3, padding=1),  # Output scale_factor channels
        )
        
        # Final output
        self.final = nn.Conv2d(1, 1, kernel_size=1)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, 1, freq, time)
        
        # Encoder
        e1 = self.enc1(x)
        p1 = self.pool1(e1)
        
        e2 = self.enc2(p1)
        p2 = self.pool2(e2)
        
        # Bottleneck
        b = self.bottleneck(p2)
        
        # Decoder
        u2 = self.up2(b)
        # Handle size mismatch
        if u2.shape != e2.shape:
            u2 = F.interpolate(u2, size=e2.shape[2:], mode='bilinear', align_corners=False)
        d2 = self.dec2(torch.cat([u2, e2], dim=1))
        
        u1 = self.up1(d2)
        if u1.shape != e1.shape:
            u1 = F.interpolate(u1, size=e1.shape[2:], mode='bilinear', align_corners=False)
        d1 = self.dec1(torch.cat([u1, e1], dim=1))
        
        # Super-resolution: upsample frequency dimension
        sr = self.sr_upsample(d1)  # (batch, scale_factor, freq, time)
        
        # Pixel shuffle for frequency upsampling
        batch, c, freq, time = sr.shape
        sr = sr.permute(0, 2, 1, 3)  # (batch, freq, scale_factor, time)
        sr = sr.reshape(batch, freq * c, time)  # (batch, freq*scale_factor, time)
        sr = sr.unsqueeze(1)  # (batch, 1, freq*scale_factor, time)
        
        # Final conv
        out = self.final(sr)
        
        return out


class SuperResolutionDataset(Dataset):
    """Dataset for audio super-resolution training."""
    
    def __init__(
        self,
        audio_dir: str,
        target_sr: int = 48000,
        low_sr: int = 16000,
        segment_length: float = 1.0,
        n_fft: int = 512,
        max_files: Optional[int] = None,
    ):
        self.audio_dir = Path(audio_dir)
        self.target_sr = target_sr
        self.low_sr = low_sr
        self.segment_samples = int(segment_length * target_sr)
        self.low_segment_samples = int(segment_length * low_sr)
        self.n_fft = n_fft
        
        # Find audio files
        self.files = []
        for ext in ['*.wav', '*.flac', '*.mp3']:
            self.files.extend(list(self.audio_dir.rglob(ext)))
        
        if max_files:
            self.files = self.files[:max_files]
        
        print(f"Found {len(self.files)} audio files")
        
    def __len__(self):
        return len(self.files) * 4  # Multiple segments per file
    
    def __getitem__(self, idx):
        file_idx = idx // 4
        segment_idx = idx % 4
        
        audio_path = self.files[file_idx]
        
        try:
            # Load high-res audio
            waveform, sr = torchaudio.load(str(audio_path))
            
            # Convert to mono
            if waveform.shape[0] > 1:
                waveform = waveform.mean(dim=0, keepdim=True)
            
            # Resample to target SR if needed
            if sr != self.target_sr:
                resampler = torchaudio.transforms.Resample(sr, self.target_sr)
                waveform = resampler(waveform)
            
            # Get segment
            if waveform.shape[1] >= self.segment_samples:
                max_start = waveform.shape[1] - self.segment_samples
                start = random.randint(0, max_start) if max_start > 0 else 0
                high_res = waveform[:, start:start + self.segment_samples]
            else:
                # Pad if too short
                high_res = F.pad(waveform, (0, self.segment_samples - waveform.shape[1]))
            
            # Create low-res version by downsampling
            downsampler = torchaudio.transforms.Resample(self.target_sr, self.low_sr)
            low_res = downsampler(high_res)
            
            # Compute spectrograms
            low_spec = torch.stft(
                low_res.squeeze(0),
                n_fft=self.n_fft,
                hop_length=self.n_fft // 4,
                win_length=self.n_fft,
                window=torch.hann_window(self.n_fft),
                return_complex=True,
            )
            low_spec = torch.abs(low_spec).unsqueeze(0)  # (1, freq, time)
            
            high_spec = torch.stft(
                high_res.squeeze(0),
                n_fft=self.n_fft * 3,  # Higher resolution for target
                hop_length=(self.n_fft * 3) // 4,
                win_length=self.n_fft * 3,
                window=torch.hann_window(self.n_fft * 3),
                return_complex=True,
            )
            high_spec = torch.abs(high_spec).unsqueeze(0)  # (1, freq, time)
            
            # Normalize
            low_spec = (low_spec - low_spec.mean()) / (low_spec.std() + 1e-8)
            high_spec = (high_spec - high_spec.mean()) / (high_spec.std() + 1e-8)
            
            # Match time dimensions
            min_time = min(low_spec.shape[2], high_spec.shape[2])
            low_spec = low_spec[:, :, :min_time]
            high_spec = high_spec[:, :, :min_time]
            
            return low_spec, high_spec
            
        except Exception as e:
            # Return zeros on error
            low_spec = torch.zeros(1, self.n_fft // 2 + 1, 64)
            high_spec = torch.zeros(1, (self.n_fft * 3) // 2 + 1, 64)
            return low_spec, high_spec


def collate_fn(batch):
    """Custom collate to handle variable sizes."""
    low_specs, high_specs = zip(*batch)
    
    # Find min dimensions
    min_freq_low = min(s.shape[1] for s in low_specs)
    min_freq_high = min(s.shape[1] for s in high_specs)
    min_time = min(min(s.shape[2] for s in low_specs), min(s.shape[2] for s in high_specs))
    
    # Crop to min size
    low_batch = torch.stack([s[:, :min_freq_low, :min_time] for s in low_specs])
    high_batch = torch.stack([s[:, :min_freq_high, :min_time] for s in high_specs])
    
    return low_batch, high_batch


def train_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> Tuple[float, float]:
    model.train()
    total_loss = 0.0
    
    pbar = tqdm(dataloader, desc="Training")
    for low_spec, high_spec in pbar:
        low_spec = low_spec.to(device)
        high_spec = high_spec.to(device)
        
        optimizer.zero_grad()
        
        # Forward
        output = model(low_spec)
        
        # Resize output to match target
        if output.shape != high_spec.shape:
            output = F.interpolate(output, size=high_spec.shape[2:], mode='bilinear', align_corners=False)
        
        # L1 loss for spectral reconstruction
        loss = F.l1_loss(output, high_spec)
        
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        pbar.set_postfix(loss=f"{loss.item():.4f}")
    
    return total_loss / len(dataloader), 0.0


def validate(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
) -> Tuple[float, float]:
    model.eval()
    total_loss = 0.0
    
    with torch.no_grad():
        for low_spec, high_spec in tqdm(dataloader, desc="Validating"):
            low_spec = low_spec.to(device)
            high_spec = high_spec.to(device)
            
            output = model(low_spec)
            
            if output.shape != high_spec.shape:
                output = F.interpolate(output, size=high_spec.shape[2:], mode='bilinear', align_corners=False)
            
            loss = F.l1_loss(output, high_spec)
            total_loss += loss.item()
    
    return total_loss / len(dataloader), 0.0


def export_onnx(model: nn.Module, output_path: str, device: torch.device):
    """Export model to ONNX format."""
    model.eval()
    
    # Create dummy input
    dummy_input = torch.randn(1, 1, 257, 64).to(device)  # (batch, channels, freq, time)
    
    torch.onnx.export(
        model,
        dummy_input,
        output_path,
        input_names=['spectrogram'],
        output_names=['enhanced'],
        dynamic_axes={
            'spectrogram': {0: 'batch', 3: 'time'},
            'enhanced': {0: 'batch', 3: 'time'},
        },
        opset_version=14,
        dynamo=False,
    )
    print(f"Exported model to {output_path}")
    
    # Validate
    import onnx
    model_onnx = onnx.load(output_path)
    onnx.checker.check_model(model_onnx)
    print("ONNX model validation passed!")


def main():
    parser = argparse.ArgumentParser(description="Train Audio Super-Resolution model")
    parser.add_argument('--data_dir', type=str, required=True, help='Path to audio data')
    parser.add_argument('--val_dir', type=str, default=None, help='Path to validation data')
    parser.add_argument('--epochs', type=int, default=30, help='Number of epochs')
    parser.add_argument('--batch_size', type=int, default=16, help='Batch size')
    parser.add_argument('--lr', type=float, default=1e-4, help='Learning rate')
    parser.add_argument('--num_workers', type=int, default=0, help='DataLoader workers')
    parser.add_argument('--output_dir', type=str, default='checkpoints/super_res', help='Output directory')
    parser.add_argument('--export_onnx', action='store_true', help='Export to ONNX after training')
    parser.add_argument('--max_files', type=int, default=None, help='Max files to use')
    args = parser.parse_args()
    
    # Setup
    device = torch.device('mps' if torch.backends.mps.is_available() else 
                          'cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Create datasets
    train_dataset = SuperResolutionDataset(
        args.data_dir,
        max_files=args.max_files,
    )
    
    val_dir = args.val_dir if args.val_dir else args.data_dir
    val_dataset = SuperResolutionDataset(
        val_dir,
        max_files=args.max_files // 5 if args.max_files else None,
    )
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=collate_fn,
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_fn,
    )
    
    # Create model
    model = AudioSuperResolutionModel().to(device)
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs)
    
    best_val_loss = float('inf')
    
    # Training loop
    for epoch in range(1, args.epochs + 1):
        print(f"\nEpoch {epoch}/{args.epochs}")
        
        train_loss, _ = train_epoch(model, train_loader, optimizer, device)
        val_loss, _ = validate(model, val_loader, device)
        
        scheduler.step()
        
        print(f"Train Loss: {train_loss:.4f}")
        print(f"Val Loss: {val_loss:.4f}")
        
        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), output_dir / 'best_model.pt')
            print(f"Saved best model (val_loss={val_loss:.4f})")
    
    print("\n" + "="*60)
    print("Training complete!")
    print(f"Best validation loss: {best_val_loss:.4f}")
    print("="*60)
    
    # Export ONNX
    if args.export_onnx:
        model.load_state_dict(torch.load(output_dir / 'best_model.pt', weights_only=True))
        export_onnx(model, str(output_dir / 'audio_super_resolution.onnx'), device)


if __name__ == '__main__':
    main()

