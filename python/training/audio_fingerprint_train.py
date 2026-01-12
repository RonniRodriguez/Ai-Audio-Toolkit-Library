#!/usr/bin/env python3
"""
Audio Fingerprinting Model Training Script

Trains a neural network to generate compact audio embeddings for
audio identification and matching (similar to Shazam/SoundHound).

Model Architecture:
- Input: Log-mel spectrogram (80 bins)
- Encoder: CNN with attention pooling
- Output: 128-dim embedding vector

Training uses contrastive learning:
- Positive pairs: augmented versions of same audio
- Negative pairs: different audio clips
- Loss: NT-Xent (Normalized Temperature-scaled Cross Entropy)

Usage:
    python audio_fingerprint_train.py \
        --audio_dir ./data/music \
        --epochs 50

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
import numpy as np
from tqdm import tqdm

# Optional: Weights & Biases logging
try:
    import wandb
    HAS_WANDB = True
except ImportError:
    HAS_WANDB = False


# ==============================================================================
# Audio Augmentations
# ==============================================================================

class AudioAugmentor:
    """Audio augmentations for contrastive learning"""
    
    def __init__(self, sample_rate=16000):
        self.sample_rate = sample_rate
    
    def __call__(self, audio):
        """Apply random augmentations"""
        # Random gain
        if random.random() < 0.5:
            gain = 10 ** (random.uniform(-6, 6) / 20)
            audio = audio * gain
        
        # Random time shift
        if random.random() < 0.3:
            shift = int(random.uniform(-0.1, 0.1) * audio.size(-1))
            audio = torch.roll(audio, shift, dims=-1)
        
        # Add noise
        if random.random() < 0.3:
            noise_level = random.uniform(0.001, 0.01)
            noise = torch.randn_like(audio) * noise_level
            audio = audio + noise
        
        # Random low-pass filter (simulate phone/radio quality)
        if random.random() < 0.2:
            # Simple approximation: average nearby samples
            kernel_size = random.choice([3, 5, 7])
            if audio.dim() == 1:
                audio = audio.unsqueeze(0).unsqueeze(0)
            audio = F.avg_pool1d(audio, kernel_size, stride=1, padding=kernel_size//2)
            audio = audio.squeeze()
        
        # Clip
        audio = torch.clamp(audio, -1, 1)
        
        return audio


# ==============================================================================
# Model Architecture
# ==============================================================================

class ConvBlock(nn.Module):
    """Convolutional block with batch norm and activation"""
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, dropout=0.1):
        super().__init__()
        padding = kernel_size // 2
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding)
        self.bn = nn.BatchNorm2d(out_channels)
        self.activation = nn.LeakyReLU(0.2)
        self.dropout = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()
    
    def forward(self, x):
        return self.dropout(self.activation(self.bn(self.conv(x))))


class AttentionPool(nn.Module):
    """Attention-based pooling over time dimension"""
    def __init__(self, in_dim):
        super().__init__()
        self.attention = nn.Sequential(
            nn.Linear(in_dim, in_dim // 4),
            nn.Tanh(),
            nn.Linear(in_dim // 4, 1)
        )
    
    def forward(self, x):
        # x: (batch, channels, freq, time)
        # Pool over freq first
        x = x.mean(dim=2)  # (batch, channels, time)
        x = x.permute(0, 2, 1)  # (batch, time, channels)
        
        # Compute attention weights
        attn_weights = self.attention(x)  # (batch, time, 1)
        attn_weights = F.softmax(attn_weights, dim=1)
        
        # Weighted sum
        x = (x * attn_weights).sum(dim=1)  # (batch, channels)
        return x


class AudioFingerprinter(nn.Module):
    """
    Neural audio fingerprinting model.
    
    Generates compact embeddings from audio spectrograms that are:
    - Robust to noise, compression, time shifts
    - Discriminative between different audio content
    - Compact (128-dim by default)
    """
    
    def __init__(self, input_dim=80, embedding_dim=128, hidden_dim=64, dropout=0.1):
        super().__init__()
        self.input_dim = input_dim
        self.embedding_dim = embedding_dim
        
        # CNN encoder
        self.encoder = nn.Sequential(
            ConvBlock(1, hidden_dim, kernel_size=7, stride=2, dropout=dropout),
            ConvBlock(hidden_dim, hidden_dim * 2, kernel_size=5, stride=2, dropout=dropout),
            ConvBlock(hidden_dim * 2, hidden_dim * 4, kernel_size=3, stride=2, dropout=dropout),
            ConvBlock(hidden_dim * 4, hidden_dim * 8, kernel_size=3, stride=2, dropout=dropout),
        )
        
        # Attention pooling
        self.pool = AttentionPool(hidden_dim * 8)
        
        # Projection head (for contrastive learning)
        self.projector = nn.Sequential(
            nn.Linear(hidden_dim * 8, hidden_dim * 4),
            nn.LeakyReLU(0.2),
            nn.Linear(hidden_dim * 4, embedding_dim),
        )
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='leaky_relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
    
    def forward(self, x):
        # x: (batch, mels, time)
        # Add channel dimension
        x = x.unsqueeze(1)  # (batch, 1, mels, time)
        
        # Encode
        x = self.encoder(x)  # (batch, hidden*8, freq/16, time/16)
        
        # Pool
        x = self.pool(x)  # (batch, hidden*8)
        
        # Project to embedding
        embedding = self.projector(x)  # (batch, embedding_dim)
        
        # L2 normalize
        embedding = F.normalize(embedding, p=2, dim=-1)
        
        return embedding
    
    def get_fingerprint(self, x):
        """Get fingerprint without gradient tracking"""
        with torch.no_grad():
            return self.forward(x)


# ==============================================================================
# Dataset
# ==============================================================================

class AudioFingerprintDataset(Dataset):
    """
    Dataset for audio fingerprinting with contrastive learning.
    
    Each sample returns two augmented views of the same audio clip.
    """
    
    def __init__(self, audio_dir, sample_rate=16000, segment_length=3.0,
                 n_mels=80, n_fft=512, hop_length=160, augment=True):
        
        self.audio_dir = Path(audio_dir)
        self.sample_rate = sample_rate
        self.segment_samples = int(segment_length * sample_rate)
        self.n_mels = n_mels
        self.augment = augment
        
        # Find all audio files
        self.files = []
        for ext in ['*.wav', '*.mp3', '*.flac', '*.ogg', '*.m4a']:
            self.files.extend(list(self.audio_dir.rglob(ext)))
        
        # Limit dataset size for faster training
        self.files = self.files[:10000]
        
        print(f"Found {len(self.files)} audio files in {audio_dir}")
        
        # Mel spectrogram transform
        self.mel_transform = torchaudio.transforms.MelSpectrogram(
            sample_rate=sample_rate,
            n_fft=n_fft,
            hop_length=hop_length,
            n_mels=n_mels,
            f_min=20,
            f_max=sample_rate // 2
        )
        
        # Augmentor
        self.augmentor = AudioAugmentor(sample_rate) if augment else None
        self.resampler = None
    
    def __len__(self):
        return len(self.files)
    
    def __getitem__(self, idx):
        audio_path = self.files[idx]
        
        try:
            # Load audio
            audio, sr = torchaudio.load(audio_path)
        except Exception as e:
            # Return random noise if file fails to load
            audio = torch.randn(1, self.segment_samples) * 0.1
            sr = self.sample_rate
        
        # Resample if needed
        if sr != self.sample_rate:
            if self.resampler is None or getattr(self, '_last_sr', None) != sr:
                self.resampler = torchaudio.transforms.Resample(sr, self.sample_rate)
                self._last_sr = sr
            audio = self.resampler(audio)
        
        # Convert to mono
        if audio.size(0) > 1:
            audio = audio.mean(dim=0, keepdim=True)
        
        audio = audio.squeeze(0)
        
        # Random segment extraction
        if audio.size(0) > self.segment_samples:
            start = random.randint(0, audio.size(0) - self.segment_samples)
            audio = audio[start:start + self.segment_samples]
        elif audio.size(0) < self.segment_samples:
            # Pad if too short
            pad = self.segment_samples - audio.size(0)
            audio = F.pad(audio, (0, pad))
        
        # Create two augmented views
        if self.augmentor:
            view1 = self.augmentor(audio.clone())
            view2 = self.augmentor(audio.clone())
        else:
            view1 = audio
            view2 = audio
        
        # Compute mel spectrograms
        mel1 = self.mel_transform(view1.unsqueeze(0)).squeeze(0)
        mel2 = self.mel_transform(view2.unsqueeze(0)).squeeze(0)
        
        # Log scale
        mel1 = torch.log(mel1 + 1e-8)
        mel2 = torch.log(mel2 + 1e-8)
        
        return mel1, mel2


# ==============================================================================
# Contrastive Loss
# ==============================================================================

class NTXentLoss(nn.Module):
    """
    Normalized Temperature-scaled Cross Entropy Loss (NT-Xent)
    
    Used in SimCLR for contrastive learning.
    """
    
    def __init__(self, temperature=0.07):
        super().__init__()
        self.temperature = temperature
    
    def forward(self, z1, z2):
        """
        Args:
            z1: embeddings of view 1 (batch, embedding_dim)
            z2: embeddings of view 2 (batch, embedding_dim)
        """
        batch_size = z1.size(0)
        
        # Concatenate embeddings
        z = torch.cat([z1, z2], dim=0)  # (2*batch, embedding_dim)
        
        # Compute similarity matrix
        sim = torch.mm(z, z.t()) / self.temperature  # (2*batch, 2*batch)
        
        # Create labels: positive pairs are (i, i+batch) and (i+batch, i)
        labels = torch.cat([
            torch.arange(batch_size, 2 * batch_size),
            torch.arange(batch_size)
        ]).to(z.device)
        
        # Mask out self-similarity
        mask = torch.eye(2 * batch_size, dtype=torch.bool).to(z.device)
        sim.masked_fill_(mask, float('-inf'))
        
        # Cross entropy loss
        loss = F.cross_entropy(sim, labels)
        
        return loss


# ==============================================================================
# Training Loop
# ==============================================================================

def train_epoch(model, dataloader, optimizer, criterion, device, scaler=None):
    model.train()
    total_loss = 0
    
    pbar = tqdm(dataloader, desc="Training", leave=False)
    for batch_idx, (mel1, mel2) in enumerate(pbar):
        mel1 = mel1.to(device)
        mel2 = mel2.to(device)
        
        optimizer.zero_grad()
        
        if scaler is not None:
            with torch.cuda.amp.autocast():
                z1 = model(mel1)
                z2 = model(mel2)
                loss = criterion(z1, z2)
            
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            z1 = model(mel1)
            z2 = model(mel2)
            loss = criterion(z1, z2)
            
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        
        total_loss += loss.item()
        pbar.set_postfix({'loss': f'{loss.item():.4f}'})
    
    return total_loss / len(dataloader)


def validate(model, dataloader, criterion, device):
    model.eval()
    total_loss = 0
    
    with torch.no_grad():
        for mel1, mel2 in tqdm(dataloader, desc="Validating", leave=False):
            mel1 = mel1.to(device)
            mel2 = mel2.to(device)
            
            z1 = model(mel1)
            z2 = model(mel2)
            loss = criterion(z1, z2)
            
            total_loss += loss.item()
    
    return total_loss / len(dataloader)


def export_to_onnx(model, output_path, input_shape=(1, 80, 100), device='cpu'):
    """Export trained model to ONNX format"""
    model.eval()
    model = model.to(device)
    
    dummy_input = torch.randn(*input_shape).to(device)
    
    torch.onnx.export(
        model,
        dummy_input,
        output_path,
        input_names=['input'],
        output_names=['embedding'],
        dynamic_axes={
            'input': {0: 'batch', 2: 'time'},
            'embedding': {0: 'batch'}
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
        description='Train audio fingerprinting model',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    # Data arguments
    parser.add_argument('--audio_dir', type=str, required=True,
                        help='Directory containing audio files')
    parser.add_argument('--val_audio_dir', type=str, default=None,
                        help='Validation audio directory')
    
    # Model arguments
    parser.add_argument('--embedding_dim', type=int, default=128,
                        help='Embedding dimension')
    parser.add_argument('--hidden_dim', type=int, default=64,
                        help='Hidden dimension')
    parser.add_argument('--dropout', type=float, default=0.1,
                        help='Dropout rate')
    
    # Training arguments
    parser.add_argument('--epochs', type=int, default=50,
                        help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=32,
                        help='Batch size')
    parser.add_argument('--lr', type=float, default=3e-4,
                        help='Learning rate')
    parser.add_argument('--weight_decay', type=float, default=1e-5,
                        help='Weight decay')
    parser.add_argument('--temperature', type=float, default=0.07,
                        help='NT-Xent temperature')
    parser.add_argument('--segment_length', type=float, default=3.0,
                        help='Audio segment length in seconds')
    parser.add_argument('--sample_rate', type=int, default=16000,
                        help='Audio sample rate')
    
    # Output arguments
    parser.add_argument('--output_dir', type=str, default='./checkpoints/audio_fingerprint',
                        help='Output directory')
    parser.add_argument('--resume', type=str, default=None,
                        help='Resume from checkpoint')
    parser.add_argument('--export_onnx', action='store_true',
                        help='Export best model to ONNX')
    
    # Misc arguments
    parser.add_argument('--num_workers', type=int, default=4,
                        help='DataLoader workers')
    parser.add_argument('--wandb', action='store_true',
                        help='Use Weights & Biases logging')
    
    args = parser.parse_args()
    
    # Setup device
    if torch.cuda.is_available():
        device = torch.device('cuda')
    elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        device = torch.device('mps')
    else:
        device = torch.device('cpu')
    
    print(f"Using device: {device}")
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Initialize W&B
    if args.wandb and HAS_WANDB:
        wandb.init(project='audio-fingerprint', config=vars(args))
    
    # Create datasets
    print("\nLoading datasets...")
    
    train_dataset = AudioFingerprintDataset(
        audio_dir=args.audio_dir,
        sample_rate=args.sample_rate,
        segment_length=args.segment_length,
        augment=True
    )
    
    # Validation dataset
    if args.val_audio_dir:
        val_dataset = AudioFingerprintDataset(
            audio_dir=args.val_audio_dir,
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
    
    # Create model
    print(f"\nCreating model...")
    model = AudioFingerprinter(
        embedding_dim=args.embedding_dim,
        hidden_dim=args.hidden_dim,
        dropout=args.dropout
    )
    model = model.to(device)
    
    # Count parameters
    num_params = sum(p.numel() for p in model.parameters())
    num_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model parameters: {num_params:,} ({num_trainable:,} trainable)")
    
    # Loss and optimizer
    criterion = NTXentLoss(temperature=args.temperature)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs)
    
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
    
    # Training loop
    print("\n" + "="*60)
    print("Starting training...")
    print("="*60 + "\n")
    
    for epoch in range(start_epoch, args.epochs):
        epoch_start = time.time()
        
        # Train
        train_loss = train_epoch(model, train_loader, optimizer, criterion, device)
        
        # Validate
        val_loss = validate(model, val_loader, criterion, device)
        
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
        export_to_onnx(model, output_dir / 'audio_fingerprint.onnx', device='cpu')
    
    print("\n" + "="*60)
    print("Training complete!")
    print(f"Best validation loss: {best_val_loss:.6f}")
    print(f"Checkpoints saved to: {output_dir}")
    print("="*60 + "\n")
    
    if args.wandb and HAS_WANDB:
        wandb.finish()


if __name__ == '__main__':
    main()

