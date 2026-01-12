#!/usr/bin/env python3
"""
Auto EQ Model Training Script

Trains an MLP to predict EQ curves based on spectral analysis.
The model learns to match audio to target tonal profiles.

Model Architecture:
- Input: Mel spectrogram statistics (mean, std, percentiles)
- 4-layer MLP
- Output: 10-20 EQ band gains

Training approach:
- Generate synthetic training data by applying random EQ to audio
- Train model to predict the inverse EQ to "flatten" the sound
- Fine-tune on reference tracks for specific profiles

Usage:
    python auto_eq_train.py \
        --audio_dir ./data/music \
        --epochs 100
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


# EQ band frequencies (10-band)
EQ_FREQUENCIES = [31, 62, 125, 250, 500, 1000, 2000, 4000, 8000, 16000]


# ==============================================================================
# Model Architecture
# ==============================================================================

class AutoEQPredictor(nn.Module):
    """MLP for predicting EQ curves from spectral features"""
    
    def __init__(self, input_dim=160, hidden_dim=256, num_bands=10, dropout=0.3):
        super().__init__()
        
        self.model = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            
            nn.Linear(hidden_dim // 2, num_bands),
            nn.Tanh()  # Output: -1 to 1, scaled to dB
        )
        
        self.gain_scale = 12.0  # Maximum +/- 12 dB
    
    def forward(self, features):
        return self.model(features) * self.gain_scale


class AutoEQWithProfile(nn.Module):
    """EQ predictor with target profile embedding"""
    
    def __init__(self, input_dim=160, hidden_dim=256, num_bands=10, 
                 num_profiles=5, dropout=0.3):
        super().__init__()
        
        # Profile embeddings
        self.profile_embedding = nn.Embedding(num_profiles, 32)
        
        self.model = nn.Sequential(
            nn.Linear(input_dim + 32, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            
            nn.Linear(hidden_dim, num_bands),
            nn.Tanh()
        )
        
        self.gain_scale = 12.0
    
    def forward(self, features, profile_idx):
        profile_emb = self.profile_embedding(profile_idx)
        combined = torch.cat([features, profile_emb], dim=1)
        return self.model(combined) * self.gain_scale


# ==============================================================================
# EQ Processing
# ==============================================================================

class ParametricEQ:
    """Simple parametric EQ for data augmentation"""
    
    def __init__(self, sample_rate=44100, frequencies=EQ_FREQUENCIES):
        self.sample_rate = sample_rate
        self.frequencies = frequencies
    
    def apply(self, waveform, gains_db, q=1.0):
        """Apply EQ to waveform using biquad filters"""
        x = waveform.clone()
        
        for freq, gain in zip(self.frequencies, gains_db):
            if abs(gain) > 0.1:  # Only apply if significant
                x = torchaudio.functional.equalizer_biquad(
                    x, self.sample_rate, freq, gain, q
                )
        
        return x


# ==============================================================================
# Dataset
# ==============================================================================

class AutoEQDataset(Dataset):
    """Dataset for Auto EQ training with synthetic EQ augmentation"""
    
    def __init__(self, audio_dir, sample_rate=44100, segment_length=10.0,
                 n_mels=80, n_fft=2048, hop_length=512, augment=True):
        self.audio_dir = Path(audio_dir)
        self.sample_rate = sample_rate
        self.segment_samples = int(segment_length * sample_rate)
        self.augment = augment
        self.n_mels = n_mels
        
        # Find audio files
        self.files = list(self.audio_dir.glob("**/*.wav"))
        self.files.extend(self.audio_dir.glob("**/*.mp3"))
        self.files.extend(self.audio_dir.glob("**/*.flac"))
        
        print(f"Found {len(self.files)} audio files")
        
        self.mel_transform = torchaudio.transforms.MelSpectrogram(
            sample_rate=sample_rate,
            n_fft=n_fft,
            hop_length=hop_length,
            n_mels=n_mels
        )
        
        self.eq = ParametricEQ(sample_rate)
    
    def __len__(self):
        return len(self.files) * 10  # Multiple samples per file
    
    def __getitem__(self, idx):
        file_idx = idx % len(self.files)
        audio_path = self.files[file_idx]
        
        # Load audio
        waveform, sr = torchaudio.load(audio_path)
        
        if sr != self.sample_rate:
            waveform = torchaudio.functional.resample(waveform, sr, self.sample_rate)
        
        if waveform.size(0) > 1:
            waveform = waveform.mean(dim=0, keepdim=True)
        
        # Random segment
        if waveform.size(1) > self.segment_samples:
            start = np.random.randint(0, waveform.size(1) - self.segment_samples)
            waveform = waveform[:, start:start + self.segment_samples]
        elif waveform.size(1) < self.segment_samples:
            waveform = F.pad(waveform, (0, self.segment_samples - waveform.size(1)))
        
        # Generate random EQ curve
        random_eq = np.random.uniform(-10, 10, len(EQ_FREQUENCIES)).astype(np.float32)
        
        # Apply random EQ
        eq_waveform = self.eq.apply(waveform, random_eq)
        
        # Compute features from EQ'd audio
        features = self._extract_features(eq_waveform)
        
        # Target: negative of applied EQ (to "undo" it)
        target_eq = -torch.tensor(random_eq)
        
        return features, target_eq
    
    def _extract_features(self, waveform):
        """Extract spectral features for EQ prediction"""
        # Mel spectrogram
        mel = self.mel_transform(waveform)
        mel = torch.log(mel + 1e-8)
        mel = mel.squeeze(0)  # (mels, time)
        
        # Statistics
        mean = mel.mean(dim=1)
        std = mel.std(dim=1)
        p10 = torch.quantile(mel, 0.1, dim=1)
        p90 = torch.quantile(mel, 0.9, dim=1)
        
        # Concatenate features
        features = torch.cat([mean, std, p10, p90])  # 80*4 = 320 -> reduce
        
        # Reduce to input_dim
        # Simple averaging across frequency groups
        features = features.reshape(4, self.n_mels)
        features = F.adaptive_avg_pool1d(features.unsqueeze(0), 40).squeeze(0)
        features = features.flatten()  # 160
        
        return features


# ==============================================================================
# Training
# ==============================================================================

def train_epoch(model, dataloader, optimizer, device):
    model.train()
    total_loss = 0
    
    for features, target_eq in tqdm(dataloader, desc="Training", leave=False):
        features = features.to(device)
        target_eq = target_eq.to(device)
        
        optimizer.zero_grad()
        
        pred_eq = model(features)
        loss = F.mse_loss(pred_eq, target_eq)
        
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        
        total_loss += loss.item()
    
    return total_loss / len(dataloader)


def validate(model, dataloader, device):
    model.eval()
    total_loss = 0
    total_mae = 0
    
    with torch.no_grad():
        for features, target_eq in dataloader:
            features = features.to(device)
            target_eq = target_eq.to(device)
            
            pred_eq = model(features)
            
            loss = F.mse_loss(pred_eq, target_eq)
            mae = F.l1_loss(pred_eq, target_eq)
            
            total_loss += loss.item()
            total_mae += mae.item()
    
    n = len(dataloader)
    return total_loss / n, total_mae / n


def export_to_onnx(model, output_path, input_dim=160, device='cpu'):
    model.eval()
    model = model.to(device)
    
    dummy_input = torch.randn(1, input_dim).to(device)
    
    torch.onnx.export(
        model, dummy_input, output_path,
        input_names=['spectral_features'],
        output_names=['eq_gains'],
        dynamic_axes={
            'spectral_features': {0: 'batch'},
            'eq_gains': {0: 'batch'}
        },
        opset_version=14
    )
    print(f"Exported to {output_path}")


def main():
    parser = argparse.ArgumentParser(description='Train Auto EQ predictor')
    parser.add_argument('--audio_dir', type=str, required=True,
                        help='Directory containing audio files')
    parser.add_argument('--output_dir', type=str, default='./checkpoints')
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--lr', type=float, default=1e-3)
    args = parser.parse_args()
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Create dataset
    dataset = AutoEQDataset(args.audio_dir)
    
    train_size = int(0.9 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(
        dataset, [train_size, val_size]
    )
    
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size,
                              shuffle=True, num_workers=4)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size)
    
    # Create model
    model = AutoEQPredictor(input_dim=160, num_bands=len(EQ_FREQUENCIES)).to(device)
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs)
    
    best_mae = float('inf')
    
    for epoch in range(args.epochs):
        train_loss = train_epoch(model, train_loader, optimizer, device)
        val_loss, val_mae = validate(model, val_loader, device)
        scheduler.step()
        
        print(f"Epoch {epoch+1}/{args.epochs} - "
              f"Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}, "
              f"Val MAE: {val_mae:.2f} dB")
        
        if val_mae < best_mae:
            best_mae = val_mae
            torch.save(model.state_dict(), f"{args.output_dir}/auto_eq_best.pt")
    
    # Export
    model.load_state_dict(torch.load(f"{args.output_dir}/auto_eq_best.pt"))
    export_to_onnx(model, f"{args.output_dir}/auto_eq.onnx")
    print(f"\nBest validation MAE: {best_mae:.2f} dB")


if __name__ == '__main__':
    main()



