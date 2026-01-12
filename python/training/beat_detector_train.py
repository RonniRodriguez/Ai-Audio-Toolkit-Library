#!/usr/bin/env python3
"""
Beat Detector Model Training Script

Trains an LSTM-based neural network for beat detection and BPM estimation.

Model Architecture:
- Input: Onset strength / mel spectrogram features
- 2-layer Bidirectional LSTM
- Fully connected output for beat probability per frame

Datasets:
- Ballroom Dataset (ballroom dance music with beat annotations)
- GTZAN Rhythm Dataset
- SMC Dataset (Soundtrack Music Collection)

Usage:
    python beat_detector_train.py \
        --data_dir ./data/ballroom \
        --epochs 100

Requirements:
    pip install -r requirements.txt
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
import librosa


# ==============================================================================
# Model Architecture
# ==============================================================================

class BeatDetectorLSTM(nn.Module):
    """LSTM-based beat detector"""
    
    def __init__(self, input_dim=80, hidden_dim=128, num_layers=2, dropout=0.2):
        super().__init__()
        
        # Input projection
        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        
        # Bidirectional LSTM
        self.lstm = nn.LSTM(
            hidden_dim, hidden_dim,
            num_layers=num_layers,
            bidirectional=True,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )
        
        # Output heads
        self.beat_head = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid()  # Beat probability per frame
        )
        
        self.downbeat_head = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid()  # Downbeat probability
        )
    
    def forward(self, x):
        # x: (batch, time, features)
        x = self.input_proj(x)
        x, _ = self.lstm(x)
        
        beats = self.beat_head(x).squeeze(-1)
        downbeats = self.downbeat_head(x).squeeze(-1)
        
        return beats, downbeats


class TCNBeatDetector(nn.Module):
    """Temporal Convolutional Network for beat detection (alternative)"""
    
    def __init__(self, input_dim=80, hidden_dim=64, num_layers=8, kernel_size=3):
        super().__init__()
        
        layers = []
        for i in range(num_layers):
            dilation = 2 ** i
            in_channels = input_dim if i == 0 else hidden_dim
            layers.append(nn.Conv1d(in_channels, hidden_dim, kernel_size, 
                                   padding=(kernel_size-1)*dilation, dilation=dilation))
            layers.append(nn.BatchNorm1d(hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(0.2))
        
        self.tcn = nn.Sequential(*layers)
        self.output = nn.Conv1d(hidden_dim, 2, 1)  # beats, downbeats
    
    def forward(self, x):
        # x: (batch, time, features) -> (batch, features, time)
        x = x.permute(0, 2, 1)
        x = self.tcn(x)
        x = self.output(x)
        x = torch.sigmoid(x)
        return x[:, 0, :], x[:, 1, :]  # beats, downbeats


# ==============================================================================
# Dataset
# ==============================================================================

class BeatDataset(Dataset):
    """Dataset for beat detection training"""
    
    def __init__(self, audio_dir, annotation_dir, sample_rate=22050, 
                 hop_length=512, segment_length=10.0, n_mels=80):
        self.audio_dir = Path(audio_dir)
        self.annotation_dir = Path(annotation_dir)
        self.sample_rate = sample_rate
        self.hop_length = hop_length
        self.segment_frames = int(segment_length * sample_rate / hop_length)
        self.n_mels = n_mels
        
        # Find all audio files with annotations
        self.files = []
        for audio_file in self.audio_dir.glob("*.wav"):
            ann_file = self.annotation_dir / f"{audio_file.stem}.beats"
            if ann_file.exists():
                self.files.append((audio_file, ann_file))
        
        print(f"Found {len(self.files)} files with beat annotations")
        
        self.mel_transform = torchaudio.transforms.MelSpectrogram(
            sample_rate=sample_rate,
            n_fft=2048,
            hop_length=hop_length,
            n_mels=n_mels
        )
    
    def __len__(self):
        return len(self.files)
    
    def __getitem__(self, idx):
        audio_path, ann_path = self.files[idx]
        
        # Load audio
        waveform, sr = torchaudio.load(audio_path)
        if sr != self.sample_rate:
            waveform = torchaudio.functional.resample(waveform, sr, self.sample_rate)
        
        if waveform.size(0) > 1:
            waveform = waveform.mean(dim=0, keepdim=True)
        
        # Compute mel spectrogram
        mel = self.mel_transform(waveform)
        mel = torch.log(mel + 1e-8)
        mel = mel.squeeze(0).T  # (time, mels)
        
        # Load beat annotations
        beat_times, downbeat_flags = self._load_annotations(ann_path)
        
        # Convert beat times to frame indices
        beat_frames = (beat_times * self.sample_rate / self.hop_length).astype(int)
        
        # Create target arrays
        num_frames = mel.size(0)
        beat_target = torch.zeros(num_frames)
        downbeat_target = torch.zeros(num_frames)
        
        for i, frame in enumerate(beat_frames):
            if 0 <= frame < num_frames:
                beat_target[frame] = 1.0
                if i < len(downbeat_flags) and downbeat_flags[i]:
                    downbeat_target[frame] = 1.0
        
        # Random segment
        if num_frames > self.segment_frames:
            start = np.random.randint(0, num_frames - self.segment_frames)
            mel = mel[start:start + self.segment_frames]
            beat_target = beat_target[start:start + self.segment_frames]
            downbeat_target = downbeat_target[start:start + self.segment_frames]
        
        return mel, beat_target, downbeat_target
    
    def _load_annotations(self, ann_path):
        """Load beat annotation file"""
        beat_times = []
        downbeat_flags = []
        
        with open(ann_path, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 1:
                    beat_times.append(float(parts[0]))
                    # Check if it's a downbeat (beat 1)
                    if len(parts) >= 2:
                        downbeat_flags.append(parts[1] == '1')
                    else:
                        downbeat_flags.append(False)
        
        return np.array(beat_times), downbeat_flags


# ==============================================================================
# Training
# ==============================================================================

def train_epoch(model, dataloader, optimizer, device):
    model.train()
    total_loss = 0
    
    for mel, beat_target, downbeat_target in tqdm(dataloader, desc="Training"):
        mel = mel.to(device)
        beat_target = beat_target.to(device)
        downbeat_target = downbeat_target.to(device)
        
        optimizer.zero_grad()
        
        beat_pred, downbeat_pred = model(mel)
        
        # Binary cross entropy loss
        beat_loss = F.binary_cross_entropy(beat_pred, beat_target)
        downbeat_loss = F.binary_cross_entropy(downbeat_pred, downbeat_target)
        
        loss = beat_loss + 0.5 * downbeat_loss
        
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        
        total_loss += loss.item()
    
    return total_loss / len(dataloader)


def export_to_onnx(model, output_path, device='cpu'):
    model.eval()
    model = model.to(device)
    
    # Dynamic input shape: (batch, time, features)
    dummy_input = torch.randn(1, 100, 80).to(device)
    
    torch.onnx.export(
        model, dummy_input, output_path,
        input_names=['mel_spectrogram'],
        output_names=['beat_probs', 'downbeat_probs'],
        dynamic_axes={
            'mel_spectrogram': {0: 'batch', 1: 'time'},
            'beat_probs': {0: 'batch', 1: 'time'},
            'downbeat_probs': {0: 'batch', 1: 'time'}
        },
        opset_version=14
    )
    print(f"Exported to {output_path}")


def main():
    parser = argparse.ArgumentParser(description='Train beat detector')
    parser.add_argument('--audio_dir', type=str, required=True)
    parser.add_argument('--annotation_dir', type=str, required=True)
    parser.add_argument('--output_dir', type=str, default='./checkpoints')
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--model', type=str, default='lstm', choices=['lstm', 'tcn'])
    args = parser.parse_args()
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Create dataset and model
    dataset = BeatDataset(args.audio_dir, args.annotation_dir)
    train_loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)
    
    if args.model == 'lstm':
        model = BeatDetectorLSTM().to(device)
    else:
        model = TCNBeatDetector().to(device)
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs)
    
    best_loss = float('inf')
    
    for epoch in range(args.epochs):
        loss = train_epoch(model, train_loader, optimizer, device)
        scheduler.step()
        
        print(f"Epoch {epoch+1}/{args.epochs} - Loss: {loss:.6f}")
        
        if loss < best_loss:
            best_loss = loss
            torch.save(model.state_dict(), f"{args.output_dir}/beat_detector_best.pt")
    
    # Export
    model.load_state_dict(torch.load(f"{args.output_dir}/beat_detector_best.pt"))
    export_to_onnx(model, f"{args.output_dir}/beat_detector.onnx")


if __name__ == '__main__':
    main()



