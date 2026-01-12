#!/usr/bin/env python3
"""
Voice Activity Detection (VAD) Model Training Script

Trains a neural network to detect speech vs non-speech in audio.

Model Architecture:
- Lightweight CNN with temporal context
- Binary classification (speech/non-speech)
- Optimized for real-time inference

Training:
- Input: Audio mel spectrogram frames
- Target: Binary label (speech=1, non-speech=0)
- Loss: Binary cross-entropy

Usage:
    python vad_train.py \
        --data_dir ./datasets/vad \
        --epochs 20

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
from tqdm import tqdm


# ============================================================================
# Model Architecture
# ============================================================================

class VADModel(nn.Module):
    """
    Lightweight Voice Activity Detection model.
    
    Uses a small CNN with temporal context for real-time inference.
    """
    def __init__(self, n_mels: int = 40, hidden_dim: int = 64, context_frames: int = 21):
        super().__init__()
        self.n_mels = n_mels
        self.context_frames = context_frames
        
        # CNN encoder
        self.conv1 = nn.Conv2d(1, 32, kernel_size=(3, 3), padding=(1, 1))
        self.bn1 = nn.BatchNorm2d(32)
        self.pool1 = nn.MaxPool2d(kernel_size=(2, 1))
        
        self.conv2 = nn.Conv2d(32, 64, kernel_size=(3, 3), padding=(1, 1))
        self.bn2 = nn.BatchNorm2d(64)
        self.pool2 = nn.MaxPool2d(kernel_size=(2, 1))
        
        self.conv3 = nn.Conv2d(64, 64, kernel_size=(3, 3), padding=(1, 1))
        self.bn3 = nn.BatchNorm2d(64)
        self.pool3 = nn.MaxPool2d(kernel_size=(2, 1))
        
        # Calculate flattened size
        self.flat_size = 64 * (n_mels // 8) * context_frames
        
        # Classifier
        self.fc1 = nn.Linear(self.flat_size, hidden_dim)
        self.dropout = nn.Dropout(0.3)
        self.fc2 = nn.Linear(hidden_dim, 1)
        
    def forward(self, x):
        """
        Args:
            x: (batch, n_mels, context_frames) mel spectrogram
        Returns:
            (batch, 1) speech probability
        """
        # Add channel dimension
        x = x.unsqueeze(1)  # (batch, 1, n_mels, context_frames)
        
        # CNN layers
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.pool1(x)
        
        x = F.relu(self.bn2(self.conv2(x)))
        x = self.pool2(x)
        
        x = F.relu(self.bn3(self.conv3(x)))
        x = self.pool3(x)
        
        # Flatten and classify
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = torch.sigmoid(self.fc2(x))
        
        return x


# ============================================================================
# Dataset
# ============================================================================

class VADDataset(Dataset):
    """
    Dataset for VAD training.
    
    Expects directories with speech and non-speech audio files.
    """
    def __init__(
        self,
        speech_dir: str,
        noise_dir: str,
        sample_rate: int = 16000,
        n_mels: int = 40,
        context_frames: int = 21,
        hop_length: int = 160,
        n_fft: int = 400,
        samples_per_file: int = 50,
        max_files: int = None,
    ):
        self.sample_rate = sample_rate
        self.n_mels = n_mels
        self.context_frames = context_frames
        self.hop_length = hop_length
        self.n_fft = n_fft
        self.samples_per_file = samples_per_file
        
        # Mel spectrogram transform
        self.mel_transform = torchaudio.transforms.MelSpectrogram(
            sample_rate=sample_rate,
            n_fft=n_fft,
            hop_length=hop_length,
            n_mels=n_mels,
        )
        
        # Collect files
        self.speech_files = list(Path(speech_dir).rglob("*.wav")) + \
                           list(Path(speech_dir).rglob("*.flac")) + \
                           list(Path(speech_dir).rglob("*.mp3"))
        self.noise_files = list(Path(noise_dir).rglob("*.wav")) + \
                          list(Path(noise_dir).rglob("*.flac")) + \
                          list(Path(noise_dir).rglob("*.mp3"))
        
        if max_files:
            self.speech_files = self.speech_files[:max_files]
            self.noise_files = self.noise_files[:max_files]
        
        print(f"Found {len(self.speech_files)} speech files, {len(self.noise_files)} noise files")
        
        # Pre-compute samples
        self.samples = []
        self._prepare_samples()
        
    def _prepare_samples(self):
        """Pre-compute frame samples from audio files."""
        # Speech samples (label=1)
        for audio_path in tqdm(self.speech_files, desc="Processing speech"):
            try:
                waveform, sr = torchaudio.load(audio_path)
                if sr != self.sample_rate:
                    waveform = torchaudio.functional.resample(waveform, sr, self.sample_rate)
                waveform = waveform.mean(dim=0, keepdim=True)  # mono
                
                # Compute mel spectrogram
                mel = self.mel_transform(waveform)  # (1, n_mels, time)
                mel = torch.log(mel + 1e-9)
                mel = mel.squeeze(0)  # (n_mels, time)
                
                # Extract random frames with context
                n_frames = mel.shape[1]
                half_ctx = self.context_frames // 2
                
                if n_frames > self.context_frames:
                    for _ in range(min(self.samples_per_file, n_frames - self.context_frames)):
                        center = random.randint(half_ctx, n_frames - half_ctx - 1)
                        frame = mel[:, center - half_ctx:center + half_ctx + 1]
                        self.samples.append((frame, 1.0))
            except Exception as e:
                continue
        
        # Noise samples (label=0)
        for audio_path in tqdm(self.noise_files, desc="Processing noise"):
            try:
                waveform, sr = torchaudio.load(audio_path)
                if sr != self.sample_rate:
                    waveform = torchaudio.functional.resample(waveform, sr, self.sample_rate)
                waveform = waveform.mean(dim=0, keepdim=True)  # mono
                
                # Compute mel spectrogram
                mel = self.mel_transform(waveform)
                mel = torch.log(mel + 1e-9)
                mel = mel.squeeze(0)
                
                # Extract random frames
                n_frames = mel.shape[1]
                half_ctx = self.context_frames // 2
                
                if n_frames > self.context_frames:
                    for _ in range(min(self.samples_per_file, n_frames - self.context_frames)):
                        center = random.randint(half_ctx, n_frames - half_ctx - 1)
                        frame = mel[:, center - half_ctx:center + half_ctx + 1]
                        self.samples.append((frame, 0.0))
            except Exception as e:
                continue
        
        # Shuffle
        random.shuffle(self.samples)
        print(f"Total samples: {len(self.samples)}")
        
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        frame, label = self.samples[idx]
        return frame, torch.tensor([label], dtype=torch.float32)


# ============================================================================
# Training Functions
# ============================================================================

def train_epoch(model, dataloader, criterion, optimizer, device):
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    
    pbar = tqdm(dataloader, desc="Training")
    for batch_idx, (frames, labels) in enumerate(pbar):
        frames = frames.to(device)
        labels = labels.to(device)
        
        optimizer.zero_grad()
        outputs = model(frames)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        
        # Accuracy
        predicted = (outputs > 0.5).float()
        correct += (predicted == labels).sum().item()
        total += labels.size(0)
        
        pbar.set_postfix({
            'loss': f'{loss.item():.4f}',
            'acc': f'{100 * correct / total:.1f}%'
        })
    
    return total_loss / len(dataloader), correct / total


def validate(model, dataloader, criterion, device):
    model.eval()
    total_loss = 0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for frames, labels in tqdm(dataloader, desc="Validating"):
            frames = frames.to(device)
            labels = labels.to(device)
            
            outputs = model(frames)
            loss = criterion(outputs, labels)
            
            total_loss += loss.item()
            
            predicted = (outputs > 0.5).float()
            correct += (predicted == labels).sum().item()
            total += labels.size(0)
    
    return total_loss / len(dataloader), correct / total


def export_to_onnx(model, output_path, device='cpu'):
    """Export model to ONNX format."""
    model.eval()
    model.to(device)
    
    # Dummy input
    dummy_input = torch.randn(1, 40, 21).to(device)  # (batch, n_mels, context_frames)
    
    torch.onnx.export(
        model,
        dummy_input,
        output_path,
        input_names=['mel_frames'],
        output_names=['speech_probability'],
        dynamic_axes={
            'mel_frames': {0: 'batch_size'},
            'speech_probability': {0: 'batch_size'}
        },
        opset_version=14,
        dynamo=False,
    )
    
    # Validate
    import onnx
    onnx_model = onnx.load(output_path)
    onnx.checker.check_model(onnx_model)
    print(f"Exported model to {output_path}")
    print("ONNX model validation passed!")


# ============================================================================
# Main
# ============================================================================

def main():
    parser = argparse.ArgumentParser(description="Train VAD model")
    parser.add_argument('--speech_dir', type=str, required=True, help='Directory with speech audio')
    parser.add_argument('--noise_dir', type=str, required=True, help='Directory with noise/non-speech audio')
    parser.add_argument('--val_speech_dir', type=str, default=None, help='Validation speech directory')
    parser.add_argument('--val_noise_dir', type=str, default=None, help='Validation noise directory')
    parser.add_argument('--epochs', type=int, default=20, help='Number of epochs')
    parser.add_argument('--batch_size', type=int, default=64, help='Batch size')
    parser.add_argument('--lr', type=float, default=1e-3, help='Learning rate')
    parser.add_argument('--num_workers', type=int, default=4, help='DataLoader workers')
    parser.add_argument('--output_dir', type=str, default='checkpoints/vad', help='Output directory')
    parser.add_argument('--export_onnx', action='store_true', help='Export to ONNX after training')
    parser.add_argument('--max_files', type=int, default=500, help='Max files per class')
    args = parser.parse_args()
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Device
    if torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    print(f"Using device: {device}")
    
    # Create datasets
    print("\nPreparing training dataset...")
    train_dataset = VADDataset(
        speech_dir=args.speech_dir,
        noise_dir=args.noise_dir,
        max_files=args.max_files,
        samples_per_file=30,
    )
    
    if args.val_speech_dir and args.val_noise_dir:
        print("\nPreparing validation dataset...")
        val_dataset = VADDataset(
            speech_dir=args.val_speech_dir,
            noise_dir=args.val_noise_dir,
            max_files=args.max_files // 5,
            samples_per_file=20,
        )
    else:
        # Split train dataset
        train_size = int(0.9 * len(train_dataset))
        val_size = len(train_dataset) - train_size
        train_dataset, val_dataset = torch.utils.data.random_split(
            train_dataset, [train_size, val_size]
        )
    
    # DataLoaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
    )
    
    # Model
    model = VADModel(n_mels=40, hidden_dim=64, context_frames=21)
    model.to(device)
    print(f"\nModel parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Training setup
    criterion = nn.BCELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', factor=0.5, patience=3
    )
    
    # Training loop
    best_acc = 0
    for epoch in range(1, args.epochs + 1):
        print(f"\nEpoch {epoch}/{args.epochs}")
        
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc = validate(model, val_loader, criterion, device)
        
        scheduler.step(val_acc)
        
        print(f"Train Loss: {train_loss:.4f}, Train Acc: {100*train_acc:.1f}%")
        print(f"Val Loss: {val_loss:.4f}, Val Acc: {100*val_acc:.1f}%")
        
        # Save best model
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save({
                'epoch': epoch,
                'model': model.state_dict(),
                'optimizer': optimizer.state_dict(),
                'val_acc': val_acc,
                'val_loss': val_loss,
            }, os.path.join(args.output_dir, 'best.pt'))
            print(f"  ★ New best model saved (val_acc: {100*val_acc:.1f}%)")
    
    print(f"\n{'='*60}")
    print(f"Training complete!")
    print(f"Best validation accuracy: {100*best_acc:.1f}%")
    print(f"{'='*60}")
    
    # Export to ONNX
    if args.export_onnx:
        # Load best model
        checkpoint = torch.load(os.path.join(args.output_dir, 'best.pt'), map_location='cpu')
        model.load_state_dict(checkpoint['model'])
        export_to_onnx(model, os.path.join(args.output_dir, 'vad.onnx'), device='cpu')


if __name__ == '__main__':
    main()

