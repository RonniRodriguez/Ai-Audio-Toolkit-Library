#!/usr/bin/env python3
"""
Emotion Recognition Model Training Script

Trains a neural network to classify emotions from speech audio.

Emotions: neutral, calm, happy, sad, angry, fearful, disgust, surprised

Model Architecture:
- CNN encoder with attention pooling
- Operates on mel spectrograms
- Multi-class classification

Training:
- Input: Audio mel spectrogram
- Target: Emotion label
- Loss: Cross-entropy

Usage:
    python emotion_recognition_train.py \
        --data_dir ./datasets/ravdess \
        --epochs 30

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

# Emotion labels for RAVDESS dataset
EMOTIONS = {
    '01': 'neutral',
    '02': 'calm', 
    '03': 'happy',
    '04': 'sad',
    '05': 'angry',
    '06': 'fearful',
    '07': 'disgust',
    '08': 'surprised'
}

EMOTION_TO_IDX = {v: i for i, v in enumerate(EMOTIONS.values())}
IDX_TO_EMOTION = {i: v for i, v in enumerate(EMOTIONS.values())}
NUM_EMOTIONS = len(EMOTIONS)


class EmotionDataset(Dataset):
    """Dataset for emotion recognition from audio files."""
    
    def __init__(self, audio_dir, sample_rate=16000, duration=3.0, n_mels=80, augment=False):
        self.audio_dir = Path(audio_dir)
        self.sample_rate = sample_rate
        self.duration = duration
        self.n_mels = n_mels
        self.augment = augment
        self.target_length = int(sample_rate * duration)
        
        # Mel spectrogram transform
        self.mel_transform = torchaudio.transforms.MelSpectrogram(
            sample_rate=sample_rate,
            n_fft=1024,
            hop_length=256,
            n_mels=n_mels
        )
        
        # Find all audio files and parse labels
        self.samples = []
        self._load_samples()
        
    def _load_samples(self):
        """Load samples from RAVDESS format or generic format."""
        audio_extensions = {'.wav', '.mp3', '.flac', '.ogg'}
        
        for audio_file in self.audio_dir.rglob('*'):
            if audio_file.suffix.lower() not in audio_extensions:
                continue
                
            # Try to parse RAVDESS filename format: XX-XX-XX-XX-XX-XX-XX.wav
            # Third field (index 2) is emotion
            filename = audio_file.stem
            parts = filename.split('-')
            
            if len(parts) >= 3:
                emotion_code = parts[2]
                if emotion_code in EMOTIONS:
                    emotion = EMOTIONS[emotion_code]
                    self.samples.append((audio_file, EMOTION_TO_IDX[emotion]))
                    continue
            
            # Try folder-based labels
            parent_name = audio_file.parent.name.lower()
            for emotion in EMOTION_TO_IDX:
                if emotion in parent_name:
                    self.samples.append((audio_file, EMOTION_TO_IDX[emotion]))
                    break
        
        print(f"Loaded {len(self.samples)} samples")
        
        # Print class distribution
        class_counts = {}
        for _, label in self.samples:
            emotion = IDX_TO_EMOTION[label]
            class_counts[emotion] = class_counts.get(emotion, 0) + 1
        print("Class distribution:", class_counts)
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        audio_path, label = self.samples[idx]
        
        # Load audio
        try:
            waveform, sr = torchaudio.load(audio_path)
        except Exception as e:
            print(f"Error loading {audio_path}: {e}")
            # Return a random other sample
            return self.__getitem__(random.randint(0, len(self) - 1))
        
        # Convert to mono
        if waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)
        
        # Resample if needed
        if sr != self.sample_rate:
            resampler = torchaudio.transforms.Resample(sr, self.sample_rate)
            waveform = resampler(waveform)
        
        # Pad or trim to target length
        if waveform.shape[1] < self.target_length:
            padding = self.target_length - waveform.shape[1]
            waveform = F.pad(waveform, (0, padding))
        else:
            # Random crop during training, center crop during eval
            if self.augment:
                start = random.randint(0, waveform.shape[1] - self.target_length)
            else:
                start = (waveform.shape[1] - self.target_length) // 2
            waveform = waveform[:, start:start + self.target_length]
        
        # Data augmentation
        if self.augment:
            # Random gain
            gain = random.uniform(0.8, 1.2)
            waveform = waveform * gain
            
            # Random noise
            if random.random() < 0.3:
                noise = torch.randn_like(waveform) * 0.005
                waveform = waveform + noise
        
        # Compute mel spectrogram
        mel = self.mel_transform(waveform)
        
        # Log scale
        mel = torch.log(mel + 1e-9)
        
        # Normalize
        mel = (mel - mel.mean()) / (mel.std() + 1e-9)
        
        return mel.squeeze(0), label


class ConvBlock(nn.Module):
    """Convolutional block with batch norm and residual connection."""
    
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1):
        super().__init__()
        padding = kernel_size // 2
        
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size, 1, padding)
        self.bn2 = nn.BatchNorm2d(out_channels)
        
        self.shortcut = nn.Identity()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride),
                nn.BatchNorm2d(out_channels)
            )
    
    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = out + self.shortcut(x)
        return F.relu(out)


class AttentionPooling(nn.Module):
    """Attention-based pooling over time dimension."""
    
    def __init__(self, dim):
        super().__init__()
        self.attention = nn.Sequential(
            nn.Linear(dim, dim // 4),
            nn.Tanh(),
            nn.Linear(dim // 4, 1)
        )
    
    def forward(self, x):
        # x: (batch, time, features)
        weights = self.attention(x)  # (batch, time, 1)
        weights = F.softmax(weights, dim=1)
        return (x * weights).sum(dim=1)  # (batch, features)


class EmotionRecognizer(nn.Module):
    """CNN-based emotion recognition model."""
    
    def __init__(self, n_mels=80, num_classes=8, hidden_dim=128, dropout=0.3):
        super().__init__()
        
        self.n_mels = n_mels
        self.num_classes = num_classes
        
        # CNN encoder
        self.encoder = nn.Sequential(
            ConvBlock(1, 32, stride=2),    # /2
            ConvBlock(32, 64, stride=2),   # /4
            ConvBlock(64, 128, stride=2),  # /8
            ConvBlock(128, hidden_dim, stride=2),  # /16
        )
        
        # Attention pooling
        self.attention_pool = AttentionPooling(hidden_dim)
        
        # Classifier
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes)
        )
    
    def forward(self, x):
        # x: (batch, n_mels, time)
        
        # Add channel dimension
        if x.dim() == 3:
            x = x.unsqueeze(1)  # (batch, 1, n_mels, time)
        
        # CNN encoding
        features = self.encoder(x)  # (batch, hidden_dim, h, w)
        
        # Global average pool over frequency, keep time
        features = features.mean(dim=2)  # (batch, hidden_dim, time)
        features = features.permute(0, 2, 1)  # (batch, time, hidden_dim)
        
        # Attention pooling over time
        pooled = self.attention_pool(features)  # (batch, hidden_dim)
        
        # Classification
        logits = self.classifier(pooled)  # (batch, num_classes)
        
        return logits
    
    def predict(self, x):
        """Get predicted emotion."""
        logits = self.forward(x)
        probs = F.softmax(logits, dim=-1)
        return probs


def train_epoch(model, dataloader, optimizer, criterion, device, scaler=None):
    """Train for one epoch."""
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    
    pbar = tqdm(dataloader, desc="Training")
    for mel, labels in pbar:
        mel = mel.to(device)
        labels = labels.to(device)
        
        optimizer.zero_grad()
        
        if scaler is not None:
            with torch.cuda.amp.autocast():
                logits = model(mel)
                loss = criterion(logits, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            logits = model(mel)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
        
        total_loss += loss.item()
        
        # Accuracy
        preds = logits.argmax(dim=-1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)
        
        pbar.set_postfix(loss=f"{loss.item():.4f}", acc=f"{100*correct/total:.1f}%")
    
    return total_loss / len(dataloader), correct / total


def validate(model, dataloader, criterion, device):
    """Validate the model."""
    model.eval()
    total_loss = 0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for mel, labels in tqdm(dataloader, desc="Validating"):
            mel = mel.to(device)
            labels = labels.to(device)
            
            logits = model(mel)
            loss = criterion(logits, labels)
            
            total_loss += loss.item()
            
            preds = logits.argmax(dim=-1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
    
    return total_loss / len(dataloader), correct / total


def export_to_onnx(model, output_path, input_shape=(1, 80, 188), device='cpu'):
    """Export model to ONNX format."""
    model.eval()
    model.to(device)
    
    dummy_input = torch.randn(input_shape[0], input_shape[1], input_shape[2]).to(device)
    
    torch.onnx.export(
        model,
        dummy_input,
        output_path,
        input_names=['mel_spectrogram'],
        output_names=['emotion_logits'],
        dynamic_axes={
            'mel_spectrogram': {0: 'batch_size', 2: 'time'},
            'emotion_logits': {0: 'batch_size'}
        },
        opset_version=14,
        dynamo=False
    )
    
    print(f"Exported model to {output_path}")
    
    # Validate
    import onnx
    onnx_model = onnx.load(output_path)
    onnx.checker.check_model(onnx_model)
    print("ONNX model validation passed!")


def main():
    parser = argparse.ArgumentParser(description="Train emotion recognition model")
    parser.add_argument('--data_dir', type=str, required=True, help='Path to audio data')
    parser.add_argument('--val_data_dir', type=str, default=None, help='Path to validation data')
    parser.add_argument('--output_dir', type=str, default='checkpoints/emotion', help='Output directory')
    parser.add_argument('--epochs', type=int, default=30, help='Number of epochs')
    parser.add_argument('--batch_size', type=int, default=32, help='Batch size')
    parser.add_argument('--lr', type=float, default=1e-3, help='Learning rate')
    parser.add_argument('--num_workers', type=int, default=4, help='DataLoader workers')
    parser.add_argument('--hidden_dim', type=int, default=128, help='Hidden dimension')
    parser.add_argument('--dropout', type=float, default=0.3, help='Dropout rate')
    parser.add_argument('--export_onnx', action='store_true', help='Export to ONNX after training')
    args = parser.parse_args()
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Device
    if torch.cuda.is_available():
        device = torch.device('cuda')
        print("Using CUDA")
    elif torch.backends.mps.is_available():
        device = torch.device('mps')
        print("Using MPS (Apple Silicon)")
    else:
        device = torch.device('cpu')
        print("Using CPU")
    
    # Create datasets
    train_dataset = EmotionDataset(args.data_dir, augment=True)
    
    if args.val_data_dir:
        val_dataset = EmotionDataset(args.val_data_dir, augment=False)
    else:
        # Split train into train/val
        train_size = int(0.8 * len(train_dataset))
        val_size = len(train_dataset) - train_size
        train_dataset, val_dataset = torch.utils.data.random_split(
            train_dataset, [train_size, val_size]
        )
        # Disable augmentation for val
        val_dataset.dataset.augment = False
    
    print(f"Train samples: {len(train_dataset)}, Val samples: {len(val_dataset)}")
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=False
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=False
    )
    
    # Create model
    model = EmotionRecognizer(
        n_mels=80,
        num_classes=NUM_EMOTIONS,
        hidden_dim=args.hidden_dim,
        dropout=args.dropout
    ).to(device)
    
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Loss and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs)
    
    # Mixed precision for CUDA
    scaler = torch.cuda.amp.GradScaler() if device.type == 'cuda' else None
    
    # Training loop
    best_val_acc = 0
    
    for epoch in range(args.epochs):
        print(f"\nEpoch {epoch + 1}/{args.epochs}")
        
        train_loss, train_acc = train_epoch(model, train_loader, optimizer, criterion, device, scaler)
        val_loss, val_acc = validate(model, val_loader, criterion, device)
        
        scheduler.step()
        
        print(f"Train Loss: {train_loss:.4f}, Train Acc: {100*train_acc:.1f}%")
        print(f"Val Loss: {val_loss:.4f}, Val Acc: {100*val_acc:.1f}%")
        
        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save({
                'epoch': epoch + 1,
                'model': model.state_dict(),
                'optimizer': optimizer.state_dict(),
                'val_acc': val_acc,
                'val_loss': val_loss
            }, os.path.join(args.output_dir, 'best.pt'))
            print(f"  ★ New best model saved (val_acc: {100*val_acc:.1f}%)")
    
    print(f"\n{'='*60}")
    print(f"Training complete!")
    print(f"Best validation accuracy: {100*best_val_acc:.1f}%")
    print(f"{'='*60}")
    
    # Export to ONNX
    if args.export_onnx:
        # Load best model
        checkpoint = torch.load(os.path.join(args.output_dir, 'best.pt'), map_location='cpu')
        model.load_state_dict(checkpoint['model'])
        model.to('cpu')
        
        onnx_path = os.path.join(args.output_dir, 'emotion_recognizer.onnx')
        export_to_onnx(model, onnx_path, input_shape=(1, 80, 188), device='cpu')


if __name__ == '__main__':
    main()

