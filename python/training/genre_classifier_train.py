#!/usr/bin/env python3
"""
Music Genre Classification Training Script

Trains a CNN model to classify music into genres.
Uses mel-spectrograms as input features.

Genres: blues, classical, country, disco, hiphop, jazz, metal, pop, reggae, rock

Usage:
    python genre_classifier_train.py --data_dir ./datasets/gtzan/data --epochs 30
"""

import argparse
import os
import random
from pathlib import Path
from typing import Optional, Tuple, List

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import torchaudio
from tqdm import tqdm


# Genre labels
GENRES = ['blues', 'classical', 'country', 'disco', 'hiphop', 
          'jazz', 'metal', 'pop', 'reggae', 'rock']


class GenreClassifierCNN(nn.Module):
    """
    CNN for music genre classification from mel-spectrograms.
    """
    def __init__(self, num_classes: int = 10, n_mels: int = 128):
        super().__init__()
        
        # Conv blocks
        self.conv1 = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout(0.25),
        )
        
        self.conv2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout(0.25),
        )
        
        self.conv3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout(0.25),
        )
        
        self.conv4 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout(0.25),
        )
        
        # Global average pooling
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        
        # Classifier
        self.classifier = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, num_classes),
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, 1, n_mels, time)
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.conv4(x)
        
        x = self.global_pool(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        
        return x


class GTZANDataset(Dataset):
    """Dataset for GTZAN music genre classification."""
    
    def __init__(
        self,
        data_dir: str,
        sample_rate: int = 22050,
        duration: float = 3.0,
        n_mels: int = 128,
        augment: bool = False,
    ):
        self.data_dir = Path(data_dir)
        self.sample_rate = sample_rate
        self.duration = duration
        self.n_mels = n_mels
        self.augment = augment
        self.num_samples = int(sample_rate * duration)
        
        # Find all audio files
        self.files = []
        self.labels = []
        
        for genre_idx, genre in enumerate(GENRES):
            genre_dir = self.data_dir / genre
            if genre_dir.exists():
                for audio_file in genre_dir.glob("*.wav"):
                    self.files.append(audio_file)
                    self.labels.append(genre_idx)
        
        print(f"Found {len(self.files)} audio files across {len(GENRES)} genres")
        
        # Mel spectrogram transform
        self.mel_transform = torchaudio.transforms.MelSpectrogram(
            sample_rate=sample_rate,
            n_fft=2048,
            hop_length=512,
            n_mels=n_mels,
        )
        
    def __len__(self):
        return len(self.files) * 3  # Multiple segments per file
    
    def __getitem__(self, idx):
        file_idx = idx // 3
        segment_idx = idx % 3
        
        audio_path = self.files[file_idx]
        label = self.labels[file_idx]
        
        try:
            # Load audio
            waveform, sr = torchaudio.load(str(audio_path))
            
            # Convert to mono
            if waveform.shape[0] > 1:
                waveform = waveform.mean(dim=0, keepdim=True)
            
            # Resample if needed
            if sr != self.sample_rate:
                resampler = torchaudio.transforms.Resample(sr, self.sample_rate)
                waveform = resampler(waveform)
            
            # Get segment
            total_samples = waveform.shape[1]
            if total_samples >= self.num_samples:
                # Get different segments based on segment_idx
                max_start = total_samples - self.num_samples
                if segment_idx == 0:
                    start = 0
                elif segment_idx == 1:
                    start = max_start // 2
                else:
                    start = max_start
                waveform = waveform[:, start:start + self.num_samples]
            else:
                # Pad if too short
                waveform = F.pad(waveform, (0, self.num_samples - total_samples))
            
            # Data augmentation
            if self.augment:
                # Random gain
                if random.random() < 0.5:
                    gain = random.uniform(0.8, 1.2)
                    waveform = waveform * gain
                
                # Add noise
                if random.random() < 0.3:
                    noise = torch.randn_like(waveform) * 0.005
                    waveform = waveform + noise
            
            # Compute mel spectrogram
            mel_spec = self.mel_transform(waveform)
            
            # Convert to dB
            mel_spec = torchaudio.transforms.AmplitudeToDB()(mel_spec)
            
            # Normalize
            mel_spec = (mel_spec - mel_spec.mean()) / (mel_spec.std() + 1e-8)
            
            return mel_spec, label
            
        except Exception as e:
            # Return zeros on error
            mel_spec = torch.zeros(1, self.n_mels, 130)
            return mel_spec, label


def train_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
) -> Tuple[float, float]:
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0
    
    pbar = tqdm(dataloader, desc="Training")
    for mel_spec, labels in pbar:
        mel_spec = mel_spec.to(device)
        labels = labels.to(device)
        
        optimizer.zero_grad()
        
        outputs = model(mel_spec)
        loss = criterion(outputs, labels)
        
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()
        
        acc = 100.0 * correct / total
        pbar.set_postfix(loss=f"{loss.item():.4f}", acc=f"{acc:.1f}%")
    
    return total_loss / len(dataloader), 100.0 * correct / total


def validate(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Tuple[float, float]:
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for mel_spec, labels in tqdm(dataloader, desc="Validating"):
            mel_spec = mel_spec.to(device)
            labels = labels.to(device)
            
            outputs = model(mel_spec)
            loss = criterion(outputs, labels)
            
            total_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
    
    return total_loss / len(dataloader), 100.0 * correct / total


def export_onnx(model: nn.Module, output_path: str, device: torch.device):
    """Export model to ONNX format."""
    model.eval()
    
    # Dummy input: (batch, channels, n_mels, time)
    dummy_input = torch.randn(1, 1, 128, 130).to(device)
    
    torch.onnx.export(
        model,
        dummy_input,
        output_path,
        input_names=['mel_spectrogram'],
        output_names=['genre_logits'],
        dynamic_axes={
            'mel_spectrogram': {0: 'batch', 3: 'time'},
            'genre_logits': {0: 'batch'},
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
    
    # Print genre labels
    print(f"Genre labels: {GENRES}")


def main():
    parser = argparse.ArgumentParser(description="Train Music Genre Classifier")
    parser.add_argument('--data_dir', type=str, required=True, help='Path to GTZAN data')
    parser.add_argument('--epochs', type=int, default=30, help='Number of epochs')
    parser.add_argument('--batch_size', type=int, default=32, help='Batch size')
    parser.add_argument('--lr', type=float, default=1e-3, help='Learning rate')
    parser.add_argument('--num_workers', type=int, default=0, help='DataLoader workers')
    parser.add_argument('--output_dir', type=str, default='checkpoints/genre', help='Output directory')
    parser.add_argument('--export_onnx', action='store_true', help='Export to ONNX after training')
    args = parser.parse_args()
    
    # Setup
    device = torch.device('mps' if torch.backends.mps.is_available() else 
                          'cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Create datasets
    full_dataset = GTZANDataset(args.data_dir, augment=True)
    
    # Split 80/20
    train_size = int(0.8 * len(full_dataset))
    val_size = len(full_dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(
        full_dataset, [train_size, val_size]
    )
    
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
    
    # Create model
    model = GenreClassifierCNN(num_classes=len(GENRES)).to(device)
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs)
    
    best_val_acc = 0.0
    
    # Training loop
    for epoch in range(1, args.epochs + 1):
        print(f"\nEpoch {epoch}/{args.epochs}")
        
        train_loss, train_acc = train_epoch(model, train_loader, optimizer, criterion, device)
        val_loss, val_acc = validate(model, val_loader, criterion, device)
        
        scheduler.step()
        
        print(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.1f}%")
        print(f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.1f}%")
        
        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), output_dir / 'best_model.pt')
            print(f"Saved best model (val_acc={val_acc:.1f}%)")
    
    print("\n" + "="*60)
    print("Training complete!")
    print(f"Best validation accuracy: {best_val_acc:.1f}%")
    print("="*60)
    
    # Export ONNX
    if args.export_onnx:
        model.load_state_dict(torch.load(output_dir / 'best_model.pt', weights_only=True))
        export_onnx(model, str(output_dir / 'genre_classifier.onnx'), device)


if __name__ == '__main__':
    main()

