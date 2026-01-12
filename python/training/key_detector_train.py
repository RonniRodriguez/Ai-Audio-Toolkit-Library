#!/usr/bin/env python3
"""
Key Detector Model Training Script

Trains an MLP classifier on chroma features for musical key detection.

Model Architecture:
- Input: Chroma features (12 bins) aggregated over time
- 3-layer MLP with dropout
- Output: 24 classes (12 major + 12 minor keys)

Datasets:
- GiantSteps Key Dataset (EDM with key annotations)
- McGill Billboard (pop/rock with key annotations)
- KeyFinder test set

Usage:
    python key_detector_train.py \
        --data_dir ./data/giantsteps-key \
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
import librosa


# Key name mappings
KEY_NAMES = [
    'C major', 'C# major', 'D major', 'D# major', 'E major', 'F major',
    'F# major', 'G major', 'G# major', 'A major', 'A# major', 'B major',
    'C minor', 'C# minor', 'D minor', 'D# minor', 'E minor', 'F minor',
    'F# minor', 'G minor', 'G# minor', 'A minor', 'A# minor', 'B minor'
]


# ==============================================================================
# Model Architecture
# ==============================================================================

class KeyDetectorMLP(nn.Module):
    """MLP classifier for key detection from chroma features"""
    
    def __init__(self, input_dim=12, hidden_dim=128, num_classes=24, dropout=0.3):
        super().__init__()
        
        self.model = nn.Sequential(
            # Input: mean and std of chroma over time
            nn.Linear(input_dim * 2, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            
            nn.Linear(hidden_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.BatchNorm1d(hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            
            nn.Linear(hidden_dim // 2, num_classes)
        )
    
    def forward(self, chroma):
        # chroma: (batch, 12, time)
        # Aggregate over time
        mean = chroma.mean(dim=2)  # (batch, 12)
        std = chroma.std(dim=2)    # (batch, 12)
        features = torch.cat([mean, std], dim=1)  # (batch, 24)
        
        return self.model(features)


class KeyDetectorCNN(nn.Module):
    """CNN classifier that processes chromagram directly"""
    
    def __init__(self, num_classes=24):
        super().__init__()
        
        self.conv = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=(12, 3), padding=(0, 1)),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            
            nn.Conv2d(32, 64, kernel_size=(1, 3), padding=(0, 1)),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1))
        )
        
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(32, num_classes)
        )
    
    def forward(self, chroma):
        # chroma: (batch, 12, time) -> (batch, 1, 12, time)
        x = chroma.unsqueeze(1)
        x = self.conv(x)
        return self.fc(x)


# ==============================================================================
# Dataset
# ==============================================================================

class KeyDataset(Dataset):
    """Dataset for key detection training"""
    
    def __init__(self, audio_dir, annotation_file, sample_rate=22050,
                 segment_length=30.0, hop_length=512):
        self.audio_dir = Path(audio_dir)
        self.sample_rate = sample_rate
        self.hop_length = hop_length
        self.segment_length = segment_length
        
        # Load annotations
        self.annotations = self._load_annotations(annotation_file)
        print(f"Loaded {len(self.annotations)} annotated files")
    
    def _load_annotations(self, ann_file):
        """Load key annotations from file"""
        annotations = []
        
        with open(ann_file, 'r') as f:
            for line in f:
                parts = line.strip().split('\t')
                if len(parts) >= 2:
                    filename, key = parts[0], parts[1]
                    key_idx = self._key_to_index(key)
                    if key_idx is not None:
                        audio_path = self.audio_dir / filename
                        if audio_path.exists():
                            annotations.append((audio_path, key_idx))
        
        return annotations
    
    def _key_to_index(self, key_str):
        """Convert key string to index (0-23)"""
        key_str = key_str.strip().lower()
        
        # Parse key string (e.g., "C major", "Am", "F#m")
        pitch_map = {
            'c': 0, 'c#': 1, 'db': 1, 'd': 2, 'd#': 3, 'eb': 3,
            'e': 4, 'f': 5, 'f#': 6, 'gb': 6, 'g': 7, 'g#': 8,
            'ab': 8, 'a': 9, 'a#': 10, 'bb': 10, 'b': 11
        }
        
        is_minor = 'min' in key_str or key_str.endswith('m')
        
        # Extract pitch
        for pitch_name, pitch_idx in sorted(pitch_map.items(), key=lambda x: -len(x[0])):
            if key_str.startswith(pitch_name):
                return pitch_idx + (12 if is_minor else 0)
        
        return None
    
    def __len__(self):
        return len(self.annotations)
    
    def __getitem__(self, idx):
        audio_path, key_idx = self.annotations[idx]
        
        # Load audio
        waveform, sr = torchaudio.load(audio_path)
        if sr != self.sample_rate:
            waveform = torchaudio.functional.resample(waveform, sr, self.sample_rate)
        
        if waveform.size(0) > 1:
            waveform = waveform.mean(dim=0)
        else:
            waveform = waveform.squeeze(0)
        
        # Random segment
        segment_samples = int(self.segment_length * self.sample_rate)
        if waveform.size(0) > segment_samples:
            start = np.random.randint(0, waveform.size(0) - segment_samples)
            waveform = waveform[start:start + segment_samples]
        
        # Compute chroma features
        chroma = librosa.feature.chroma_cqt(
            y=waveform.numpy(),
            sr=self.sample_rate,
            hop_length=self.hop_length,
            n_chroma=12
        )
        
        return torch.tensor(chroma, dtype=torch.float32), key_idx


# ==============================================================================
# Training
# ==============================================================================

def train_epoch(model, dataloader, optimizer, device):
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    
    for chroma, labels in tqdm(dataloader, desc="Training"):
        chroma = chroma.to(device)
        labels = labels.to(device)
        
        optimizer.zero_grad()
        
        logits = model(chroma)
        loss = F.cross_entropy(logits, labels)
        
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        _, predicted = logits.max(1)
        correct += (predicted == labels).sum().item()
        total += labels.size(0)
    
    return total_loss / len(dataloader), correct / total


def validate(model, dataloader, device):
    model.eval()
    correct = 0
    total = 0
    
    # Also track "correct within fifth" (harmonically related keys)
    correct_fifth = 0
    
    with torch.no_grad():
        for chroma, labels in dataloader:
            chroma = chroma.to(device)
            labels = labels.to(device)
            
            logits = model(chroma)
            _, predicted = logits.max(1)
            
            correct += (predicted == labels).sum().item()
            
            # Check if within circle of fifths
            for pred, label in zip(predicted, labels):
                if is_harmonically_related(pred.item(), label.item()):
                    correct_fifth += 1
            
            total += labels.size(0)
    
    return correct / total, correct_fifth / total


def is_harmonically_related(pred_key, true_key):
    """Check if keys are harmonically related (within 1 step on circle of fifths)"""
    if pred_key == true_key:
        return True
    
    # Same pitch class, different mode
    if abs(pred_key - true_key) == 12:
        return True
    
    # Circle of fifths neighbors (simplified)
    pred_pitch = pred_key % 12
    true_pitch = true_key % 12
    
    fifth_up = (true_pitch + 7) % 12
    fifth_down = (true_pitch - 7) % 12
    
    if pred_pitch in [fifth_up, fifth_down, true_pitch]:
        return True
    
    return False


def export_to_onnx(model, output_path, device='cpu'):
    model.eval()
    model = model.to(device)
    
    dummy_input = torch.randn(1, 12, 100).to(device)
    
    torch.onnx.export(
        model, dummy_input, output_path,
        input_names=['chroma'],
        output_names=['key_logits'],
        dynamic_axes={
            'chroma': {0: 'batch', 2: 'time'},
            'key_logits': {0: 'batch'}
        },
        opset_version=14
    )
    print(f"Exported to {output_path}")


def main():
    parser = argparse.ArgumentParser(description='Train key detector')
    parser.add_argument('--audio_dir', type=str, required=True)
    parser.add_argument('--annotation_file', type=str, required=True)
    parser.add_argument('--output_dir', type=str, default='./checkpoints')
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--model', type=str, default='mlp', choices=['mlp', 'cnn'])
    args = parser.parse_args()
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Create dataset
    dataset = KeyDataset(args.audio_dir, args.annotation_file)
    
    # Split
    train_size = int(0.9 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(dataset, [train_size, val_size])
    
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size)
    
    # Create model
    if args.model == 'mlp':
        model = KeyDetectorMLP().to(device)
    else:
        model = KeyDetectorCNN().to(device)
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs)
    
    best_acc = 0
    
    for epoch in range(args.epochs):
        train_loss, train_acc = train_epoch(model, train_loader, optimizer, device)
        val_acc, val_acc_fifth = validate(model, val_loader, device)
        scheduler.step()
        
        print(f"Epoch {epoch+1}/{args.epochs} - "
              f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2%}, "
              f"Val Acc: {val_acc:.2%}, Val Acc (5th): {val_acc_fifth:.2%}")
        
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), f"{args.output_dir}/key_detector_best.pt")
    
    # Export
    model.load_state_dict(torch.load(f"{args.output_dir}/key_detector_best.pt"))
    export_to_onnx(model, f"{args.output_dir}/key_detector.onnx")
    print(f"\nBest validation accuracy: {best_acc:.2%}")


if __name__ == '__main__':
    main()



