#!/usr/bin/env python3
"""
Audio Classifier Model Training Script

Trains CNN-based classifiers for various audio classification tasks:
- Speech vs Music discrimination
- Emotion recognition
- Instrument classification
- Sound event detection

Model Architecture:
- Input: Mel spectrogram
- VGG-style CNN or EfficientNet-style
- Global average pooling
- Fully connected classifier

Datasets:
- Speech/Music: GTZAN, MusicSpeech
- Emotion: RAVDESS, SAVEE, CREMA-D
- Instrument: NSynth, MedleyDB
- Sound Events: ESC-50, UrbanSound8K, AudioSet

Usage:
    python audio_classifier_train.py \
        --task speech_music \
        --data_dir ./data/gtzan \
        --epochs 50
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


# Task configurations
TASK_CONFIGS = {
    'speech_music': {
        'num_classes': 2,
        'class_names': ['speech', 'music']
    },
    'emotion': {
        'num_classes': 7,
        'class_names': ['neutral', 'happy', 'sad', 'angry', 'fearful', 'disgusted', 'surprised']
    },
    'instrument': {
        'num_classes': 11,
        'class_names': ['bass', 'brass', 'flute', 'guitar', 'keyboard', 'mallet', 
                       'organ', 'reed', 'string', 'synth_lead', 'vocal']
    },
    'sound_event': {
        'num_classes': 50,  # ESC-50 classes
        'class_names': None  # Loaded from dataset
    }
}


# ==============================================================================
# Model Architecture
# ==============================================================================

class AudioClassifierCNN(nn.Module):
    """VGG-style CNN for audio classification"""
    
    def __init__(self, num_classes=2, input_channels=1):
        super().__init__()
        
        self.features = nn.Sequential(
            # Block 1
            nn.Conv2d(input_channels, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout(0.2),
            
            # Block 2
            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.Conv2d(128, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout(0.2),
            
            # Block 3
            nn.Conv2d(128, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.Conv2d(256, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout(0.3),
            
            # Block 4
            nn.Conv2d(256, 512, 3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1))
        )
        
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes)
        )
    
    def forward(self, x):
        # x: (batch, 1, n_mels, time)
        x = self.features(x)
        return self.classifier(x)


class AudioClassifierEfficient(nn.Module):
    """Efficient CNN with depthwise separable convolutions"""
    
    def __init__(self, num_classes=2, input_channels=1):
        super().__init__()
        
        def depthwise_sep_conv(in_ch, out_ch, stride=1):
            return nn.Sequential(
                nn.Conv2d(in_ch, in_ch, 3, stride, 1, groups=in_ch),
                nn.BatchNorm2d(in_ch),
                nn.ReLU6(),
                nn.Conv2d(in_ch, out_ch, 1),
                nn.BatchNorm2d(out_ch),
                nn.ReLU6()
            )
        
        self.features = nn.Sequential(
            nn.Conv2d(input_channels, 32, 3, 2, 1),
            nn.BatchNorm2d(32),
            nn.ReLU6(),
            
            depthwise_sep_conv(32, 64),
            depthwise_sep_conv(64, 128, stride=2),
            depthwise_sep_conv(128, 128),
            depthwise_sep_conv(128, 256, stride=2),
            depthwise_sep_conv(256, 256),
            depthwise_sep_conv(256, 512, stride=2),
            
            nn.AdaptiveAvgPool2d((1, 1))
        )
        
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.2),
            nn.Linear(512, num_classes)
        )
    
    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)


# ==============================================================================
# Dataset
# ==============================================================================

class AudioClassificationDataset(Dataset):
    """Generic dataset for audio classification"""
    
    def __init__(self, root_dir, sample_rate=16000, duration=3.0, 
                 n_mels=80, n_fft=512, hop_length=160, augment=True):
        self.root_dir = Path(root_dir)
        self.sample_rate = sample_rate
        self.duration_samples = int(duration * sample_rate)
        self.augment = augment
        
        # Find all audio files organized in class folders
        self.samples = []
        self.classes = sorted([d.name for d in self.root_dir.iterdir() if d.is_dir()])
        self.class_to_idx = {cls: i for i, cls in enumerate(self.classes)}
        
        for class_name in self.classes:
            class_dir = self.root_dir / class_name
            for audio_file in class_dir.glob("*.wav"):
                self.samples.append((audio_file, self.class_to_idx[class_name]))
            for audio_file in class_dir.glob("*.mp3"):
                self.samples.append((audio_file, self.class_to_idx[class_name]))
        
        print(f"Found {len(self.samples)} samples in {len(self.classes)} classes")
        print(f"Classes: {self.classes}")
        
        self.mel_transform = torchaudio.transforms.MelSpectrogram(
            sample_rate=sample_rate,
            n_fft=n_fft,
            hop_length=hop_length,
            n_mels=n_mels
        )
        
        self.time_stretch = torchaudio.transforms.TimeStretch(hop_length=hop_length, n_freq=n_fft//2+1)
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        audio_path, label = self.samples[idx]
        
        # Load audio
        waveform, sr = torchaudio.load(audio_path)
        
        # Resample if needed
        if sr != self.sample_rate:
            waveform = torchaudio.functional.resample(waveform, sr, self.sample_rate)
        
        # Convert to mono
        if waveform.size(0) > 1:
            waveform = waveform.mean(dim=0, keepdim=True)
        
        # Pad or trim to fixed duration
        if waveform.size(1) < self.duration_samples:
            padding = self.duration_samples - waveform.size(1)
            waveform = F.pad(waveform, (0, padding))
        elif waveform.size(1) > self.duration_samples:
            start = np.random.randint(0, waveform.size(1) - self.duration_samples)
            waveform = waveform[:, start:start + self.duration_samples]
        
        # Data augmentation
        if self.augment:
            # Random gain
            gain = 10 ** (np.random.uniform(-6, 6) / 20)
            waveform = waveform * gain
            
            # Add slight noise
            if np.random.random() < 0.3:
                noise = torch.randn_like(waveform) * 0.005
                waveform = waveform + noise
        
        # Compute mel spectrogram
        mel = self.mel_transform(waveform)
        mel = torch.log(mel + 1e-8)
        
        # Normalize
        mel = (mel - mel.mean()) / (mel.std() + 1e-8)
        
        return mel, label


# ==============================================================================
# Training
# ==============================================================================

def train_epoch(model, dataloader, optimizer, device):
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    
    for mel, labels in tqdm(dataloader, desc="Training", leave=False):
        mel = mel.to(device)
        labels = labels.to(device)
        
        optimizer.zero_grad()
        
        logits = model(mel)
        loss = F.cross_entropy(logits, labels)
        
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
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
    
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for mel, labels in dataloader:
            mel = mel.to(device)
            labels = labels.to(device)
            
            logits = model(mel)
            _, predicted = logits.max(1)
            
            correct += (predicted == labels).sum().item()
            total += labels.size(0)
            
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    return correct / total, all_preds, all_labels


def export_to_onnx(model, output_path, n_mels=80, device='cpu'):
    model.eval()
    model = model.to(device)
    
    # Input: (batch, 1, n_mels, time)
    dummy_input = torch.randn(1, 1, n_mels, 100).to(device)
    
    torch.onnx.export(
        model, dummy_input, output_path,
        input_names=['mel_spectrogram'],
        output_names=['class_logits'],
        dynamic_axes={
            'mel_spectrogram': {0: 'batch', 3: 'time'},
            'class_logits': {0: 'batch'}
        },
        opset_version=14
    )
    print(f"Exported to {output_path}")


def main():
    parser = argparse.ArgumentParser(description='Train audio classifier')
    parser.add_argument('--task', type=str, required=True,
                        choices=['speech_music', 'emotion', 'instrument', 'sound_event', 'custom'])
    parser.add_argument('--data_dir', type=str, required=True)
    parser.add_argument('--output_dir', type=str, default='./checkpoints')
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--model', type=str, default='cnn', choices=['cnn', 'efficient'])
    parser.add_argument('--num_classes', type=int, default=None,
                        help='Override number of classes (for custom task)')
    args = parser.parse_args()
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Create dataset
    dataset = AudioClassificationDataset(args.data_dir)
    
    # Get number of classes
    if args.num_classes:
        num_classes = args.num_classes
    elif args.task in TASK_CONFIGS:
        num_classes = TASK_CONFIGS[args.task]['num_classes']
    else:
        num_classes = len(dataset.classes)
    
    print(f"Task: {args.task}, Classes: {num_classes}")
    
    # Split
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(dataset, [train_size, val_size])
    
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, 
                              shuffle=True, num_workers=4)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, num_workers=4)
    
    # Create model
    if args.model == 'cnn':
        model = AudioClassifierCNN(num_classes=num_classes).to(device)
    else:
        model = AudioClassifierEfficient(num_classes=num_classes).to(device)
    
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs)
    
    best_acc = 0
    
    for epoch in range(args.epochs):
        train_loss, train_acc = train_epoch(model, train_loader, optimizer, device)
        val_acc, _, _ = validate(model, val_loader, device)
        scheduler.step()
        
        print(f"Epoch {epoch+1}/{args.epochs} - "
              f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2%}, Val Acc: {val_acc:.2%}")
        
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save({
                'model': model.state_dict(),
                'classes': dataset.classes,
                'task': args.task
            }, f"{args.output_dir}/classifier_{args.task}_best.pt")
    
    # Export
    checkpoint = torch.load(f"{args.output_dir}/classifier_{args.task}_best.pt")
    model.load_state_dict(checkpoint['model'])
    export_to_onnx(model, f"{args.output_dir}/classifier_{args.task}.onnx")
    print(f"\nBest validation accuracy: {best_acc:.2%}")


if __name__ == '__main__':
    main()



