#!/usr/bin/env python3
"""
Voice Transformer Model Training Script

Trains an autoencoder-based model for voice style transformation.
Can apply effects like: robot voice, whisper, deep voice, phone filter,
gender/pitch shift, "studio mic" enhancement.

Model Architecture:
- Encoder: Extract speaker-independent content features
- Style embedding: Learned style vectors
- Decoder: Reconstruct with target style

Datasets:
- VCTK (multi-speaker, for speaker conversion)
- LibriSpeech (large speech corpus)
- Common Voice (multi-language)

Usage:
    python voice_transformer_train.py \
        --data_dir ./data/vctk \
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


# Voice styles
VOICE_STYLES = ['normal', 'robot', 'whisper', 'deep', 'high', 'phone', 'studio', 'reverb']


# ==============================================================================
# Model Architecture
# ==============================================================================

class ContentEncoder(nn.Module):
    """Encodes speech content (speaker-independent)"""
    
    def __init__(self, input_dim=80, hidden_dim=256, latent_dim=64):
        super().__init__()
        
        self.conv = nn.Sequential(
            nn.Conv1d(input_dim, hidden_dim, 5, 2, 2),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Conv1d(hidden_dim, hidden_dim, 5, 2, 2),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Conv1d(hidden_dim, hidden_dim, 3, 1, 1),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
        )
        
        self.gru = nn.GRU(hidden_dim, hidden_dim // 2, num_layers=2, 
                         bidirectional=True, batch_first=True)
        
        self.out = nn.Linear(hidden_dim, latent_dim)
    
    def forward(self, x):
        # x: (batch, mels, time)
        x = self.conv(x)
        x = x.permute(0, 2, 1)  # (batch, time, channels)
        x, _ = self.gru(x)
        x = self.out(x)
        return x  # (batch, time, latent_dim)


class StyleEncoder(nn.Module):
    """Encodes voice style from reference audio"""
    
    def __init__(self, input_dim=80, style_dim=64):
        super().__init__()
        
        self.conv = nn.Sequential(
            nn.Conv1d(input_dim, 128, 5, 2, 2),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Conv1d(128, 256, 5, 2, 2),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1)
        )
        
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, style_dim)
        )
    
    def forward(self, x):
        x = self.conv(x)
        return self.fc(x)  # (batch, style_dim)


class Decoder(nn.Module):
    """Decodes content + style to mel spectrogram"""
    
    def __init__(self, content_dim=64, style_dim=64, hidden_dim=256, output_dim=80):
        super().__init__()
        
        self.style_proj = nn.Linear(style_dim, hidden_dim)
        
        self.gru = nn.GRU(content_dim + hidden_dim, hidden_dim, 
                         num_layers=2, batch_first=True)
        
        self.deconv = nn.Sequential(
            nn.ConvTranspose1d(hidden_dim, hidden_dim, 4, 2, 1),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.ConvTranspose1d(hidden_dim, hidden_dim, 4, 2, 1),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Conv1d(hidden_dim, output_dim, 3, 1, 1)
        )
    
    def forward(self, content, style):
        # content: (batch, time, content_dim)
        # style: (batch, style_dim)
        
        batch, time, _ = content.shape
        
        # Expand style and concatenate
        style_expanded = self.style_proj(style).unsqueeze(1).expand(-1, time, -1)
        x = torch.cat([content, style_expanded], dim=2)
        
        x, _ = self.gru(x)
        x = x.permute(0, 2, 1)  # (batch, hidden, time)
        x = self.deconv(x)
        
        return x  # (batch, output_dim, time)


class VoiceTransformer(nn.Module):
    """Full voice transformation model"""
    
    def __init__(self, n_mels=80, content_dim=64, style_dim=64, hidden_dim=256):
        super().__init__()
        
        self.content_encoder = ContentEncoder(n_mels, hidden_dim, content_dim)
        self.style_encoder = StyleEncoder(n_mels, style_dim)
        self.decoder = Decoder(content_dim, style_dim, hidden_dim, n_mels)
        
        # Learned style embeddings for predefined styles
        self.style_embeddings = nn.Embedding(len(VOICE_STYLES), style_dim)
    
    def forward(self, source, style_ref=None, style_idx=None):
        """
        Args:
            source: Source mel spectrogram (batch, mels, time)
            style_ref: Reference audio for style (optional)
            style_idx: Index of predefined style (optional)
        """
        # Encode content
        content = self.content_encoder(source)
        
        # Get style
        if style_ref is not None:
            style = self.style_encoder(style_ref)
        elif style_idx is not None:
            style = self.style_embeddings(style_idx)
        else:
            # Use source style (reconstruction)
            style = self.style_encoder(source)
        
        # Decode
        output = self.decoder(content, style)
        
        return output
    
    def encode_content(self, x):
        return self.content_encoder(x)
    
    def encode_style(self, x):
        return self.style_encoder(x)
    
    def get_style_embedding(self, idx):
        return self.style_embeddings(torch.tensor([idx]))


# ==============================================================================
# Dataset
# ==============================================================================

class VCTKDataset(Dataset):
    """VCTK multi-speaker dataset"""
    
    def __init__(self, root_dir, sample_rate=16000, segment_length=3.0,
                 n_mels=80, n_fft=1024, hop_length=256):
        self.root_dir = Path(root_dir)
        self.sample_rate = sample_rate
        self.segment_samples = int(segment_length * sample_rate)
        self.n_mels = n_mels
        
        # Find all speakers
        wav_dir = self.root_dir / "wav48"
        if not wav_dir.exists():
            wav_dir = self.root_dir  # Flat structure
        
        self.files = []
        self.speaker_to_idx = {}
        
        for speaker_dir in wav_dir.iterdir():
            if speaker_dir.is_dir():
                speaker_id = speaker_dir.name
                if speaker_id not in self.speaker_to_idx:
                    self.speaker_to_idx[speaker_id] = len(self.speaker_to_idx)
                
                for wav_file in speaker_dir.glob("*.wav"):
                    self.files.append((wav_file, self.speaker_to_idx[speaker_id]))
        
        print(f"Found {len(self.files)} files from {len(self.speaker_to_idx)} speakers")
        
        self.mel_transform = torchaudio.transforms.MelSpectrogram(
            sample_rate=sample_rate,
            n_fft=n_fft,
            hop_length=hop_length,
            n_mels=n_mels
        )
    
    def __len__(self):
        return len(self.files)
    
    def __getitem__(self, idx):
        audio_path, speaker_idx = self.files[idx]
        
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
        
        # Compute mel spectrogram
        mel = self.mel_transform(waveform)
        mel = torch.log(mel + 1e-8)
        
        return mel.squeeze(0), speaker_idx
    
    def get_speaker_ref(self, speaker_idx):
        """Get a random reference from a speaker"""
        speaker_files = [(f, s) for f, s in self.files if s == speaker_idx]
        if not speaker_files:
            return None
        
        ref_path, _ = speaker_files[np.random.randint(len(speaker_files))]
        waveform, sr = torchaudio.load(ref_path)
        
        if sr != self.sample_rate:
            waveform = torchaudio.functional.resample(waveform, sr, self.sample_rate)
        
        if waveform.size(0) > 1:
            waveform = waveform.mean(dim=0, keepdim=True)
        
        if waveform.size(1) > self.segment_samples:
            start = np.random.randint(0, waveform.size(1) - self.segment_samples)
            waveform = waveform[:, start:start + self.segment_samples]
        
        mel = self.mel_transform(waveform)
        return torch.log(mel.squeeze(0) + 1e-8)


# ==============================================================================
# Training
# ==============================================================================

def train_epoch(model, dataloader, optimizer, device):
    model.train()
    total_loss = 0
    total_recon = 0
    total_content = 0
    
    for mel, speaker_idx in tqdm(dataloader, desc="Training", leave=False):
        mel = mel.to(device)
        speaker_idx = speaker_idx.to(device)
        
        optimizer.zero_grad()
        
        # Reconstruction loss (same speaker)
        recon = model(mel)
        recon_loss = F.l1_loss(recon, mel)
        
        # Content consistency loss (encode-decode with different style)
        content = model.encode_content(mel)
        random_style = torch.randn(mel.size(0), 64).to(device)
        transformed = model.decoder(content, random_style)
        content2 = model.encode_content(transformed)
        content_loss = F.mse_loss(content2, content.detach())
        
        loss = recon_loss + 0.1 * content_loss
        
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        
        total_loss += loss.item()
        total_recon += recon_loss.item()
        total_content += content_loss.item()
    
    n = len(dataloader)
    return total_loss / n, total_recon / n, total_content / n


def train_style_embeddings(model, dataset, optimizer, device, num_iterations=1000):
    """Train predefined style embeddings"""
    print("\nTraining style embeddings...")
    
    model.train()
    
    for i in tqdm(range(num_iterations)):
        # Get random sample
        idx = np.random.randint(len(dataset))
        mel, _ = dataset[idx]
        mel = mel.unsqueeze(0).to(device)
        
        optimizer.zero_grad()
        
        # Randomly select a style to train
        style_idx = torch.tensor([np.random.randint(len(VOICE_STYLES))]).to(device)
        
        # Apply synthetic transformation (this would be replaced with real transformed audio)
        # For now, just train reconstruction
        output = model(mel, style_idx=style_idx)
        loss = F.l1_loss(output, mel)  # Placeholder
        
        loss.backward()
        optimizer.step()


def export_to_onnx(model, output_path, n_mels=80, device='cpu'):
    model.eval()
    model = model.to(device)
    
    # Source mel and style index
    dummy_mel = torch.randn(1, n_mels, 100).to(device)
    dummy_style_idx = torch.tensor([0]).to(device)
    
    # Export with style index
    torch.onnx.export(
        model,
        (dummy_mel, None, dummy_style_idx),
        output_path,
        input_names=['source_mel', 'style_ref', 'style_idx'],
        output_names=['transformed_mel'],
        dynamic_axes={
            'source_mel': {0: 'batch', 2: 'time'},
            'transformed_mel': {0: 'batch', 2: 'time'}
        },
        opset_version=14
    )
    print(f"Exported to {output_path}")


def main():
    parser = argparse.ArgumentParser(description='Train voice transformer')
    parser.add_argument('--data_dir', type=str, required=True,
                        help='Path to VCTK or similar multi-speaker dataset')
    parser.add_argument('--output_dir', type=str, default='./checkpoints')
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--lr', type=float, default=1e-4)
    args = parser.parse_args()
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Create dataset
    dataset = VCTKDataset(args.data_dir)
    
    train_size = int(0.9 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(
        dataset, [train_size, val_size]
    )
    
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size,
                              shuffle=True, num_workers=4)
    
    # Create model
    model = VoiceTransformer().to(device)
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs)
    
    best_loss = float('inf')
    
    for epoch in range(args.epochs):
        loss, recon, content = train_epoch(model, train_loader, optimizer, device)
        scheduler.step()
        
        print(f"Epoch {epoch+1}/{args.epochs} - Loss: {loss:.4f} "
              f"(Recon: {recon:.4f}, Content: {content:.4f})")
        
        if loss < best_loss:
            best_loss = loss
            torch.save({
                'model': model.state_dict(),
                'styles': VOICE_STYLES
            }, f"{args.output_dir}/voice_transformer_best.pt")
    
    # Export
    checkpoint = torch.load(f"{args.output_dir}/voice_transformer_best.pt")
    model.load_state_dict(checkpoint['model'])
    export_to_onnx(model, f"{args.output_dir}/voice_transformer.onnx")


if __name__ == '__main__':
    main()



