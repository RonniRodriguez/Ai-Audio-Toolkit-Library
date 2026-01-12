#!/usr/bin/env python3
"""
Download SMALL datasets for VAD (Voice Activity Detection) training.

Uses a tiny subset of LibriSpeech for speech and generates synthetic noise.
Total download: ~50MB (instead of 11GB!)

Usage:
    python download_vad_data.py --output_dir ./datasets/vad
"""

import argparse
import os
import sys
import tarfile
import random
import numpy as np
from pathlib import Path
from urllib.request import urlretrieve
from tqdm import tqdm

# Small LibriSpeech subset (~50MB)
LIBRISPEECH_URL = "https://www.openslr.org/resources/12/dev-clean.tar.gz"


class DownloadProgressBar(tqdm):
    def update_to(self, b=1, bsize=1, tsize=None):
        if tsize is not None:
            self.total = tsize
        self.update(b * bsize - self.n)


def download_file(url, output_path, desc=None):
    """Download file with progress bar."""
    with DownloadProgressBar(unit='B', unit_scale=True, miniters=1, desc=desc) as t:
        urlretrieve(url, output_path, reporthook=t.update_to)


def generate_noise_samples(output_dir, num_samples=200, duration_sec=3, sample_rate=16000):
    """Generate synthetic noise samples (white noise, pink noise, silence)."""
    import wave
    import struct
    
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"Generating {num_samples} synthetic noise samples...")
    
    for i in tqdm(range(num_samples), desc="Generating noise"):
        num_frames = duration_sec * sample_rate
        
        # Random noise type
        noise_type = random.choice(['white', 'pink', 'silence', 'hum'])
        
        if noise_type == 'white':
            # White noise
            samples = np.random.randn(num_frames) * 0.3
        elif noise_type == 'pink':
            # Pink noise (1/f)
            white = np.random.randn(num_frames)
            # Simple pink noise approximation
            b = [0.049922035, -0.095993537, 0.050612699, -0.004408786]
            a = [1, -2.494956002, 2.017265875, -0.522189400]
            from scipy.signal import lfilter
            samples = lfilter(b, a, white) * 0.5
        elif noise_type == 'silence':
            # Near silence with tiny noise
            samples = np.random.randn(num_frames) * 0.01
        else:  # hum
            # 60Hz hum
            t = np.linspace(0, duration_sec, num_frames)
            samples = np.sin(2 * np.pi * 60 * t) * 0.2 + np.random.randn(num_frames) * 0.05
        
        # Normalize
        samples = np.clip(samples, -1, 1)
        samples = (samples * 32767).astype(np.int16)
        
        # Save as WAV
        filepath = output_dir / f"noise_{i:04d}.wav"
        with wave.open(str(filepath), 'w') as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(sample_rate)
            wav.writeframes(samples.tobytes())
    
    print(f"Generated {num_samples} noise files in {output_dir}")


def main():
    parser = argparse.ArgumentParser(description="Download small VAD training data")
    parser.add_argument('--output_dir', type=str, default='datasets/vad', help='Output directory')
    parser.add_argument('--max_speech_files', type=int, default=200, help='Max speech files to use')
    args = parser.parse_args()
    
    output_dir = Path(args.output_dir)
    raw_dir = output_dir / 'raw'
    raw_dir.mkdir(parents=True, exist_ok=True)
    
    # Download LibriSpeech dev-clean (~350MB but we only use a subset)
    libri_tar = raw_dir / 'dev-clean.tar.gz'
    if not libri_tar.exists():
        print("\n" + "="*60)
        print("Downloading LibriSpeech dev-clean (~350MB)...")
        print("="*60)
        download_file(LIBRISPEECH_URL, str(libri_tar), desc="LibriSpeech")
    
    # Extract
    libri_dir = raw_dir / 'LibriSpeech'
    if not libri_dir.exists():
        print("Extracting LibriSpeech...")
        with tarfile.open(libri_tar, 'r:gz') as tar:
            tar.extractall(raw_dir)
    
    # Organize data
    print("\n" + "="*60)
    print("Organizing data...")
    print("="*60)
    
    # Speech directories
    speech_train = output_dir / 'data' / 'train' / 'speech'
    speech_val = output_dir / 'data' / 'val' / 'speech'
    speech_train.mkdir(parents=True, exist_ok=True)
    speech_val.mkdir(parents=True, exist_ok=True)
    
    # Noise directories
    noise_train = output_dir / 'data' / 'train' / 'noise'
    noise_val = output_dir / 'data' / 'val' / 'noise'
    noise_train.mkdir(parents=True, exist_ok=True)
    noise_val.mkdir(parents=True, exist_ok=True)
    
    # Copy LibriSpeech files (limited)
    libri_data = raw_dir / 'LibriSpeech' / 'dev-clean'
    if libri_data.exists():
        import shutil
        flac_files = list(libri_data.rglob("*.flac"))[:args.max_speech_files]
        print(f"Using {len(flac_files)} speech files (limited from full set)")
        
        # Split 80/20
        split_idx = int(len(flac_files) * 0.8)
        train_files = flac_files[:split_idx]
        val_files = flac_files[split_idx:]
        
        for f in tqdm(train_files, desc="Copying train speech"):
            shutil.copy(f, speech_train / f.name)
        for f in tqdm(val_files, desc="Copying val speech"):
            shutil.copy(f, speech_val / f.name)
    
    # Generate synthetic noise (no download needed!)
    generate_noise_samples(noise_train, num_samples=160)
    generate_noise_samples(noise_val, num_samples=40)
    
    # Clean up raw files
    print("\nCleaning up raw files...")
    import shutil
    shutil.rmtree(raw_dir)
    
    # Summary
    print("\n" + "="*60)
    print("Dataset prepared!")
    print("="*60)
    print(f"Train speech: {len(list(speech_train.glob('*')))} files")
    print(f"Train noise: {len(list(noise_train.glob('*')))} files")
    print(f"Val speech: {len(list(speech_val.glob('*')))} files")
    print(f"Val noise: {len(list(noise_val.glob('*')))} files")
    print("Done!")


if __name__ == '__main__':
    main()
