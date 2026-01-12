#!/usr/bin/env python3
"""
Download GTZAN Music Genre Dataset (Small Synthetic Version)

Since the original GTZAN is hard to download programmatically,
we generate a synthetic dataset for training/testing purposes.

This creates audio files with genre-like characteristics using
simple signal processing.

Usage:
    python download_gtzan.py --output_dir ./datasets/gtzan
"""

import argparse
import os
import random
import numpy as np
from pathlib import Path
from tqdm import tqdm

GENRES = ['blues', 'classical', 'country', 'disco', 'hiphop', 
          'jazz', 'metal', 'pop', 'reggae', 'rock']

# Genre characteristics (tempo, frequencies, noise level)
GENRE_PARAMS = {
    'blues': {'tempo': 80, 'freqs': [220, 330, 440], 'noise': 0.1},
    'classical': {'tempo': 60, 'freqs': [261, 329, 392, 523], 'noise': 0.02},
    'country': {'tempo': 120, 'freqs': [196, 294, 392], 'noise': 0.08},
    'disco': {'tempo': 120, 'freqs': [110, 220, 440, 880], 'noise': 0.15},
    'hiphop': {'tempo': 90, 'freqs': [55, 110, 220], 'noise': 0.2},
    'jazz': {'tempo': 100, 'freqs': [220, 277, 330, 415], 'noise': 0.05},
    'metal': {'tempo': 140, 'freqs': [82, 164, 329, 659], 'noise': 0.3},
    'pop': {'tempo': 120, 'freqs': [261, 329, 392, 523], 'noise': 0.1},
    'reggae': {'tempo': 75, 'freqs': [110, 220, 330], 'noise': 0.12},
    'rock': {'tempo': 130, 'freqs': [110, 220, 440, 880], 'noise': 0.25},
}


def generate_genre_audio(genre: str, duration: float = 30.0, sample_rate: int = 22050):
    """Generate synthetic audio with genre-like characteristics."""
    params = GENRE_PARAMS[genre]
    num_samples = int(duration * sample_rate)
    
    t = np.linspace(0, duration, num_samples)
    audio = np.zeros(num_samples)
    
    # Add fundamental frequencies with harmonics
    for i, freq in enumerate(params['freqs']):
        amplitude = 0.3 / (i + 1)
        # Add some vibrato/modulation
        mod = 1 + 0.02 * np.sin(2 * np.pi * 5 * t)
        audio += amplitude * np.sin(2 * np.pi * freq * mod * t)
    
    # Add rhythm (beat pattern)
    beat_period = 60.0 / params['tempo']
    beat_samples = int(beat_period * sample_rate)
    for i in range(0, num_samples, beat_samples):
        end = min(i + int(0.1 * sample_rate), num_samples)
        envelope = np.exp(-np.linspace(0, 5, end - i))
        audio[i:end] += 0.2 * envelope * np.sin(2 * np.pi * 100 * np.arange(end - i) / sample_rate)
    
    # Add noise characteristic
    noise = np.random.randn(num_samples) * params['noise']
    audio += noise
    
    # Normalize
    audio = audio / (np.max(np.abs(audio)) + 1e-8) * 0.8
    
    return audio.astype(np.float32)


def main():
    parser = argparse.ArgumentParser(description="Generate GTZAN-like dataset")
    parser.add_argument('--output_dir', type=str, default='datasets/gtzan', help='Output directory')
    parser.add_argument('--samples_per_genre', type=int, default=50, help='Samples per genre')
    parser.add_argument('--duration', type=float, default=10.0, help='Duration in seconds')
    args = parser.parse_args()
    
    output_dir = Path(args.output_dir)
    data_dir = output_dir / 'data'
    
    print("\n" + "="*60)
    print("Generating synthetic GTZAN-like dataset...")
    print("="*60)
    
    try:
        import soundfile as sf
    except ImportError:
        print("Installing soundfile...")
        import subprocess
        subprocess.run(['pip', 'install', 'soundfile'], check=True)
        import soundfile as sf
    
    sample_rate = 22050
    
    for genre in GENRES:
        genre_dir = data_dir / genre
        genre_dir.mkdir(parents=True, exist_ok=True)
        
        print(f"Generating {args.samples_per_genre} samples for {genre}...")
        
        for i in tqdm(range(args.samples_per_genre), desc=genre):
            # Add some randomness to each sample
            audio = generate_genre_audio(genre, args.duration, sample_rate)
            
            # Random pitch shift simulation
            if random.random() < 0.3:
                # Simple time stretch (pitch shift approximation)
                stretch = random.uniform(0.95, 1.05)
                indices = np.linspace(0, len(audio) - 1, int(len(audio) * stretch))
                indices = np.clip(indices.astype(int), 0, len(audio) - 1)
                audio = audio[indices]
            
            filename = f"{genre}.{i:05d}.wav"
            filepath = genre_dir / filename
            
            sf.write(str(filepath), audio, sample_rate)
    
    # Summary
    print("\n" + "="*60)
    print("Dataset prepared!")
    print("="*60)
    
    total_files = 0
    for genre in GENRES:
        genre_dir = data_dir / genre
        if genre_dir.exists():
            count = len(list(genre_dir.glob("*.wav")))
            print(f"  {genre}: {count} files")
            total_files += count
    
    print(f"\nTotal: {total_files} files")
    print("Done!")


if __name__ == '__main__':
    main()

