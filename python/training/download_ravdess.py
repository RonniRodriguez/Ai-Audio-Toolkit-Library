#!/usr/bin/env python3
"""
Download RAVDESS dataset for emotion recognition training.

RAVDESS: Ryerson Audio-Visual Database of Emotional Speech and Song
- 24 actors (12 male, 12 female)
- 8 emotions: neutral, calm, happy, sad, angry, fearful, disgust, surprised
- ~7000 audio files

Usage:
    python download_ravdess.py --output_dir ./datasets/ravdess

Requirements:
    pip install requests tqdm
"""

import argparse
import os
import sys
import zipfile
import shutil
from pathlib import Path
from urllib.request import urlretrieve
from tqdm import tqdm

# RAVDESS is available on Zenodo
RAVDESS_URL = "https://zenodo.org/record/1188976/files/Audio_Speech_Actors_01-24.zip"
RAVDESS_SONG_URL = "https://zenodo.org/record/1188976/files/Audio_Song_Actors_01-24.zip"


class DownloadProgressBar(tqdm):
    def update_to(self, b=1, bsize=1, tsize=None):
        if tsize is not None:
            self.total = tsize
        self.update(b * bsize - self.n)


def download_file(url, output_path, desc=None):
    """Download file with progress bar."""
    with DownloadProgressBar(unit='B', unit_scale=True, miniters=1, desc=desc) as t:
        urlretrieve(url, output_path, reporthook=t.update_to)


def main():
    parser = argparse.ArgumentParser(description="Download RAVDESS dataset")
    parser.add_argument('--output_dir', type=str, default='datasets/ravdess',
                        help='Output directory')
    parser.add_argument('--include_song', action='store_true',
                        help='Also download song recordings')
    args = parser.parse_args()
    
    output_dir = Path(args.output_dir)
    raw_dir = output_dir / 'raw'
    data_dir = output_dir / 'data'
    
    os.makedirs(raw_dir, exist_ok=True)
    os.makedirs(data_dir, exist_ok=True)
    
    # Download speech recordings
    speech_zip = raw_dir / 'Audio_Speech_Actors_01-24.zip'
    if not speech_zip.exists():
        print("Downloading RAVDESS Speech dataset (~200MB)...")
        download_file(RAVDESS_URL, speech_zip, "Speech")
    else:
        print(f"Speech zip already exists: {speech_zip}")
    
    # Download song recordings (optional)
    if args.include_song:
        song_zip = raw_dir / 'Audio_Song_Actors_01-24.zip'
        if not song_zip.exists():
            print("Downloading RAVDESS Song dataset (~200MB)...")
            download_file(RAVDESS_SONG_URL, song_zip, "Song")
        else:
            print(f"Song zip already exists: {song_zip}")
    
    # Extract
    print("\nExtracting files...")
    
    # Extract speech
    with zipfile.ZipFile(speech_zip, 'r') as zf:
        zf.extractall(raw_dir)
    
    # Extract song if downloaded
    if args.include_song:
        song_zip = raw_dir / 'Audio_Song_Actors_01-24.zip'
        if song_zip.exists():
            with zipfile.ZipFile(song_zip, 'r') as zf:
                zf.extractall(raw_dir)
    
    # Organize into train/val splits
    print("\nOrganizing dataset...")
    
    train_dir = data_dir / 'train'
    val_dir = data_dir / 'val'
    os.makedirs(train_dir, exist_ok=True)
    os.makedirs(val_dir, exist_ok=True)
    
    # Find all wav files
    all_files = list(raw_dir.rglob('*.wav'))
    print(f"Found {len(all_files)} audio files")
    
    # Split by actor (actors 1-20 train, 21-24 val)
    train_count = 0
    val_count = 0
    
    for audio_file in tqdm(all_files, desc="Organizing"):
        # Parse filename to get actor number
        filename = audio_file.stem
        parts = filename.split('-')
        
        if len(parts) >= 7:
            actor_num = int(parts[6])  # Actor number is 7th field
            
            if actor_num <= 20:
                dest = train_dir / audio_file.name
                train_count += 1
            else:
                dest = val_dir / audio_file.name
                val_count += 1
            
            shutil.copy2(audio_file, dest)
    
    print(f"\n{'='*60}")
    print(f"Dataset ready!")
    print(f"Train samples: {train_count}")
    print(f"Val samples: {val_count}")
    print(f"Data directory: {data_dir}")
    print(f"{'='*60}")
    
    # Print emotion distribution
    from collections import Counter
    emotions = {
        '01': 'neutral', '02': 'calm', '03': 'happy', '04': 'sad',
        '05': 'angry', '06': 'fearful', '07': 'disgust', '08': 'surprised'
    }
    
    emotion_counts = Counter()
    for f in (data_dir / 'train').glob('*.wav'):
        parts = f.stem.split('-')
        if len(parts) >= 3:
            emotion_counts[emotions.get(parts[2], 'unknown')] += 1
    
    print("\nTrain emotion distribution:")
    for emotion, count in sorted(emotion_counts.items()):
        print(f"  {emotion}: {count}")


if __name__ == '__main__':
    main()

