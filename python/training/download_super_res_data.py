#!/usr/bin/env python3
"""
Download SMALL dataset for Audio Super-Resolution training.

Uses LibriSpeech dev-clean subset (~350MB) - same as VAD.
The model learns to upsample 16kHz -> 48kHz.

Usage:
    python download_super_res_data.py --output_dir ./datasets/super_res
"""

import argparse
import os
import tarfile
from pathlib import Path
from urllib.request import urlretrieve
from tqdm import tqdm

# Small LibriSpeech subset (~350MB)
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


def main():
    parser = argparse.ArgumentParser(description="Download small super-resolution dataset")
    parser.add_argument('--output_dir', type=str, default='datasets/super_res', help='Output directory')
    parser.add_argument('--max_files', type=int, default=300, help='Max files to use')
    args = parser.parse_args()
    
    output_dir = Path(args.output_dir)
    raw_dir = output_dir / 'raw'
    raw_dir.mkdir(parents=True, exist_ok=True)
    
    # Download LibriSpeech dev-clean
    libri_tar = raw_dir / 'dev-clean.tar.gz'
    if not libri_tar.exists():
        print("\n" + "="*60)
        print("Downloading LibriSpeech dev-clean (~350MB)...")
        print("="*60)
        download_file(LIBRISPEECH_URL, str(libri_tar), desc="LibriSpeech")
    else:
        print("LibriSpeech already downloaded")
    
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
    
    train_dir = output_dir / 'data' / 'train'
    val_dir = output_dir / 'data' / 'val'
    train_dir.mkdir(parents=True, exist_ok=True)
    val_dir.mkdir(parents=True, exist_ok=True)
    
    # Copy LibriSpeech files
    libri_data = raw_dir / 'LibriSpeech' / 'dev-clean'
    if libri_data.exists():
        import shutil
        flac_files = list(libri_data.rglob("*.flac"))[:args.max_files]
        print(f"Using {len(flac_files)} audio files")
        
        # Split 80/20
        split_idx = int(len(flac_files) * 0.8)
        train_files = flac_files[:split_idx]
        val_files = flac_files[split_idx:]
        
        for f in tqdm(train_files, desc="Copying train"):
            shutil.copy(f, train_dir / f.name)
        for f in tqdm(val_files, desc="Copying val"):
            shutil.copy(f, val_dir / f.name)
    
    # Clean up raw files
    print("\nCleaning up raw files...")
    import shutil
    shutil.rmtree(raw_dir)
    
    # Summary
    print("\n" + "="*60)
    print("Dataset prepared!")
    print("="*60)
    print(f"Train: {len(list(train_dir.glob('*')))} files")
    print(f"Val: {len(list(val_dir.glob('*')))} files")
    print("Done!")


if __name__ == '__main__':
    main()

