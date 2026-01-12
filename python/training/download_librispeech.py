#!/usr/bin/env python3
"""
Download LibriSpeech dataset for speech enhancement training.

LibriSpeech contains clean speech recordings that we can use with
synthetic reverb generation for dereverberation training.

This script downloads the train-clean-100 subset (~6GB) which provides
~100 hours of clean speech from ~250 speakers.

Usage:
    python download_librispeech.py --output_dir ./datasets/librispeech

Requirements:
    pip install torchaudio requests tqdm
"""

import argparse
import os
import sys
import tarfile
import hashlib
from pathlib import Path
from urllib.request import urlretrieve
from tqdm import tqdm

# LibriSpeech URLs
LIBRISPEECH_URLS = {
    'train-clean-100': {
        'url': 'https://www.openslr.org/resources/12/train-clean-100.tar.gz',
        'size_gb': 6.3,
        'md5': '2a93770f6d4c0f19c735f562c0beb5e6'
    },
    'train-clean-360': {
        'url': 'https://www.openslr.org/resources/12/train-clean-360.tar.gz',
        'size_gb': 23.0,
        'md5': 'c0e676e450a7ff2f54aeade5171606fa'
    },
    'dev-clean': {
        'url': 'https://www.openslr.org/resources/12/dev-clean.tar.gz',
        'size_gb': 0.35,
        'md5': '42e2234ba48799c1f50f24a7926300a1'
    },
    'test-clean': {
        'url': 'https://www.openslr.org/resources/12/test-clean.tar.gz',
        'size_gb': 0.35,
        'md5': '32fa31d27d2e1cad72775fee3f4849a9'
    }
}


class DownloadProgressBar(tqdm):
    def update_to(self, b=1, bsize=1, tsize=None):
        if tsize is not None:
            self.total = tsize
        self.update(b * bsize - self.n)


def download_file(url, output_path, desc=None):
    """Download file with progress bar"""
    with DownloadProgressBar(unit='B', unit_scale=True, miniters=1, desc=desc) as t:
        urlretrieve(url, output_path, reporthook=t.update_to)


def verify_md5(file_path, expected_md5):
    """Verify file MD5 checksum"""
    md5 = hashlib.md5()
    with open(file_path, 'rb') as f:
        for chunk in iter(lambda: f.read(8192), b''):
            md5.update(chunk)
    return md5.hexdigest() == expected_md5


def extract_tar(tar_path, output_dir):
    """Extract tar.gz file with progress"""
    print(f"Extracting {tar_path.name}...")
    with tarfile.open(tar_path, 'r:gz') as tar:
        members = tar.getmembers()
        for member in tqdm(members, desc="Extracting"):
            tar.extract(member, output_dir)


def flatten_librispeech(librispeech_dir, output_dir):
    """
    Flatten LibriSpeech directory structure.
    
    LibriSpeech structure: LibriSpeech/subset/speaker/chapter/file.flac
    Output structure: output_dir/train/speaker_chapter_file.wav
    """
    import torchaudio
    
    output_dir = Path(output_dir)
    train_dir = output_dir / 'train' / 'clean'
    val_dir = output_dir / 'val' / 'clean'
    
    train_dir.mkdir(parents=True, exist_ok=True)
    val_dir.mkdir(parents=True, exist_ok=True)
    
    librispeech_dir = Path(librispeech_dir)
    
    # Find all FLAC files
    flac_files = list(librispeech_dir.rglob("*.flac"))
    print(f"Found {len(flac_files)} audio files")
    
    # Split 90/10 for train/val
    import random
    random.shuffle(flac_files)
    split_idx = int(0.9 * len(flac_files))
    train_files = flac_files[:split_idx]
    val_files = flac_files[split_idx:]
    
    # Convert and copy files
    print("Converting to WAV format...")
    
    for files, out_dir, desc in [(train_files, train_dir, "Train"), 
                                  (val_files, val_dir, "Val")]:
        for flac_path in tqdm(files, desc=desc):
            # Create unique filename from path
            parts = flac_path.relative_to(librispeech_dir).parts
            # parts: (subset, speaker, chapter, filename)
            if len(parts) >= 4:
                speaker = parts[-3]
                chapter = parts[-2]
                filename = parts[-1].replace('.flac', '')
                out_name = f"{speaker}_{chapter}_{filename}.wav"
            else:
                out_name = flac_path.stem + ".wav"
            
            out_path = out_dir / out_name
            
            if out_path.exists():
                continue
            
            try:
                # Load FLAC and save as WAV
                audio, sr = torchaudio.load(flac_path)
                torchaudio.save(out_path, audio, sr)
            except Exception as e:
                print(f"Error converting {flac_path}: {e}")
    
    print(f"Train files: {len(list(train_dir.glob('*.wav')))}")
    print(f"Val files: {len(list(val_dir.glob('*.wav')))}")


def main():
    parser = argparse.ArgumentParser(
        description='Download LibriSpeech dataset for speech enhancement',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    parser.add_argument('--output_dir', type=str, default='./datasets/librispeech',
                        help='Output directory')
    parser.add_argument('--subset', type=str, default='train-clean-100',
                        choices=list(LIBRISPEECH_URLS.keys()),
                        help='LibriSpeech subset to download')
    parser.add_argument('--skip_download', action='store_true',
                        help='Skip download, only process existing files')
    parser.add_argument('--skip_flatten', action='store_true',
                        help='Skip flattening directory structure')
    parser.add_argument('--keep_tar', action='store_true',
                        help='Keep tar.gz file after extraction')
    parser.add_argument('--skip_checksum', action='store_true',
                        help='Skip MD5 checksum verification')
    
    args = parser.parse_args()
    
    output_dir = Path(args.output_dir)
    raw_dir = output_dir / 'raw'
    raw_dir.mkdir(parents=True, exist_ok=True)
    
    subset_info = LIBRISPEECH_URLS[args.subset]
    tar_filename = f"{args.subset}.tar.gz"
    tar_path = raw_dir / tar_filename
    
    # Download
    if not args.skip_download:
        if tar_path.exists():
            print(f"{tar_filename} already exists")
            if not args.skip_checksum:
                # Verify checksum
                print("Verifying checksum...")
                if verify_md5(tar_path, subset_info['md5']):
                    print("Checksum OK")
                else:
                    print("Checksum mismatch! Re-downloading...")
                    tar_path.unlink()
        
        if not tar_path.exists():
            print(f"\nDownloading {args.subset} ({subset_info['size_gb']:.1f} GB)...")
            print("This may take a while depending on your connection.\n")
            download_file(subset_info['url'], tar_path, desc=tar_filename)
            
            if not args.skip_checksum:
                print("\nVerifying download...")
                if not verify_md5(tar_path, subset_info['md5']):
                    print("ERROR: Checksum verification failed!")
                    sys.exit(1)
                print("Checksum OK")
            else:
                print("Skipping checksum verification")
    
    # Extract
    extracted_dir = raw_dir / 'LibriSpeech'
    if not extracted_dir.exists():
        if tar_path.exists():
            extract_tar(tar_path, raw_dir)
        else:
            print(f"ERROR: {tar_path} not found. Run without --skip_download")
            sys.exit(1)
    else:
        print(f"LibriSpeech already extracted")
    
    # Flatten directory structure
    if not args.skip_flatten:
        print("\nFlattening directory structure...")
        data_dir = output_dir / 'data'
        flatten_librispeech(extracted_dir, data_dir)
    
    # Cleanup
    if not args.keep_tar and tar_path.exists():
        print(f"\nRemoving {tar_filename}...")
        tar_path.unlink()
    
    print("\n" + "="*60)
    print("LibriSpeech download complete!")
    print(f"Data directory: {output_dir / 'data'}")
    print("\nTo train speech enhancer with synthetic reverb:")
    print(f"  python speech_enhancer_train.py \\")
    print(f"    --clean_dir {output_dir / 'data' / 'train' / 'clean'} \\")
    print(f"    --val_clean_dir {output_dir / 'data' / 'val' / 'clean'} \\")
    print(f"    --synthetic_reverb \\")
    print(f"    --epochs 50")
    print("="*60)


if __name__ == '__main__':
    main()

