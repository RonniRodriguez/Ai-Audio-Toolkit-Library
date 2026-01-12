#!/usr/bin/env python3
"""
Download All Datasets for Audio AI Toolkit Training

This script downloads all required datasets for training the various AI models.

Datasets:
1. VoiceBank-DEMAND (Noise Suppression) - ~10GB
2. MUSDB18 (Music Separation) - ~4.4GB
3. Ballroom (Beat Detection) - ~700MB
4. GiantSteps Key (Key Detection) - ~2.5GB
5. ESC-50 (Audio Classification) - ~600MB
6. GTZAN (Speech/Music Classification) - ~1.2GB

Usage:
    python download_all_datasets.py --output_dir ./data

    # Download specific datasets only
    python download_all_datasets.py --datasets voicebank esc50
"""

import argparse
import os
import sys
import urllib.request
import zipfile
import tarfile
from pathlib import Path
import shutil
from tqdm import tqdm


class DownloadProgressBar(tqdm):
    def update_to(self, b=1, bsize=1, tsize=None):
        if tsize is not None:
            self.total = tsize
        self.update(b * bsize - self.n)


def download_file(url, output_path, desc="Downloading"):
    try:
        with DownloadProgressBar(unit='B', unit_scale=True, miniters=1, desc=desc) as t:
            urllib.request.urlretrieve(url, output_path, reporthook=t.update_to)
        return True
    except Exception as e:
        print(f"Error downloading {url}: {e}")
        return False


DATASETS = {
    'voicebank': {
        'name': 'VoiceBank-DEMAND (Noise Suppression)',
        'size': '~10GB',
        'script': 'download_voicebank_demand.py'
    },
    'musdb18': {
        'name': 'MUSDB18 (Music Separation)',
        'size': '~4.4GB',
        'url': 'https://zenodo.org/record/1117372/files/musdb18.zip',
        'extract': True
    },
    'ballroom': {
        'name': 'Ballroom (Beat Detection)',
        'size': '~700MB',
        'url': 'http://mtg.upf.edu/ismir2004/contest/tempoContest/data1.tar.gz',
        'annotations_url': 'http://mtg.upf.edu/ismir2004/contest/tempoContest/annotations.tar.gz',
        'extract': True
    },
    'giantsteps_key': {
        'name': 'GiantSteps Key Dataset',
        'size': '~2.5GB',
        'info': 'Manual download from: https://github.com/GiantSteps/giantsteps-key-dataset'
    },
    'esc50': {
        'name': 'ESC-50 (Sound Classification)',
        'size': '~600MB',
        'url': 'https://github.com/karoldvl/ESC-50/archive/master.zip',
        'extract': True
    },
    'gtzan': {
        'name': 'GTZAN (Genre/Speech-Music)',
        'size': '~1.2GB',
        'url': 'http://opihi.cs.uvic.ca/sound/genres.tar.gz',
        'extract': True
    },
    'ravdess': {
        'name': 'RAVDESS (Emotion Recognition)',
        'size': '~3GB',
        'info': 'Download from: https://zenodo.org/record/1188976'
    }
}


def download_esc50(output_dir):
    """Download ESC-50 dataset"""
    print("\n" + "="*60)
    print("Downloading ESC-50 (Environmental Sound Classification)")
    print("="*60)
    
    output_dir = Path(output_dir) / "esc50"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    zip_path = output_dir / "esc50.zip"
    
    if not zip_path.exists():
        success = download_file(
            DATASETS['esc50']['url'],
            zip_path,
            "ESC-50"
        )
        if not success:
            return False
    
    # Extract
    print("Extracting...")
    with zipfile.ZipFile(zip_path, 'r') as z:
        z.extractall(output_dir)
    
    print(f"✓ ESC-50 downloaded to {output_dir}")
    return True


def download_gtzan(output_dir):
    """Download GTZAN dataset"""
    print("\n" + "="*60)
    print("Downloading GTZAN Genre Dataset")
    print("="*60)
    
    output_dir = Path(output_dir) / "gtzan"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    tar_path = output_dir / "genres.tar.gz"
    
    if not tar_path.exists():
        success = download_file(
            DATASETS['gtzan']['url'],
            tar_path,
            "GTZAN"
        )
        if not success:
            return False
    
    # Extract
    print("Extracting...")
    with tarfile.open(tar_path, 'r:gz') as t:
        t.extractall(output_dir)
    
    print(f"✓ GTZAN downloaded to {output_dir}")
    return True


def download_ballroom(output_dir):
    """Download Ballroom dataset"""
    print("\n" + "="*60)
    print("Downloading Ballroom Dataset (Beat Detection)")
    print("="*60)
    
    output_dir = Path(output_dir) / "ballroom"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Download audio
    audio_tar = output_dir / "data1.tar.gz"
    if not audio_tar.exists():
        success = download_file(
            DATASETS['ballroom']['url'],
            audio_tar,
            "Ballroom Audio"
        )
        if not success:
            return False
    
    # Download annotations
    ann_tar = output_dir / "annotations.tar.gz"
    if not ann_tar.exists():
        success = download_file(
            DATASETS['ballroom']['annotations_url'],
            ann_tar,
            "Ballroom Annotations"
        )
    
    # Extract
    print("Extracting...")
    with tarfile.open(audio_tar, 'r:gz') as t:
        t.extractall(output_dir)
    
    if ann_tar.exists():
        with tarfile.open(ann_tar, 'r:gz') as t:
            t.extractall(output_dir)
    
    print(f"✓ Ballroom downloaded to {output_dir}")
    return True


def print_manual_instructions():
    """Print instructions for datasets requiring manual download"""
    print("\n" + "="*60)
    print("DATASETS REQUIRING MANUAL DOWNLOAD")
    print("="*60)
    
    print("""
1. MUSDB18 (Music Separation) - ~4.4GB
   URL: https://zenodo.org/record/1117372
   Download: musdb18.zip
   Extract to: data/musdb18/

2. GiantSteps Key Dataset - ~2.5GB
   URL: https://github.com/GiantSteps/giantsteps-key-dataset
   Clone and follow instructions

3. RAVDESS (Emotion Recognition) - ~3GB
   URL: https://zenodo.org/record/1188976
   Download all files and extract to: data/ravdess/

4. VoiceBank-DEMAND (Noise Suppression) - ~10GB
   Run: python download_voicebank_demand.py --output_dir data/voicebank-demand
""")


def main():
    parser = argparse.ArgumentParser(description='Download datasets for Audio AI Toolkit')
    parser.add_argument('--output_dir', type=str, default='./data',
                        help='Output directory for datasets')
    parser.add_argument('--datasets', nargs='+', 
                        choices=['voicebank', 'musdb18', 'ballroom', 'giantsteps_key', 
                                'esc50', 'gtzan', 'ravdess', 'all'],
                        default=['all'],
                        help='Datasets to download')
    args = parser.parse_args()
    
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("="*60)
    print("Audio AI Toolkit - Dataset Downloader")
    print("="*60)
    print(f"Output directory: {output_dir.absolute()}")
    
    if 'all' in args.datasets:
        datasets_to_download = list(DATASETS.keys())
    else:
        datasets_to_download = args.datasets
    
    print(f"\nDatasets to download: {', '.join(datasets_to_download)}")
    
    # Show what will be downloaded
    total_size = 0
    print("\nDataset summary:")
    for ds in datasets_to_download:
        info = DATASETS[ds]
        print(f"  - {info['name']}: {info['size']}")
    
    input("\nPress Enter to continue (Ctrl+C to cancel)...")
    
    # Download each dataset
    for ds in datasets_to_download:
        if ds == 'voicebank':
            print("\n" + "="*60)
            print("VoiceBank-DEMAND")
            print("="*60)
            print("Run separately: python download_voicebank_demand.py")
        
        elif ds == 'esc50':
            download_esc50(output_dir)
        
        elif ds == 'gtzan':
            download_gtzan(output_dir)
        
        elif ds == 'ballroom':
            download_ballroom(output_dir)
        
        elif ds in ['musdb18', 'giantsteps_key', 'ravdess']:
            print(f"\n{DATASETS[ds]['name']} requires manual download.")
    
    # Print manual download instructions
    print_manual_instructions()
    
    print("\n" + "="*60)
    print("Download complete!")
    print("="*60)
    print(f"\nDatasets saved to: {output_dir.absolute()}")
    print("\nNext steps:")
    print("1. Complete any manual downloads listed above")
    print("2. Run training scripts for each model:")
    print("   - python noise_suppressor_train.py ...")
    print("   - python beat_detector_train.py ...")
    print("   - python key_detector_train.py ...")
    print("   - python audio_classifier_train.py ...")
    print("   - python separator_train.py ...")
    print("   - python auto_eq_train.py ...")


if __name__ == '__main__':
    main()



