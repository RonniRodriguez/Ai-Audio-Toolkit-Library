#!/usr/bin/env python3
"""
Simple Dataset Downloader (No External Dependencies)
Uses only Python standard library.
"""

import os
import sys
import urllib.request
import zipfile
import tarfile
from pathlib import Path
import shutil

# Progress bar using standard library
class ProgressBar:
    def __init__(self, total, desc="Downloading"):
        self.total = total
        self.current = 0
        self.desc = desc
        self.width = 40
        
    def update(self, amount):
        self.current += amount
        if self.total > 0:
            percent = self.current / self.total
            filled = int(self.width * percent)
            bar = '█' * filled + '░' * (self.width - filled)
            size_mb = self.current / (1024 * 1024)
            total_mb = self.total / (1024 * 1024)
            sys.stdout.write(f'\r{self.desc}: [{bar}] {percent*100:.1f}% ({size_mb:.1f}/{total_mb:.1f} MB)')
            sys.stdout.flush()
    
    def finish(self):
        print()


def download_with_progress(url, output_path, desc="Downloading"):
    """Download a file with progress bar"""
    try:
        # Get file size
        with urllib.request.urlopen(url) as response:
            total_size = int(response.headers.get('Content-Length', 0))
            
            progress = ProgressBar(total_size, desc)
            
            with open(output_path, 'wb') as f:
                block_size = 8192
                while True:
                    buffer = response.read(block_size)
                    if not buffer:
                        break
                    f.write(buffer)
                    progress.update(len(buffer))
            
            progress.finish()
        return True
    except Exception as e:
        print(f"\nError downloading: {e}")
        return False


def extract_file(archive_path, extract_dir):
    """Extract zip or tar.gz file"""
    print(f"Extracting {archive_path.name}...")
    
    if str(archive_path).endswith('.zip'):
        with zipfile.ZipFile(archive_path, 'r') as z:
            z.extractall(extract_dir)
    elif str(archive_path).endswith('.tar.gz') or str(archive_path).endswith('.tgz'):
        with tarfile.open(archive_path, 'r:gz') as t:
            t.extractall(extract_dir)
    elif str(archive_path).endswith('.tar'):
        with tarfile.open(archive_path, 'r') as t:
            t.extractall(extract_dir)
    
    print(f"  ✓ Extracted to {extract_dir}")


# Dataset configurations
DATASETS = {
    'esc50': {
        'name': 'ESC-50 (Sound Classification)',
        'size': '600 MB',
        'url': 'https://github.com/karoldvl/ESC-50/archive/master.zip',
        'filename': 'esc50.zip'
    },
    'gtzan': {
        'name': 'GTZAN Genre Collection',
        'size': '1.2 GB', 
        'url': 'http://opihi.cs.uvic.ca/sound/genres.tar.gz',
        'filename': 'genres.tar.gz'
    },
    'voicebank': {
        'name': 'VoiceBank-DEMAND (Noise Suppression)',
        'size': '10 GB (4 files)',
        'files': [
            ('https://datashare.ed.ac.uk/bitstream/handle/10283/2791/noisy_trainset_28spk_wav.zip', 'noisy_trainset_28spk_wav.zip'),
            ('https://datashare.ed.ac.uk/bitstream/handle/10283/2791/clean_trainset_28spk_wav.zip', 'clean_trainset_28spk_wav.zip'),
            ('https://datashare.ed.ac.uk/bitstream/handle/10283/2791/noisy_testset_wav.zip', 'noisy_testset_wav.zip'),
            ('https://datashare.ed.ac.uk/bitstream/handle/10283/2791/clean_testset_wav.zip', 'clean_testset_wav.zip'),
        ]
    }
}


def download_esc50(output_dir):
    """Download ESC-50 dataset"""
    dataset_dir = output_dir / "esc50"
    dataset_dir.mkdir(parents=True, exist_ok=True)
    
    zip_path = dataset_dir / "esc50.zip"
    
    if not zip_path.exists():
        print(f"\n{'='*60}")
        print("Downloading ESC-50 (~600 MB)")
        print(f"{'='*60}")
        
        success = download_with_progress(
            DATASETS['esc50']['url'],
            zip_path,
            "ESC-50"
        )
        if not success:
            return False
    else:
        print(f"✓ ESC-50 already downloaded")
    
    # Extract
    extract_file(zip_path, dataset_dir)
    
    # Organize for training
    src_audio = dataset_dir / "ESC-50-master" / "audio"
    if src_audio.exists():
        print("  Organizing ESC-50 by category...")
        meta_file = dataset_dir / "ESC-50-master" / "meta" / "esc50.csv"
        
        if meta_file.exists():
            # Read metadata and organize
            organized_dir = dataset_dir / "organized"
            organized_dir.mkdir(exist_ok=True)
            
            with open(meta_file, 'r') as f:
                lines = f.readlines()[1:]  # Skip header
                
            for line in lines:
                parts = line.strip().split(',')
                if len(parts) >= 4:
                    filename = parts[0]
                    category = parts[3]
                    
                    cat_dir = organized_dir / category
                    cat_dir.mkdir(exist_ok=True)
                    
                    src = src_audio / filename
                    dst = cat_dir / filename
                    
                    if src.exists() and not dst.exists():
                        shutil.copy2(src, dst)
    
    print(f"✓ ESC-50 ready at {dataset_dir}")
    return True


def download_gtzan(output_dir):
    """Download GTZAN dataset"""
    dataset_dir = output_dir / "gtzan"
    dataset_dir.mkdir(parents=True, exist_ok=True)
    
    tar_path = dataset_dir / "genres.tar.gz"
    
    if not tar_path.exists():
        print(f"\n{'='*60}")
        print("Downloading GTZAN (~1.2 GB)")
        print(f"{'='*60}")
        
        success = download_with_progress(
            DATASETS['gtzan']['url'],
            tar_path,
            "GTZAN"
        )
        if not success:
            return False
    else:
        print(f"✓ GTZAN already downloaded")
    
    # Extract
    extract_file(tar_path, dataset_dir)
    print(f"✓ GTZAN ready at {dataset_dir}")
    return True


def download_voicebank(output_dir):
    """Download VoiceBank-DEMAND dataset"""
    dataset_dir = output_dir / "voicebank-demand"
    dataset_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"\n{'='*60}")
    print("Downloading VoiceBank-DEMAND (~10 GB total)")
    print(f"{'='*60}")
    
    for url, filename in DATASETS['voicebank']['files']:
        zip_path = dataset_dir / filename
        
        if zip_path.exists():
            print(f"✓ {filename} already downloaded")
            continue
        
        print(f"\nDownloading {filename}...")
        success = download_with_progress(url, zip_path, filename.replace('.zip', ''))
        
        if not success:
            print(f"  ✗ Failed to download {filename}")
            print(f"  Try manually: {url}")
            continue
    
    # Extract all
    print("\nExtracting files...")
    for _, filename in DATASETS['voicebank']['files']:
        zip_path = dataset_dir / filename
        if zip_path.exists():
            folder_name = filename.replace('.zip', '')
            extract_dir = dataset_dir / folder_name
            if not extract_dir.exists():
                extract_file(zip_path, dataset_dir)
    
    # Organize into train/test structure
    print("\nOrganizing dataset...")
    
    train_clean = dataset_dir / "train" / "clean"
    train_noisy = dataset_dir / "train" / "noisy"
    test_clean = dataset_dir / "test" / "clean"
    test_noisy = dataset_dir / "test" / "noisy"
    
    for d in [train_clean, train_noisy, test_clean, test_noisy]:
        d.mkdir(parents=True, exist_ok=True)
    
    # Move files
    mappings = [
        (dataset_dir / "clean_trainset_28spk_wav", train_clean),
        (dataset_dir / "noisy_trainset_28spk_wav", train_noisy),
        (dataset_dir / "clean_testset_wav", test_clean),
        (dataset_dir / "noisy_testset_wav", test_noisy),
    ]
    
    for src_dir, dst_dir in mappings:
        if src_dir.exists():
            count = 0
            for wav in src_dir.glob("*.wav"):
                dst = dst_dir / wav.name
                if not dst.exists():
                    shutil.copy2(wav, dst)
                    count += 1
            if count > 0:
                print(f"  Copied {count} files to {dst_dir.name}")
    
    # Count files
    print(f"\n✓ VoiceBank-DEMAND ready!")
    print(f"  Train clean: {len(list(train_clean.glob('*.wav')))} files")
    print(f"  Train noisy: {len(list(train_noisy.glob('*.wav')))} files")
    print(f"  Test clean: {len(list(test_clean.glob('*.wav')))} files")
    print(f"  Test noisy: {len(list(test_noisy.glob('*.wav')))} files")
    
    return True


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='Download datasets for Audio AI Toolkit')
    parser.add_argument('--choice', type=str, default=None,
                        choices=['1', '2', '3', '4', 'esc50', 'gtzan', 'voicebank', 'all'],
                        help='Dataset choice: 1=ESC-50, 2=ESC-50+GTZAN, 3=VoiceBank, 4=All')
    parser.add_argument('--output', type=str, 
                        default="/Users/ronnirodriguez/Library/Mobile Documents/com~apple~CloudDocs/AI Audio Toolkit Training Data",
                        help='Output directory')
    args = parser.parse_args()
    
    # Output directory (your iCloud path)
    output_dir = Path(args.output)
    
    print("="*60)
    print("Audio AI Toolkit - Dataset Downloader")
    print("="*60)
    print(f"\nOutput directory:\n  {output_dir}")
    print("\nDatasets to download:")
    print("  1. ESC-50 (Sound Classification) - ~600 MB")
    print("  2. GTZAN (Genre/Speech-Music) - ~1.2 GB")
    print("  3. VoiceBank-DEMAND (Noise Suppression) - ~10 GB")
    print("\nTotal: ~12 GB")
    print("="*60)
    
    # Create output directory
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Get choice from args or prompt
    if args.choice:
        choice = args.choice
        if choice == 'esc50':
            choice = '1'
        elif choice == 'gtzan':
            choice = '2'
        elif choice == 'voicebank':
            choice = '3'
        elif choice == 'all':
            choice = '4'
    else:
        print("\nWhat would you like to download?")
        print("  [1] ESC-50 only (~600 MB) - Quick test")
        print("  [2] ESC-50 + GTZAN (~1.8 GB) - Classification models")
        print("  [3] VoiceBank-DEMAND only (~10 GB) - Noise suppression")
        print("  [4] All datasets (~12 GB) - Full training")
        print("  [q] Quit")
        
        choice = input("\nEnter choice [1-4, q]: ").strip().lower()
    
    if choice == 'q':
        print("Cancelled.")
        return
    
    success_count = 0
    
    if choice in ['1', '2', '4']:
        if download_esc50(output_dir):
            success_count += 1
    
    if choice in ['2', '4']:
        if download_gtzan(output_dir):
            success_count += 1
    
    if choice in ['3', '4']:
        if download_voicebank(output_dir):
            success_count += 1
    
    # Summary
    print("\n" + "="*60)
    print("Download Complete!")
    print("="*60)
    print(f"\n✓ {success_count} dataset(s) downloaded to:")
    print(f"  {output_dir}")
    
    print("\n📌 IMPORTANT: Pin files to prevent iCloud eviction:")
    print(f'  cd "{output_dir}"')
    print('  find . -name "*.wav" -exec brctl download {} \\;')
    
    print("\n🚀 Next steps - Training commands:")
    
    if choice in ['1', '2', '4']:
        print(f"""
# Audio Classification (ESC-50)
python audio_classifier_train.py \\
    --task sound_event \\
    --data_dir "{output_dir}/esc50/organized" \\
    --epochs 50""")
    
    if choice in ['2', '4']:
        print(f"""
# Genre Classification (GTZAN)
python audio_classifier_train.py \\
    --task custom \\
    --data_dir "{output_dir}/gtzan/genres" \\
    --epochs 50""")
    
    if choice in ['3', '4']:
        print(f"""
# Noise Suppression (VoiceBank-DEMAND)
python noise_suppressor_train.py \\
    --noisy_dir "{output_dir}/voicebank-demand/train/noisy" \\
    --clean_dir "{output_dir}/voicebank-demand/train/clean" \\
    --val_noisy_dir "{output_dir}/voicebank-demand/test/noisy" \\
    --val_clean_dir "{output_dir}/voicebank-demand/test/clean" \\
    --epochs 100 --amp""")


if __name__ == '__main__':
    main()

