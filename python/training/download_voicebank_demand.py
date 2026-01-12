#!/usr/bin/env python3
"""
VoiceBank-DEMAND Dataset Downloader and Preprocessor

The VoiceBank-DEMAND dataset is a standard benchmark for speech enhancement.
It contains:
- 28 speakers from Voice Bank corpus
- Mixed with DEMAND noise at 4 SNR levels (0, 5, 10, 15 dB)
- ~11,500 training utterances, ~824 test utterances

Dataset paper: "Investigating RNN-based speech enhancement methods for 
noise-robust Text-to-Speech" (Valentini-Botinhao et al., 2016)

Usage:
    python download_voicebank_demand.py --output_dir ./data/voicebank-demand

Note: Total download size is approximately 10GB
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

# Dataset URLs (University of Edinburgh DataShare)
DATASET_URLS = {
    "noisy_trainset_28spk_wav": "https://datashare.ed.ac.uk/bitstream/handle/10283/2791/noisy_trainset_28spk_wav.zip",
    "clean_trainset_28spk_wav": "https://datashare.ed.ac.uk/bitstream/handle/10283/2791/clean_trainset_28spk_wav.zip",
    "noisy_testset_wav": "https://datashare.ed.ac.uk/bitstream/handle/10283/2791/noisy_testset_wav.zip",
    "clean_testset_wav": "https://datashare.ed.ac.uk/bitstream/handle/10283/2791/clean_testset_wav.zip",
}

# Alternative mirror (if Edinburgh is slow)
ALTERNATIVE_URLS = {
    "noisy_trainset_28spk_wav": "https://datashare.is.ed.ac.uk/bitstream/handle/10283/2791/noisy_trainset_28spk_wav.zip",
    "clean_trainset_28spk_wav": "https://datashare.is.ed.ac.uk/bitstream/handle/10283/2791/clean_trainset_28spk_wav.zip",
    "noisy_testset_wav": "https://datashare.is.ed.ac.uk/bitstream/handle/10283/2791/noisy_testset_wav.zip",
    "clean_testset_wav": "https://datashare.is.ed.ac.uk/bitstream/handle/10283/2791/clean_testset_wav.zip",
}


class DownloadProgressBar(tqdm):
    """Progress bar for urllib downloads"""
    def update_to(self, b=1, bsize=1, tsize=None):
        if tsize is not None:
            self.total = tsize
        self.update(b * bsize - self.n)


def download_file(url, output_path, desc="Downloading"):
    """Download a file with progress bar"""
    try:
        with DownloadProgressBar(unit='B', unit_scale=True, miniters=1, desc=desc) as t:
            urllib.request.urlretrieve(url, output_path, reporthook=t.update_to)
        return True
    except Exception as e:
        print(f"Error downloading {url}: {e}")
        return False


def extract_zip(zip_path, extract_dir):
    """Extract a zip file"""
    print(f"Extracting {zip_path.name}...")
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall(extract_dir)


def organize_dataset(raw_dir, output_dir):
    """Organize the extracted files into train/test splits"""
    output_dir = Path(output_dir)
    raw_dir = Path(raw_dir)
    
    # Create output directories
    train_clean = output_dir / "train" / "clean"
    train_noisy = output_dir / "train" / "noisy"
    test_clean = output_dir / "test" / "clean"
    test_noisy = output_dir / "test" / "noisy"
    
    for d in [train_clean, train_noisy, test_clean, test_noisy]:
        d.mkdir(parents=True, exist_ok=True)
    
    # Move training files
    print("Organizing training files...")
    clean_train_src = raw_dir / "clean_trainset_28spk_wav"
    noisy_train_src = raw_dir / "noisy_trainset_28spk_wav"
    
    if clean_train_src.exists():
        for f in tqdm(list(clean_train_src.glob("*.wav")), desc="Clean train"):
            shutil.copy2(f, train_clean / f.name)
    
    if noisy_train_src.exists():
        for f in tqdm(list(noisy_train_src.glob("*.wav")), desc="Noisy train"):
            shutil.copy2(f, train_noisy / f.name)
    
    # Move test files
    print("Organizing test files...")
    clean_test_src = raw_dir / "clean_testset_wav"
    noisy_test_src = raw_dir / "noisy_testset_wav"
    
    if clean_test_src.exists():
        for f in tqdm(list(clean_test_src.glob("*.wav")), desc="Clean test"):
            shutil.copy2(f, test_clean / f.name)
    
    if noisy_test_src.exists():
        for f in tqdm(list(noisy_test_src.glob("*.wav")), desc="Noisy test"):
            shutil.copy2(f, test_noisy / f.name)
    
    # Print statistics
    print("\n" + "="*50)
    print("Dataset Statistics:")
    print("="*50)
    print(f"Training - Clean: {len(list(train_clean.glob('*.wav')))} files")
    print(f"Training - Noisy: {len(list(train_noisy.glob('*.wav')))} files")
    print(f"Test - Clean: {len(list(test_clean.glob('*.wav')))} files")
    print(f"Test - Noisy: {len(list(test_noisy.glob('*.wav')))} files")
    print("="*50)
    
    return {
        "train_clean": str(train_clean),
        "train_noisy": str(train_noisy),
        "test_clean": str(test_clean),
        "test_noisy": str(test_noisy),
    }


def verify_dataset(data_dirs):
    """Verify that clean and noisy files match"""
    print("\nVerifying dataset integrity...")
    
    for split in ["train", "test"]:
        clean_dir = Path(data_dirs[f"{split}_clean"])
        noisy_dir = Path(data_dirs[f"{split}_noisy"])
        
        clean_files = set(f.name for f in clean_dir.glob("*.wav"))
        noisy_files = set(f.name for f in noisy_dir.glob("*.wav"))
        
        if clean_files != noisy_files:
            missing_in_noisy = clean_files - noisy_files
            missing_in_clean = noisy_files - clean_files
            
            if missing_in_noisy:
                print(f"Warning: {len(missing_in_noisy)} files in clean but not in noisy ({split})")
            if missing_in_clean:
                print(f"Warning: {len(missing_in_clean)} files in noisy but not in clean ({split})")
        else:
            print(f"✓ {split.capitalize()} split: {len(clean_files)} matched pairs")
    
    return True


def create_training_config(data_dirs, output_dir):
    """Create a config file for training"""
    config_path = Path(output_dir) / "dataset_config.py"
    
    config_content = f'''"""
VoiceBank-DEMAND Dataset Configuration
Auto-generated by download_voicebank_demand.py
"""

# Dataset paths
TRAIN_CLEAN_DIR = "{data_dirs['train_clean']}"
TRAIN_NOISY_DIR = "{data_dirs['train_noisy']}"
TEST_CLEAN_DIR = "{data_dirs['test_clean']}"
TEST_NOISY_DIR = "{data_dirs['test_noisy']}"

# Audio parameters (VoiceBank-DEMAND uses 48kHz, we resample to 16kHz)
SAMPLE_RATE = 16000
ORIGINAL_SAMPLE_RATE = 48000

# Training parameters (recommended for this dataset)
BATCH_SIZE = 16
SEGMENT_LENGTH = 2.0  # seconds
NUM_EPOCHS = 100
LEARNING_RATE = 1e-3

# Mel spectrogram parameters
N_FFT = 512
HOP_LENGTH = 160
N_MELS = 80
'''
    
    with open(config_path, 'w') as f:
        f.write(config_content)
    
    print(f"\nConfiguration saved to: {config_path}")
    return config_path


def main():
    parser = argparse.ArgumentParser(
        description='Download and prepare VoiceBank-DEMAND dataset',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Download to default location
    python download_voicebank_demand.py
    
    # Download to specific directory
    python download_voicebank_demand.py --output_dir /data/voicebank
    
    # Skip download (if already downloaded)
    python download_voicebank_demand.py --skip_download --raw_dir ./downloads
        """
    )
    
    parser.add_argument('--output_dir', type=str, default='./data/voicebank-demand',
                        help='Output directory for organized dataset')
    parser.add_argument('--raw_dir', type=str, default='./downloads',
                        help='Directory for raw downloaded files')
    parser.add_argument('--skip_download', action='store_true',
                        help='Skip download (use existing files in raw_dir)')
    parser.add_argument('--keep_raw', action='store_true',
                        help='Keep raw downloaded files after extraction')
    parser.add_argument('--use_alternative', action='store_true',
                        help='Use alternative download mirror')
    
    args = parser.parse_args()
    
    raw_dir = Path(args.raw_dir)
    output_dir = Path(args.output_dir)
    
    raw_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    urls = ALTERNATIVE_URLS if args.use_alternative else DATASET_URLS
    
    print("="*60)
    print("VoiceBank-DEMAND Dataset Downloader")
    print("="*60)
    print(f"Output directory: {output_dir.absolute()}")
    print(f"Raw downloads: {raw_dir.absolute()}")
    print("="*60 + "\n")
    
    # Download files
    if not args.skip_download:
        print("Downloading dataset files (this may take a while)...\n")
        
        for name, url in urls.items():
            zip_path = raw_dir / f"{name}.zip"
            
            if zip_path.exists():
                print(f"✓ {name}.zip already exists, skipping download")
                continue
            
            print(f"\nDownloading {name}...")
            success = download_file(url, zip_path, desc=name)
            
            if not success:
                # Try alternative URL
                if not args.use_alternative:
                    print("Trying alternative mirror...")
                    success = download_file(ALTERNATIVE_URLS[name], zip_path, desc=name)
                
                if not success:
                    print(f"ERROR: Failed to download {name}")
                    print("Please try:")
                    print("  1. Check your internet connection")
                    print("  2. Try --use_alternative flag")
                    print("  3. Manually download from: https://datashare.ed.ac.uk/handle/10283/2791")
                    sys.exit(1)
    
    # Extract files
    print("\n" + "="*60)
    print("Extracting files...")
    print("="*60 + "\n")
    
    for name in urls.keys():
        zip_path = raw_dir / f"{name}.zip"
        extract_dir = raw_dir / name
        
        if extract_dir.exists():
            print(f"✓ {name} already extracted, skipping")
            continue
        
        if zip_path.exists():
            extract_zip(zip_path, raw_dir)
    
    # Organize dataset
    print("\n" + "="*60)
    print("Organizing dataset...")
    print("="*60 + "\n")
    
    data_dirs = organize_dataset(raw_dir, output_dir)
    
    # Verify dataset
    verify_dataset(data_dirs)
    
    # Create config
    create_training_config(data_dirs, output_dir)
    
    # Cleanup
    if not args.keep_raw:
        print("\nCleaning up raw files...")
        # Keep zip files but remove extracted folders
        for name in urls.keys():
            extract_dir = raw_dir / name
            if extract_dir.exists():
                shutil.rmtree(extract_dir)
                print(f"  Removed {extract_dir}")
    
    # Print next steps
    print("\n" + "="*60)
    print("✓ Dataset ready!")
    print("="*60)
    print("\nNext steps:")
    print(f"  1. Train the model:")
    print(f"     python noise_suppressor_train.py \\")
    print(f"         --noisy_dir {data_dirs['train_noisy']} \\")
    print(f"         --clean_dir {data_dirs['train_clean']} \\")
    print(f"         --epochs 100")
    print(f"\n  2. Or use the config file:")
    print(f"     python noise_suppressor_train.py --config {output_dir}/dataset_config.py")
    print("="*60 + "\n")


if __name__ == '__main__':
    main()



