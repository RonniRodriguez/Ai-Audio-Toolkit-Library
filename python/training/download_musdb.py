#!/usr/bin/env python3
"""
Download MUSDB18 dataset for source separation training.

MUSDB18 contains 150 full-length music tracks with isolated stems:
- vocals, drums, bass, other

Usage:
    python download_musdb.py --output_dir ./datasets/musdb18

Note: MUSDB18 requires manual download due to licensing.
This script will guide you through the process.
"""

import argparse
import os
import sys
import zipfile
from pathlib import Path
from urllib.request import urlretrieve
from tqdm import tqdm


class DownloadProgressBar(tqdm):
    def update_to(self, b=1, bsize=1, tsize=None):
        if tsize is not None:
            self.total = tsize
        self.update(b * bsize - self.n)


def download_file(url, output_path, desc=None):
    """Download file with progress bar"""
    with DownloadProgressBar(unit='B', unit_scale=True, miniters=1, desc=desc) as t:
        urlretrieve(url, output_path, reporthook=t.update_to)


def main():
    parser = argparse.ArgumentParser(
        description='Download MUSDB18 dataset for source separation',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    parser.add_argument('--output_dir', type=str, default='./datasets/musdb18',
                        help='Output directory')
    parser.add_argument('--use_hq', action='store_true',
                        help='Download HQ version (WAV instead of MP4/AAC)')
    
    args = parser.parse_args()
    
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("="*60)
    print("MUSDB18 Dataset Download")
    print("="*60)
    print()
    print("MUSDB18 is a dataset of 150 full-length music tracks")
    print("with isolated stems (vocals, drums, bass, other).")
    print()
    print("Due to licensing, automatic download is not available.")
    print()
    print("Please follow these steps:")
    print()
    print("1. Go to: https://zenodo.org/record/1117372")
    print("2. Download 'musdb18.zip' (4.4 GB)")
    print("   OR for HQ version: https://zenodo.org/record/3338373")
    print("   Download 'musdb18hq.zip' (24 GB)")
    print()
    print(f"3. Place the zip file in: {output_dir}")
    print()
    print("4. Run this script again to extract and organize.")
    print("="*60)
    
    # Check if zip exists
    zip_path = output_dir / 'musdb18.zip'
    zip_path_hq = output_dir / 'musdb18hq.zip'
    
    if zip_path_hq.exists():
        print(f"\nFound {zip_path_hq.name}, extracting...")
        extract_musdb(zip_path_hq, output_dir, hq=True)
    elif zip_path.exists():
        print(f"\nFound {zip_path.name}, extracting...")
        extract_musdb(zip_path, output_dir, hq=False)
    else:
        print(f"\nNo zip file found in {output_dir}")
        print("Please download and place it there, then run again.")
        
        # Alternative: Try musdb package
        print("\n" + "-"*60)
        print("ALTERNATIVE: Use musdb Python package")
        print("-"*60)
        print()
        print("You can also use the musdb package which handles download:")
        print()
        print("  pip install musdb")
        print("  python -c \"import musdb; musdb.DB(download=True)\"")
        print()
        print("This will download a smaller 7-second preview version.")
        print("For full tracks, you still need the manual download.")
        
        # Offer to download preview version
        response = input("\nDownload preview version for testing? [y/N]: ")
        if response.lower() == 'y':
            download_preview(output_dir)


def extract_musdb(zip_path, output_dir, hq=False):
    """Extract MUSDB18 zip file"""
    print(f"Extracting {zip_path.name}...")
    
    with zipfile.ZipFile(zip_path, 'r') as zf:
        members = zf.namelist()
        for member in tqdm(members, desc="Extracting"):
            zf.extract(member, output_dir)
    
    print("\nExtraction complete!")
    
    # Organize into train/test
    data_dir = output_dir / 'data'
    data_dir.mkdir(exist_ok=True)
    
    # MUSDB structure: train/ and test/ folders already exist
    musdb_dir = output_dir / ('musdb18hq' if hq else 'musdb18')
    
    if musdb_dir.exists():
        print(f"\nDataset ready at: {musdb_dir}")
        print(f"  Train: {len(list((musdb_dir / 'train').glob('*')))} tracks")
        print(f"  Test: {len(list((musdb_dir / 'test').glob('*')))} tracks")
    
    print("\nTo train source separation:")
    print(f"  python source_separation_train.py \\")
    print(f"    --data_dir {musdb_dir} \\")
    print(f"    --epochs 100")


def download_preview(output_dir):
    """Download MUSDB18 preview version using musdb package"""
    try:
        import musdb
    except ImportError:
        print("Installing musdb package...")
        os.system(f"{sys.executable} -m pip install musdb")
        import musdb
    
    print("\nDownloading MUSDB18 preview (7-second samples)...")
    
    # This downloads the preview version
    db = musdb.DB(root=str(output_dir / 'musdb18-preview'), download=True)
    
    print(f"\nPreview dataset ready!")
    print(f"  Tracks: {len(db)}")
    print(f"  Location: {output_dir / 'musdb18-preview'}")


if __name__ == '__main__':
    main()

