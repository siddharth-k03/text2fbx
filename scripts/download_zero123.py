#!/usr/bin/env python3
"""
Download Zero123-XL model from Hugging Face
Shows progress and handles errors gracefully
"""

import os
import sys
from pathlib import Path

def download_zero123_model():
    """Download Zero123-XL model with progress tracking"""
    
    print("="*70)
    print("ZERO123-XL MODEL DOWNLOAD")
    print("="*70)
    print("\nModel: cvlab/zero123-xl")
    print("Size: ~5GB")
    print("Destination: models/zero123-xl/")
    print("\nThis is a one-time download and may take 10-20 minutes.")
    print("="*70 + "\n")
    
    try:
        from huggingface_hub import snapshot_download
        from tqdm.auto import tqdm
        
        # Create models directory
        model_dir = Path("models/zero123-xl")
        model_dir.parent.mkdir(exist_ok=True)
        
        # Check if already downloaded
        if model_dir.exists() and len(list(model_dir.glob("*.bin"))) > 0:
            print(f"✓ Model already exists at {model_dir}")
            print("\nFiles found:")
            for f in sorted(model_dir.glob("*")):
                size_mb = f.stat().st_size / (1024 * 1024)
                print(f"  - {f.name} ({size_mb:.1f} MB)")
            print("\nSkipping download. Delete the directory to re-download.")
            return True
        
        print("Starting download...")
        print("Note: This will download ~5GB of data.\n")
        
        # Download with progress
        snapshot_download(
            repo_id="cvlab/zero123-xl",
            local_dir=str(model_dir),
            local_dir_use_symlinks=False,
            resume_download=True
        )
        
        print("\n" + "="*70)
        print("✓ DOWNLOAD COMPLETE")
        print("="*70)
        
        # List downloaded files
        print(f"\nModel saved to: {model_dir}")
        print("\nDownloaded files:")
        total_size = 0
        for f in sorted(model_dir.glob("*")):
            if f.is_file():
                size_mb = f.stat().st_size / (1024 * 1024)
                total_size += size_mb
                print(f"  - {f.name} ({size_mb:.1f} MB)")
        
        print(f"\nTotal size: {total_size:.1f} MB")
        print("\n✓ Ready to use!")
        return True
        
    except ImportError as e:
        print("\n✗ ERROR: Missing required package")
        print(f"\nPlease install: pip install huggingface_hub tqdm")
        print(f"\nDetails: {e}")
        return False
        
    except Exception as e:
        print(f"\n✗ ERROR: Download failed")
        print(f"\nDetails: {e}")
        print("\nTroubleshooting:")
        print("1. Check your internet connection")
        print("2. Ensure you have ~6GB free disk space")
        print("3. Try again - the download will resume from where it stopped")
        return False


if __name__ == "__main__":
    success = download_zero123_model()
    sys.exit(0 if success else 1)
