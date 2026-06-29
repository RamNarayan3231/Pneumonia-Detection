#!/usr/bin/env python3
"""
setup_dataset.py
----------------
Helper script to download the Chest X-Ray dataset from Kaggle.

Usage:
    python setup_dataset.py

Prerequisites:
    1. pip install kaggle
    2. Place kaggle.json in ~/.kaggle/  (get from kaggle.com → Account → Create API Token)
"""

import os
import sys
import subprocess
import zipfile


def check_kaggle():
    """Check if kaggle CLI is available."""
    try:
        import kaggle
        return True
    except ImportError:
        print("❌ 'kaggle' package not found.")
        print("   Install with: pip install kaggle")
        return False


def check_credentials():
    """Check if kaggle.json exists."""
    cred_path = os.path.expanduser("~/.kaggle/kaggle.json")
    if not os.path.exists(cred_path):
        print("❌ Kaggle credentials not found at ~/.kaggle/kaggle.json")
        print("\nTo get your API token:")
        print("  1. Go to https://www.kaggle.com/settings/account")
        print("  2. Scroll to 'API' section → 'Create New API Token'")
        print("  3. Move the downloaded kaggle.json to ~/.kaggle/")
        print("  4. chmod 600 ~/.kaggle/kaggle.json")
        return False
    return True


def download_dataset():
    """Download Kaggle Chest X-Ray dataset."""
    data_dir = os.path.join(os.path.dirname(__file__), "data")
    os.makedirs(data_dir, exist_ok=True)

    print("📥 Downloading Chest X-Ray dataset from Kaggle...")
    print("   Dataset: paultimothymooney/chest-xray-pneumonia")
    print("   Size: ~1.1 GB")
    print()

    result = subprocess.run(
        ["kaggle", "datasets", "download",
         "-d", "paultimothymooney/chest-xray-pneumonia",
         "-p", data_dir],
        capture_output=False
    )

    if result.returncode != 0:
        print("❌ Download failed. Check your internet connection and credentials.")
        sys.exit(1)

    # Unzip
    zip_path = os.path.join(data_dir, "chest-xray-pneumonia.zip")
    if os.path.exists(zip_path):
        print("\n📦 Extracting dataset...")
        with zipfile.ZipFile(zip_path, "r") as z:
            z.extractall(data_dir)
        os.remove(zip_path)
        print("✅ Dataset extracted to ./data/chest_xray/")
    else:
        print("⚠️ Zip file not found — check download completed.")

    # Verify structure
    expected = [
        os.path.join(data_dir, "chest_xray", "train", "NORMAL"),
        os.path.join(data_dir, "chest_xray", "train", "PNEUMONIA"),
        os.path.join(data_dir, "chest_xray", "test", "NORMAL"),
        os.path.join(data_dir, "chest_xray", "test", "PNEUMONIA"),
    ]
    all_ok = all(os.path.isdir(p) for p in expected)

    if all_ok:
        print("\n✅ Dataset structure verified!")
        # Count images
        for split in ["train", "val", "test"]:
            for cls in ["NORMAL", "PNEUMONIA"]:
                path = os.path.join(data_dir, "chest_xray", split, cls)
                if os.path.isdir(path):
                    count = len([f for f in os.listdir(path)
                                 if f.lower().endswith((".jpeg", ".jpg", ".png"))])
                    print(f"   {split:8s}/{cls:10s}: {count:5d} images")
        print("\n🚀 Now train the model:")
        print("   cd backend && python train.py --model resnet50 --epochs 20")
    else:
        print("\n⚠️  Some expected directories are missing. Check the extracted structure.")


if __name__ == "__main__":
    print("="*55)
    print("  🩺  PneumoScan — Dataset Setup")
    print("="*55)
    print()

    if not check_kaggle():
        sys.exit(1)
    if not check_credentials():
        sys.exit(1)

    download_dataset()
