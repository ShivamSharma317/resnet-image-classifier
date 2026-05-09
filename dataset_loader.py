"""
Dataset downloader from Kaggle and HuggingFace.
Supports downloading and organizing image datasets.
"""

import os
import zipfile
import shutil
from pathlib import Path
import config

def setup_kaggle():
    """Setup Kaggle API credentials."""
    kaggle_dir = Path.home() / '.kaggle'
    kaggle_json = kaggle_dir / 'kaggle.json'

    if not kaggle_json.exists():
        print("\n" + "="*60)
        print("KAGGLE SETUP REQUIRED")
        print("="*60)
        print("\n1. Go to https://www.kaggle.com/settings/account")
        print("2. Click 'Create New API Token' (downloads kaggle.json)")
        print("3. Place kaggle.json in:", kaggle_dir)
        print("\n" + "="*60 + "\n")
        return False
    return True

def download_kaggle_dataset(dataset_name, extract_dir=None):
    """
    Download a dataset from Kaggle.

    Args:
        dataset_name: Kaggle dataset name (e.g., 'username/dataset-name')
        extract_dir: Directory to extract dataset (default: data/)

    Example:
        download_kaggle_dataset('fruits-360/fruits-360')
    """
    if not setup_kaggle():
        print("Please setup Kaggle credentials first!")
        return False

    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
    except ImportError:
        print("Kaggle not installed. Run: pip install kaggle")
        return False

    extract_dir = extract_dir or config.DATA_DIR
    os.makedirs(extract_dir, exist_ok=True)

    print(f"\nDownloading {dataset_name}...")

    api = KaggleApi()
    api.authenticate()
    api.dataset_download_files(dataset_name, path=extract_dir, unzip=True)

    print(f"[OK] Downloaded to {extract_dir}")
    return True

def download_huggingface_dataset(dataset_id, split='train', extract_dir=None):
    """
    Download a dataset from HuggingFace Datasets.

    Args:
        dataset_id: HuggingFace dataset ID (e.g., 'cifar10', 'food101')
        split: Dataset split ('train', 'validation', 'test')
        extract_dir: Directory to extract dataset

    Example:
        download_huggingface_dataset('cifar10', split='train')
    """
    try:
        from datasets import load_dataset
    except ImportError:
        print("HuggingFace datasets not installed. Run: pip install datasets")
        return False

    extract_dir = extract_dir or config.DATA_DIR
    os.makedirs(extract_dir, exist_ok=True)

    print(f"\nDownloading {dataset_id} ({split} split)...")

    dataset = load_dataset(dataset_id, split=split)

    # Save images organized by label
    label_dir = os.path.join(extract_dir, split)
    os.makedirs(label_dir, exist_ok=True)

    for idx, example in enumerate(dataset):
        if 'image' in example:
            image = example['image']
            label = example.get('label', 'unknown')
            label_name = dataset.features['label'].names[label] if hasattr(dataset.features['label'], 'names') else str(label)

            class_dir = os.path.join(label_dir, str(label_name))
            os.makedirs(class_dir, exist_ok=True)

            image_path = os.path.join(class_dir, f'image_{idx}.jpg')
            image.save(image_path)

    print(f"[OK] Downloaded to {extract_dir}")
    return True

def organize_dataset(source_dir, target_dir=None, train_ratio=0.8, val_ratio=0.1):
    """
    Organize a flat dataset into train/val/test folders.

    Args:
        source_dir: Source directory with class subfolders
        target_dir: Target directory (default: data/)
        train_ratio: Ratio for training (default: 0.8)
        val_ratio: Ratio for validation (default: 0.1)

    Example:
        organize_dataset('downloaded_dataset/', train_ratio=0.7, val_ratio=0.15)
    """
    target_dir = target_dir or config.DATA_DIR

    print(f"Organizing dataset from {source_dir}...")

    train_dir = os.path.join(target_dir, 'train')
    val_dir = os.path.join(target_dir, 'val')
    test_dir = os.path.join(target_dir, 'test')

    for split_dir in [train_dir, val_dir, test_dir]:
        os.makedirs(split_dir, exist_ok=True)

    # Get all classes
    classes = [d for d in os.listdir(source_dir) if os.path.isdir(os.path.join(source_dir, d))]

    for class_name in classes:
        class_dir = os.path.join(source_dir, class_name)
        images = [f for f in os.listdir(class_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))]

        # Create class directories in split folders
        for split_dir in [train_dir, val_dir, test_dir]:
            os.makedirs(os.path.join(split_dir, class_name), exist_ok=True)

        # Split images
        n_images = len(images)
        n_train = int(n_images * train_ratio)
        n_val = int(n_images * val_ratio)

        for i, img in enumerate(images):
            src = os.path.join(class_dir, img)

            if i < n_train:
                dst = os.path.join(train_dir, class_name, img)
            elif i < n_train + n_val:
                dst = os.path.join(val_dir, class_name, img)
            else:
                dst = os.path.join(test_dir, class_name, img)

            shutil.copy2(src, dst)

        print(f"  {class_name}: {n_train} train, {n_val} val, {n_images - n_train - n_val} test")

    print(f"✓ Dataset organized in {target_dir}")

if __name__ == "__main__":
    print("Dataset Downloader - Usage Examples:")
    print("\n1. Download from Kaggle:")
    print("   python dataset_loader.py kaggle fruits-360/fruits-360")
    print("\n2. Download from HuggingFace:")
    print("   python dataset_loader.py huggingface cifar10")
    print("\n3. Organize dataset:")
    print("   python dataset_loader.py organize ./my_dataset")
