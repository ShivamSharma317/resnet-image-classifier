"""Simple CIFAR-10 downloader that organizes by class."""

import os
from datasets import load_dataset
from PIL import Image
import io
from tqdm import tqdm

def download_cifar10():
    """Download and organize CIFAR-10 dataset."""

    print("Downloading CIFAR-10 dataset...")
    dataset = load_dataset('cifar10')

    # Class names for CIFAR-10
    class_names = ['airplane', 'automobile', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck']

    # Create directory structure
    for split in ['train', 'val']:
        split_name = 'train' if split == 'train' else 'test'
        for class_name in class_names:
            class_dir = f'data/{split}/{class_name}'
            os.makedirs(class_dir, exist_ok=True)

    print(f"10 classes: {', '.join(class_names)}\n")

    # Download and save training images (use first 5000 for faster setup)
    print("Processing training data...")
    train_data = dataset['train']
    for idx in tqdm(range(min(5000, len(train_data))), desc="Train"):
        example = train_data[idx]
        image = example['img']
        label = example['label']
        class_name = class_names[label]

        class_dir = f'data/train/{class_name}'
        image_path = os.path.join(class_dir, f'image_{idx}.jpg')
        image.save(image_path)

    # Download and save test images
    print("\nProcessing validation data...")
    test_data = dataset['test']
    for idx in tqdm(range(len(test_data)), desc="Val"):
        example = test_data[idx]
        image = example['img']
        label = example['label']
        class_name = class_names[label]

        class_dir = f'data/val/{class_name}'
        image_path = os.path.join(class_dir, f'image_{idx}.jpg')
        image.save(image_path)

    print("\n[OK] CIFAR-10 downloaded and organized!")
    print(f"  - Training: 5000 images")
    print(f"  - Validation: {len(test_data)} images")
    print(f"  - Classes: {len(class_names)}")

if __name__ == "__main__":
    try:
        download_cifar10()
    except Exception as e:
        print(f"[ERROR] {e}")
        print("\nMake sure you have 'datasets' library: pip install datasets")
