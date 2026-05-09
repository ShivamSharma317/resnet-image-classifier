"""Create sample images for testing."""

import os
from PIL import Image, ImageDraw
import random

def create_sample_data():
    """Create synthetic sample images in train/val folders."""

    # Create directories
    for split in ['train', 'val']:
        for class_name in ['cat', 'dog', 'bird']:
            class_dir = f'data/{split}/{class_name}'
            os.makedirs(class_dir, exist_ok=True)

    print("Creating sample images...")

    # Create sample images
    for split in ['train', 'val']:
        for class_name in ['cat', 'dog', 'bird']:
            class_dir = f'data/{split}/{class_name}'

            # Create 20 images per class
            num_images = 20 if split == 'train' else 5

            for i in range(num_images):
                # Create random image
                img = Image.new('RGB', (224, 224), color=(random.randint(0, 255), random.randint(0, 255), random.randint(0, 255)))
                draw = ImageDraw.Draw(img)

                # Add text
                draw.text((50, 100), class_name.upper(), fill='white')

                # Save image
                img_path = os.path.join(class_dir, f'image_{i}.jpg')
                img.save(img_path)

    print("\nSample data created!")
    print("  - data/train/ (60 images)")
    print("  - data/val/ (15 images)")
    print("\nYou can now run: python train.py")

if __name__ == "__main__":
    create_sample_data()
