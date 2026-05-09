"""
Visualize dataset - show sample images from each class to verify labeling.
"""

import os
import matplotlib.pyplot as plt
from PIL import Image
import config

def visualize_dataset():
    """Display sample images from each class with labels."""

    classes = sorted([d for d in os.listdir(config.TRAIN_DIR)
                     if os.path.isdir(os.path.join(config.TRAIN_DIR, d))])

    print(f"Found {len(classes)} classes:")
    for i, cls in enumerate(classes):
        print(f"  {i+1}. {cls}")

    # Create figure with subplots - 2 rows per class (train + val)
    fig, axes = plt.subplots(len(classes), 4, figsize=(16, len(classes)*3))
    fig.suptitle('Dataset Visualization - Sample Images per Class', fontsize=16, fontweight='bold')

    for row, class_name in enumerate(classes):
        # Training images
        train_dir = os.path.join(config.TRAIN_DIR, class_name)
        train_images = [f for f in os.listdir(train_dir)
                       if f.lower().endswith(('.jpg', '.jpeg', '.png'))][:2]

        # Validation images
        val_dir = os.path.join(config.VAL_DIR, class_name)
        val_images = [f for f in os.listdir(val_dir)
                     if f.lower().endswith(('.jpg', '.jpeg', '.png'))][:2]

        # Show training images
        for col, img_file in enumerate(train_images):
            ax = axes[row, col]
            img_path = os.path.join(train_dir, img_file)
            try:
                img = Image.open(img_path)
                ax.imshow(img)
                ax.set_title(f"Train: {class_name}", fontsize=10, fontweight='bold')
                ax.axis('off')
            except Exception as e:
                ax.text(0.5, 0.5, f"Error loading\n{img_file}", ha='center')
                ax.axis('off')

        # Show validation images
        for col, img_file in enumerate(val_images):
            ax = axes[row, col+2]
            img_path = os.path.join(val_dir, img_file)
            try:
                img = Image.open(img_path)
                ax.imshow(img)
                ax.set_title(f"Val: {class_name}", fontsize=10, fontweight='bold', color='green')
                ax.axis('off')
            except Exception as e:
                ax.text(0.5, 0.5, f"Error loading\n{img_file}", ha='center')
                ax.axis('off')

    plt.tight_layout()
    plt.savefig('dataset_visualization.png', dpi=150, bbox_inches='tight')
    print("\nSaved: dataset_visualization.png")
    plt.show()

    # Dataset statistics
    print("\nDataset Statistics:")
    print("="*50)
    print(f"{'Class':<15} {'Train Images':<15} {'Val Images':<15}")
    print("="*50)

    total_train = 0
    total_val = 0

    for class_name in classes:
        train_count = len([f for f in os.listdir(os.path.join(config.TRAIN_DIR, class_name))
                          if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
        val_count = len([f for f in os.listdir(os.path.join(config.VAL_DIR, class_name))
                        if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
        total_train += train_count
        total_val += val_count
        print(f"{class_name:<15} {train_count:<15} {val_count:<15}")

    print("="*50)
    print(f"{'TOTAL':<15} {total_train:<15} {total_val:<15}")
    print(f"\nTotal Images: {total_train + total_val}")

if __name__ == "__main__":
    visualize_dataset()
