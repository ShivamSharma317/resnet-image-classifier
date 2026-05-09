"""
Evaluate model on all validation images with visualizations.
"""

import os
import torch
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from torchvision import transforms
import config
from model import load_model
from inference import get_class_names
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns

def evaluate_all():
    """Evaluate model on all validation images with visualizations."""

    print("Loading model and data...")
    model = load_model(config.MODEL_SAVE_PATH)
    classes = get_class_names()
    num_classes = len(classes)

    transform = transforms.Compose([
        transforms.Resize((config.IMG_SIZE, config.IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=config.MEAN, std=config.STD),
    ])

    # Collect all predictions and true labels
    all_predictions = []
    all_labels = []
    correct = 0
    total = 0
    results_by_class = {cls: {'correct': 0, 'total': 0} for cls in classes}

    print(f"Testing {num_classes} classes...\n")

    # Test each class
    for class_idx, class_name in enumerate(classes):
        class_dir = os.path.join(config.VAL_DIR, class_name)
        if not os.path.exists(class_dir):
            continue

        images = [f for f in os.listdir(class_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]

        for img_file in images:
            img_path = os.path.join(class_dir, img_file)
            try:
                image = Image.open(img_path).convert('RGB')
                image_tensor = transform(image).unsqueeze(0).to(config.DEVICE)

                with torch.no_grad():
                    outputs = model(image_tensor)
                    probabilities = torch.softmax(outputs, dim=1)
                    predicted_idx = torch.argmax(probabilities, dim=1).item()

                all_predictions.append(predicted_idx)
                all_labels.append(class_idx)

                if predicted_idx == class_idx:
                    correct += 1
                    results_by_class[class_name]['correct'] += 1
                results_by_class[class_name]['total'] += 1
                total += 1

            except Exception as e:
                print(f"Error processing {img_path}: {e}")

    # Calculate accuracy
    overall_accuracy = 100 * correct / total if total > 0 else 0
    print(f"Overall Accuracy: {overall_accuracy:.2f}% ({correct}/{total})\n")

    # Print per-class accuracy
    print("Accuracy by Class:")
    print("-" * 40)
    for class_name in classes:
        class_correct = results_by_class[class_name]['correct']
        class_total = results_by_class[class_name]['total']
        class_acc = 100 * class_correct / class_total if class_total > 0 else 0
        print(f"{class_name:12s}: {class_acc:6.2f}% ({class_correct}/{class_total})")

    # Create visualizations
    print("\nGenerating visualizations...\n")

    # 1. Accuracy by class (bar chart)
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))

    class_names_short = [c[:10] for c in classes]  # Shorten names for display
    class_accuracies = []
    for class_name in classes:
        class_correct = results_by_class[class_name]['correct']
        class_total = results_by_class[class_name]['total']
        class_acc = 100 * class_correct / class_total if class_total > 0 else 0
        class_accuracies.append(class_acc)

    ax = axes[0, 0]
    colors = ['green' if acc >= overall_accuracy else 'red' for acc in class_accuracies]
    ax.barh(class_names_short, class_accuracies, color=colors, alpha=0.7)
    ax.axvline(overall_accuracy, color='blue', linestyle='--', label=f'Overall: {overall_accuracy:.1f}%')
    ax.set_xlabel('Accuracy (%)')
    ax.set_title('Accuracy per Class')
    ax.legend()
    ax.set_xlim([0, 100])

    # 2. Confusion Matrix
    ax = axes[0, 1]
    cm = confusion_matrix(all_labels, all_predictions)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax, xticklabels=class_names_short, yticklabels=class_names_short, cbar_kws={'label': 'Count'})
    ax.set_title('Confusion Matrix')
    ax.set_ylabel('True Label')
    ax.set_xlabel('Predicted Label')

    # 3. Total predictions per class
    ax = axes[1, 0]
    total_per_class = [results_by_class[c]['total'] for c in classes]
    ax.bar(class_names_short, total_per_class, color='skyblue', alpha=0.7)
    ax.set_ylabel('Number of Images')
    ax.set_title('Validation Set Size per Class')
    ax.tick_params(axis='x', rotation=45)

    # 4. Summary text
    ax = axes[1, 1]
    ax.axis('off')
    summary_text = f"""
EVALUATION SUMMARY
{'='*40}
Total Images Tested: {total}
Overall Accuracy: {overall_accuracy:.2f}%
Correct Predictions: {correct}
Incorrect Predictions: {total - correct}
Number of Classes: {num_classes}

BEST PERFORMING CLASSES:
{chr(10).join([f"  {classes[i]}: {class_accuracies[i]:.1f}%" for i in np.argsort(class_accuracies)[-3:]])}

WORST PERFORMING CLASSES:
{chr(10).join([f"  {classes[i]}: {class_accuracies[i]:.1f}%" for i in np.argsort(class_accuracies)[:3]])}
    """
    ax.text(0.1, 0.5, summary_text, fontsize=11, family='monospace', verticalalignment='center')

    plt.tight_layout()
    plt.savefig('evaluation_results.png', dpi=150, bbox_inches='tight')
    print("Saved: evaluation_results.png")
    plt.show()

    # 5. Sample predictions - show some correct and incorrect predictions
    fig, axes = plt.subplots(2, 5, figsize=(16, 8))
    fig.suptitle('Sample Predictions (Green=Correct, Red=Incorrect)', fontsize=14)

    sample_count = 0
    for class_idx, class_name in enumerate(classes):
        class_dir = os.path.join(config.VAL_DIR, class_name)
        if not os.path.exists(class_dir):
            continue

        images = [f for f in os.listdir(class_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))][:2]

        for img_file in images:
            if sample_count >= 10:
                break

            img_path = os.path.join(class_dir, img_file)
            try:
                image = Image.open(img_path).convert('RGB')
                image_tensor = transform(image).unsqueeze(0).to(config.DEVICE)

                with torch.no_grad():
                    outputs = model(image_tensor)
                    probabilities = torch.softmax(outputs, dim=1)
                    predicted_idx = torch.argmax(probabilities, dim=1).item()
                    confidence = probabilities[0, predicted_idx].item()

                ax = axes[sample_count // 5, sample_count % 5]
                ax.imshow(image)
                is_correct = predicted_idx == class_idx
                color = 'green' if is_correct else 'red'
                title = f"True: {class_name}\nPred: {classes[predicted_idx]}\nConf: {confidence:.2f}"
                ax.set_title(title, color=color, fontweight='bold')
                ax.axis('off')

                sample_count += 1

            except Exception as e:
                pass

    plt.tight_layout()
    plt.savefig('sample_predictions.png', dpi=150, bbox_inches='tight')
    print("Saved: sample_predictions.png")
    plt.show()

    print("\nEvaluation complete!")

if __name__ == "__main__":
    evaluate_all()
