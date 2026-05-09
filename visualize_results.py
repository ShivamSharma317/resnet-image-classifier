"""
Comprehensive results visualization - accuracy, loss, and performance metrics.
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
from sklearn.metrics import confusion_matrix, classification_report, roc_curve, auc
from sklearn.preprocessing import label_binarize
import seaborn as sns

def evaluate_and_visualize():
    """Evaluate model and create comprehensive visualizations."""

    print("Loading model and data...")
    model = load_model(config.MODEL_SAVE_PATH)
    classes = get_class_names()
    num_classes = len(classes)

    transform = transforms.Compose([
        transforms.Resize((config.IMG_SIZE, config.IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=config.MEAN, std=config.STD),
    ])

    # Collect predictions
    all_predictions = []
    all_labels = []
    all_probabilities = []
    correct = 0
    total = 0

    print(f"Evaluating on {num_classes} classes...")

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
                all_probabilities.append(probabilities.cpu().numpy()[0])

                if predicted_idx == class_idx:
                    correct += 1
                total += 1

            except Exception as e:
                pass

    overall_accuracy = 100 * correct / total if total > 0 else 0
    print(f"Overall Accuracy: {overall_accuracy:.2f}%\n")

    # Create comprehensive figure
    fig = plt.figure(figsize=(18, 14))
    gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)

    # 1. Confusion Matrix
    ax1 = fig.add_subplot(gs[0, :2])
    cm = confusion_matrix(all_labels, all_predictions)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax1,
                xticklabels=classes, yticklabels=classes, cbar=True)
    ax1.set_title('Confusion Matrix', fontsize=12, fontweight='bold')
    ax1.set_ylabel('True Label')
    ax1.set_xlabel('Predicted Label')

    # 2. Overall Metrics Box
    ax2 = fig.add_subplot(gs[0, 2])
    ax2.axis('off')
    metrics_text = f"""
OVERALL METRICS
{'='*30}
Accuracy: {overall_accuracy:.2f}%
Total Images: {total}
Correct: {correct}
Incorrect: {total - correct}
Number of Classes: {num_classes}
    """
    ax2.text(0.1, 0.5, metrics_text, fontsize=10, family='monospace',
            verticalalignment='center', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    # 3. Per-class Accuracy
    ax3 = fig.add_subplot(gs[1, 0])
    class_accuracies = []
    class_counts = []
    for class_idx, class_name in enumerate(classes):
        class_mask = np.array(all_labels) == class_idx
        if class_mask.sum() > 0:
            class_acc = 100 * np.sum(np.array(all_predictions)[class_mask] == class_idx) / class_mask.sum()
            class_accuracies.append(class_acc)
            class_counts.append(class_mask.sum())
        else:
            class_accuracies.append(0)
            class_counts.append(0)

    colors = ['green' if acc >= overall_accuracy else 'red' for acc in class_accuracies]
    ax3.barh([c[:12] for c in classes], class_accuracies, color=colors, alpha=0.7)
    ax3.axvline(overall_accuracy, color='blue', linestyle='--', linewidth=2, label='Overall Avg')
    ax3.set_xlabel('Accuracy (%)')
    ax3.set_title('Accuracy per Class', fontweight='bold')
    ax3.set_xlim([0, 100])
    ax3.legend()

    # 4. Images per Class
    ax4 = fig.add_subplot(gs[1, 1])
    ax4.bar([c[:12] for c in classes], class_counts, color='skyblue', alpha=0.7)
    ax4.set_ylabel('Number of Images')
    ax4.set_title('Test Set Size per Class', fontweight='bold')
    ax4.tick_params(axis='x', rotation=45)

    # 5. Prediction Confidence Distribution
    ax5 = fig.add_subplot(gs[1, 2])
    max_probs = np.max(all_probabilities, axis=1)
    ax5.hist(max_probs, bins=20, color='purple', alpha=0.7, edgecolor='black')
    ax5.axvline(np.mean(max_probs), color='red', linestyle='--', linewidth=2,
               label=f'Mean: {np.mean(max_probs):.3f}')
    ax5.set_xlabel('Confidence')
    ax5.set_ylabel('Frequency')
    ax5.set_title('Prediction Confidence Distribution', fontweight='bold')
    ax5.legend()

    # 6. Correct vs Incorrect
    ax6 = fig.add_subplot(gs[2, 0])
    labels_pie = ['Correct', 'Incorrect']
    sizes = [correct, total - correct]
    colors_pie = ['green', 'red']
    ax6.pie(sizes, labels=labels_pie, autopct='%1.1f%%', colors=colors_pie, startangle=90)
    ax6.set_title('Correct vs Incorrect Predictions', fontweight='bold')

    # 7. Top Predictions (most confident)
    ax7 = fig.add_subplot(gs[2, 1])
    max_probs_sorted = np.sort(max_probs)[-10:][::-1]
    ax7.plot(range(1, 11), max_probs_sorted, marker='o', linewidth=2, markersize=8, color='darkgreen')
    ax7.set_xlabel('Rank')
    ax7.set_ylabel('Confidence')
    ax7.set_title('Top 10 Most Confident Predictions', fontweight='bold')
    ax7.grid(True, alpha=0.3)
    ax7.set_ylim([min(max_probs_sorted) - 0.05, 1.05])

    # 8. Misclassification Analysis
    ax8 = fig.add_subplot(gs[2, 2])
    misclassified = np.array(all_predictions) != np.array(all_labels)
    if misclassified.sum() > 0:
        misclass_probs = max_probs[misclassified]
        correct_probs = max_probs[~misclassified]
        ax8.boxplot([correct_probs, misclass_probs], labels=['Correct', 'Incorrect'])
        ax8.set_ylabel('Confidence')
        ax8.set_title('Confidence: Correct vs Incorrect', fontweight='bold')
    ax8.grid(True, alpha=0.3, axis='y')

    plt.suptitle('ResNet50 CIFAR-10 Classification Results', fontsize=16, fontweight='bold', y=0.995)
    plt.savefig('comprehensive_results.png', dpi=150, bbox_inches='tight')
    print("Saved: comprehensive_results.png\n")
    plt.show()

    # Classification Report
    print("DETAILED CLASSIFICATION REPORT")
    print("="*60)
    print(classification_report(all_labels, all_predictions, target_names=classes))

    # Per-class detailed metrics
    print("\nPER-CLASS DETAILED METRICS")
    print("="*80)
    print(f"{'Class':<15} {'Accuracy':<12} {'Precision':<12} {'Recall':<12} {'Count':<8}")
    print("="*80)

    from sklearn.metrics import precision_recall_fscore_support
    precision, recall, f1, support = precision_recall_fscore_support(all_labels, all_predictions, average=None)

    for i, class_name in enumerate(classes):
        print(f"{class_name:<15} {class_accuracies[i]:<12.2f} {precision[i]:<12.3f} {recall[i]:<12.3f} {support[i]:<8}")

if __name__ == "__main__":
    evaluate_and_visualize()
