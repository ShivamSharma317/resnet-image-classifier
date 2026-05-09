import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
import os
import config
from model import load_model

def get_class_names(data_dir=config.TRAIN_DIR):
    """Get class names from data directory."""
    classes = sorted([d for d in os.listdir(data_dir) if os.path.isdir(os.path.join(data_dir, d))])
    return classes

def predict_image(image_path, model_path=config.MODEL_SAVE_PATH, top_k=5):
    """Predict class for a single image."""

    # Load model
    model = load_model(model_path)

    # Load and preprocess image
    image = Image.open(image_path).convert('RGB')
    transform = transforms.Compose([
        transforms.Resize((config.IMG_SIZE, config.IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=config.MEAN, std=config.STD),
    ])
    image_tensor = transform(image).unsqueeze(0).to(config.DEVICE)

    # Predict
    with torch.no_grad():
        outputs = model(image_tensor)
        probabilities = F.softmax(outputs, dim=1)

    # Get top-k predictions
    top_probs, top_indices = torch.topk(probabilities, min(top_k, len(probabilities[0])))

    # Get class names from data directory
    classes = get_class_names()

    results = []
    for prob, idx in zip(top_probs[0], top_indices[0]):
        class_idx = idx.item()
        if class_idx < len(classes):
            results.append({
                'class': classes[class_idx],
                'probability': prob.item()
            })

    return results

def batch_predict(image_dir, model_path=config.MODEL_SAVE_PATH):
    """Predict classes for all images in a directory."""
    from pathlib import Path

    model = load_model(model_path)
    transform = transforms.Compose([
        transforms.Resize((config.IMG_SIZE, config.IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=config.MEAN, std=config.STD),
    ])

    classes = get_class_names()
    results = {}

    for img_file in os.listdir(image_dir):
        if img_file.endswith(('.jpg', '.jpeg', '.png')):
            img_path = os.path.join(image_dir, img_file)
            image = Image.open(img_path).convert('RGB')
            image_tensor = transform(image).unsqueeze(0).to(config.DEVICE)

            with torch.no_grad():
                outputs = model(image_tensor)
                probabilities = F.softmax(outputs, dim=1)
                predicted_idx = torch.argmax(probabilities, dim=1).item()
                confidence = probabilities[0, predicted_idx].item()

            results[img_file] = {
                'class': classes[predicted_idx] if predicted_idx < len(classes) else predicted_idx,
                'confidence': confidence
            }

    return results

if __name__ == "__main__":
    import os
    
    val_dir = config.VAL_DIR
    if not os.path.exists(val_dir):
        print(f"Validation directory not found: {val_dir}")
    else:
        classes = get_class_names()
        print(f"Total classes: {len(classes)}")
        print("-" * 75)
        
        for true_class in classes:
            class_dir = os.path.join(val_dir, true_class)
            if os.path.isdir(class_dir):
                results = batch_predict(class_dir)
                for img_file, pred in results.items():
                    print(f"File: {img_file:15s} | True Label: {true_class:12s} | Predicted: {pred['class']:12s} | Conf: {pred['confidence']:.4f}")
