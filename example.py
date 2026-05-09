"""
Example usage of the ResNet image classifier.
"""

import torch
from inference import predict_image, batch_predict
from train import train
import config

def example_train():
    """Example: Train the model from scratch."""
    print("Starting training...")
    train()
    print("Training complete! Model saved to:", config.MODEL_SAVE_PATH)

def example_single_prediction():
    """Example: Predict a single image."""
    image_path = "test_image.jpg"  # Replace with your image path

    try:
        predictions = predict_image(image_path, top_k=3)
        print(f"\nPredictions for {image_path}:")
        for i, pred in enumerate(predictions, 1):
            print(f"{i}. {pred['class']}: {pred['probability']:.4f}")
    except FileNotFoundError:
        print(f"Image not found: {image_path}")

def example_batch_prediction():
    """Example: Predict multiple images in a directory."""
    image_dir = "test_images/"  # Replace with your directory path

    try:
        results = batch_predict(image_dir)
        print(f"\nBatch predictions:")
        for image, pred in results.items():
            print(f"{image}: {pred['class']} ({pred['confidence']:.4f})")
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    # Choose which example to run:

    # 1. Train the model (requires data in data/ directory)
    # example_train()

    # 2. Predict a single image (requires a trained model)
    # example_single_prediction()

    # 3. Batch predict images (requires a trained model)
    # example_batch_prediction()

    print("ResNet Image Classifier Examples")
    print("=" * 50)
    print("Uncomment the example you want to run in this script")
    print("\nAvailable examples:")
    print("1. example_train() - Train the model")
    print("2. example_single_prediction() - Predict single image")
    print("3. example_batch_prediction() - Predict batch of images")
