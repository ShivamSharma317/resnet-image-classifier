import torch
import torch.nn as nn
import torchvision.models as models
import config

def create_model(num_classes=config.NUM_CLASSES, pretrained=config.PRETRAINED):
    """Create a ResNet50 model for image classification."""

    # Load pretrained ResNet50
    weights = models.ResNet50_Weights.DEFAULT if pretrained else None
    model = models.resnet50(weights=weights)

    # Replace the final fully connected layer
    num_features = model.fc.in_features
    model.fc = nn.Linear(num_features, num_classes)

    return model

def get_model():
    """Get model and move to device."""
    model = create_model()
    model = model.to(config.DEVICE)
    return model

def load_model(checkpoint_path):
    """Load a trained model from checkpoint."""
    model = create_model()
    checkpoint = torch.load(checkpoint_path, map_location=config.DEVICE)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(config.DEVICE)
    model.eval()
    return model

def save_model(model, optimizer, epoch, checkpoint_path):
    """Save model checkpoint."""
    import os
    os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)
    torch.save({
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
    }, checkpoint_path)
