# ResNet Image Classifier

A PyTorch-based image classifier using ResNet50 architecture for transfer learning.

## Project Structure

```
resnet-classifier/
├── config.py              # Configuration and hyperparameters
├── data_loader.py         # Data loading utilities
├── model.py               # Model definition and utilities
├── train.py               # Training script
├── inference.py           # Inference and prediction
├── requirements.txt       # Dependencies
└── data/                  # Data directory
    ├── train/            # Training images (organized by class folder)
    ├── val/              # Validation images (organized by class folder)
    └── test/             # Test images (organized by class folder)
```

## Setup

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Download Dataset

#### Option A: From Kaggle

```bash
# First, setup Kaggle API credentials from https://www.kaggle.com/settings/account
python download_dataset.py kaggle fruits-360/fruits-360
```

#### Option B: From HuggingFace

```bash
# Download CIFAR-10 dataset
python download_dataset.py huggingface cifar10

# Download Food-101 dataset
python download_dataset.py huggingface food101
```

#### Option C: Manual Organization

If you have images in a folder with class subfolders:

```bash
python download_dataset.py organize ./my_images --train 0.7 --val 0.15
```

### 3. Prepare Data (Manual)

Once downloaded, images will be automatically organized into this structure:

```
data/
├── train/
│   ├── class_0/
│   │   ├── image1.jpg
│   │   ├── image2.jpg
│   │   └── ...
│   ├── class_1/
│   │   └── ...
├── val/
│   ├── class_0/
│   ├── class_1/
│   └── ...
└── test/
    ├── class_0/
    ├── class_1/
    └── ...
```

### 3. Configure Settings

Edit `config.py` to adjust:
- `NUM_CLASSES`: Number of image classes
- `BATCH_SIZE`: Training batch size
- `NUM_EPOCHS`: Number of training epochs
- `LEARNING_RATE`: Learning rate for optimization
- `MODEL_NAME`: ResNet variant (resnet18, resnet50, resnet101, etc.)

## Training

```bash
python train.py
```

This will:
- Load and augment training data
- Train the ResNet50 model
- Validate on the validation set
- Save the best model to `models/resnet_classifier.pth`

## Inference

### Single Image Prediction

```python
from inference import predict_image

results = predict_image("path/to/image.jpg", top_k=5)
for pred in results:
    print(f"Class: {pred['class']}, Confidence: {pred['probability']:.4f}")
```

### Batch Prediction

```python
from inference import batch_predict

results = batch_predict("path/to/image/directory/")
for image, pred in results.items():
    print(f"{image}: {pred['class']} ({pred['confidence']:.4f})")
```

## Key Features

- **Transfer Learning**: Uses pretrained ResNet50 weights
- **Data Augmentation**: Random crops, rotations, flips for better generalization
- **Early Stopping**: Saves best model based on validation accuracy
- **GPU Support**: Automatic GPU detection and usage
- **Flexible Configuration**: Easy to adjust hyperparameters

## Customization

### Change ResNet Variant

In `config.py`:
```python
MODEL_NAME = "resnet18"  # or resnet34, resnet101, resnet152
```

### Disable Pretrained Weights

In `config.py`:
```python
PRETRAINED = False
```

### Use CPU Instead of GPU

In `config.py`:
```python
DEVICE = "cpu"
```

## Performance Tips

1. Use a GPU for faster training
2. Increase batch size if memory allows
3. Use pretrained weights for better convergence
4. Adjust learning rate based on dataset size
5. Monitor validation accuracy to avoid overfitting

## Popular Datasets

### HuggingFace Datasets
- **cifar10** - 60,000 32x32 images, 10 classes
- **cifar100** - 60,000 32x32 images, 100 classes
- **food101** - 101,000 food images, 101 classes
- **imagenet-mini** - Subset of ImageNet

### Kaggle Datasets
- **fruits-360** - 90,380 images of fruits
- **beans** - Plant leaf disease classification
- **flower-classification-tfds** - ~3,600 flower images

## Quick Start Example

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Download dataset
python download_dataset.py huggingface cifar10

# 3. Train model
python train.py

# 4. Make predictions
python inference.py
```

## Kaggle Setup

1. Go to https://www.kaggle.com/settings/account
2. Click **Create New API Token**
3. Place `kaggle.json` in `~/.kaggle/`
4. Run: `python download_dataset.py kaggle username/dataset`

## Next Steps

- Add learning rate scheduling
- Implement cross-validation
- Add data stratification
- Create visualization of predictions
- Export model to ONNX format
