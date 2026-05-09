import os
import torch

# Data paths
DATA_DIR = "data"
TRAIN_DIR = os.path.join(DATA_DIR, "train")
VAL_DIR = os.path.join(DATA_DIR, "val")
TEST_DIR = os.path.join(DATA_DIR, "test")
MODEL_SAVE_PATH = "models/resnet_classifier.pth"

# Model parameters
MODEL_NAME = "resnet50"
NUM_CLASSES = 10
PRETRAINED = True

# Training parameters
BATCH_SIZE = 32
VAL_BATCH_SIZE = 32
NUM_EPOCHS = 20
LEARNING_RATE = 0.001
WEIGHT_DECAY = 1e-4

# Image parameters
IMG_SIZE = 224
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]

# Device
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
NUM_WORKERS = 4 if DEVICE == "cuda" else 0

# Random seed
RANDOM_SEED = 42
