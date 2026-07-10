"""
===========================================================
PROJECT CONFIGURATION
Quantum Optimization-Based Brain Tumor Detection
===========================================================
"""

from pathlib import Path

# ===========================================================
# PROJECT PATHS
# ===========================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data"

RAW_DATA_DIR = DATA_DIR / "raw" / "Brain_Tumor_MRI_Dataset"

TRAIN_DIR = RAW_DATA_DIR / "Training"

TEST_DIR = RAW_DATA_DIR / "Testing"

PROCESSED_DIR = DATA_DIR / "processed"

SPLIT_DIR = DATA_DIR / "split"

MODEL_DIR = PROJECT_ROOT / "models"

RESULTS_DIR = PROJECT_ROOT / "results"

REPORT_DIR = PROJECT_ROOT / "reports"

# ===========================================================
# IMAGE SETTINGS
# ===========================================================

IMAGE_SIZE = 224

CHANNELS = 3

# ===========================================================
# TRAINING SETTINGS
# ===========================================================

BATCH_SIZE = 32

EPOCHS =15

LEARNING_RATE = 0.0003

VALIDATION_SPLIT = 0.20

RANDOM_SEED = 42

NUM_WORKERS = 2

# ===========================================================
# MODEL SETTINGS
# ===========================================================

MODEL_NAME = "efficientnet_b0"
NUM_CLASSES = 4

# ===========================================================
# CLASS NAMES
# ===========================================================

CLASS_NAMES = [
    "glioma",
    "meningioma",
    "notumor",
    "pituitary"
]

# ===========================================================
# DEVICE
# ===========================================================

import torch

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ===========================================================
# QUANTUM SETTINGS (Placeholder)
# ===========================================================

QUANTUM_OPTIMIZER = "QuantumNow"

FEATURE_SELECTION = True

HYPERPARAMETER_OPTIMIZATION = True