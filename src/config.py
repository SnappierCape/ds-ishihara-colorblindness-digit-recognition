# =============================================================================
# CONFIG FILE - CONSTANTS, PATHS AND SEEDS
# =============================================================================

import os
import torch
from pathlib import Path

# -----------------------------------------------------------------------------
# Constants
# -----------------------------------------------------------------------------

SEED = 42

IMG_SIZE = 64       # Resize every image to IMG_SIZE × IMG_SIZE pixels.
BATCH_SIZE  = 64    # Number of images processed per gradient update.
NUM_CLASSES = 10    # Digits 0 through 9 inclusive.

# Helper: class names as strings
CLASS_NAMES = [str(i) for i in range(NUM_CLASSES)]

# -----------------------------------------------------------------------------
# Devices
# -----------------------------------------------------------------------------

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
NUM_WORKERS = 5

# -----------------------------------------------------------------------------
# Paths
# -----------------------------------------------------------------------------

BASE_DIR = Path.cwd()
DATA_DIR = BASE_DIR / 'data'
IMG_DIR = BASE_DIR / 'img'
MOD_DIR = BASE_DIR / 'models'