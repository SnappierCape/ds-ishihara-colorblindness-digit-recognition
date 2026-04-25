# =============================================================================
# DATA PROCESSING MODULE
# =============================================================================

import random
from collections import Counter

from PIL import Image
import torch
from torch.utils.data import Dataset

from . import config as conf

# -----------------------------------------------------------------------------
# Classes
# -----------------------------------------------------------------------------

class IshiharaDataset(Dataset):
    """
    Custom PyTorch Dataset for the Ishihara Color Blindness images.

    Color strategy: we load every image as RGB (3 channels).
    This keeps the full color information that distinguishes the digit
    from the background — exactly what CNN color filters will learn.

    Shape of each output tensor: (3, IMG_SIZE, IMG_SIZE)
    where 3 = R, G, B channels.

    Parameters:
    -----------
    image_paths : list
        List of Path objects or strings pointing to PNGs.
    labels : list
        Corresponding integer labels (0-9).
    transform : torchvision.transforms | None, default=None
        Applies transformation and augmentation to images.
    """
    def __init__(self, image_paths, labels, transform=None):
        self.image_paths = list(image_paths)
        self.labels      = list(labels)
        self.transform   = transform

    def __len__(self):
        return len(self.image_paths)    # DataLoader uses this to know the dataset size.

    def __getitem__(self, idx):
        # 1. Load image from disk as a PIL Image in RGB mode.
        img = Image.open(self.image_paths[idx]).convert("RGB")

        # 2. Apply preprocessing transforms (resize, normalize, etc.)
        if self.transform:
            img = self.transform(img)    # Returns a torch.Tensor

        # 3. Convert label to a PyTorch long tensor (required by CrossEntropyLoss)
        label = torch.tensor(self.labels[idx], dtype=torch.long)

        return img, label
    
# -----------------------------------------------------------------------------
# Functions
# -----------------------------------------------------------------------------

def create_imbalanced_data(
    train_paths, train_labels,
    majority_classes, minority_ratio,
    seed=conf.SEED
):
    """
    Artificially under-sample minority classes to create class imbalance.

    Args:
        majority_classes (list): Classes kept at 100%.
        minority_ratio   (float): Fraction of samples to keep for other classes.

    Returns:
        imb_paths  (list): Paths of the imbalanced training set.
        imb_labels (list): Corresponding labels.
    """
    random.seed(seed)
    imb_paths, imb_labels = [], []

    for path, label in zip(train_paths, train_labels):
        if label in majority_classes:
            imb_paths.append(path)       # always include majority
            imb_labels.append(label)
        else:
            if random.random() < minority_ratio:   # include minority with probability p
                imb_paths.append(path)
                imb_labels.append(label)

    print(f"Imbalanced dataset — {len(imb_paths)} samples:")
    for cls, cnt in sorted(Counter(imb_labels).items()):
        flag = " ← MAJORITY" if cls in majority_classes else ""
        print(f"  Digit {cls:>2}: {cnt:>4} samples{flag}")

    return imb_paths, imb_labels


def compute_class_weights(labels, num_classes):
    """
    Compute inverse-frequency class weights for nn.CrossEntropyLoss.

    Returns a FloatTensor of shape (num_classes,).
    """
    counts = Counter(labels)
    total  = len(labels)
    weights = []

    print("\nClass weights (higher = more important to get right):")
    for c in range(num_classes):
        cnt = counts.get(c, 1)                     # avoid division by zero
        w   = total / (num_classes * cnt)
        weights.append(w)
        print(f"  Digit {c:>2}: count={cnt:>4}, weight={w:.3f}")

    return torch.FloatTensor(weights)