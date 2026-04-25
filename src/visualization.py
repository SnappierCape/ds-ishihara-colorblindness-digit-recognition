# =============================================================================
# DATA VISUALIZATION MODULE
# =============================================================================

import random
from pathlib import Path
from PIL import Image
from collections import Counter

import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix

from . import config as conf

# -----------------------------------------------------------------------------
# Function "explore_dataset()" with helpers.
# -----------------------------------------------------------------------------

def _get_label_from_filename(filepath):
    """HELPER
    Returns everything before the first "_" charachter from a filepath as integer.
    """
    filename = Path(filepath).name    # Isolates filename.
    label_str = filename.split('_')[0]    # Selects everything before "_".
    return int(label_str)


def explore_dataset(data_dir):
    """
    Scan the dataset folder, print summary statistics,
    and plot the class distribution bar chart.
    
    Parameters:
    -----------
    data_dir : str
        The directory containing the images.

    Returns:
    --------
    image_paths : list
        Sorted list of all PNG paths.
    labels : list
        Corresponding integer class labels.
    """
    conf.IMG_DIR.mkdir(parents=True, exist_ok=True)
    # Collect every .png in the folder (case-insensitive on Windows, fine on Linux)
    image_paths = sorted(Path(data_dir).glob("*.png"))

    if len(image_paths) == 0:
        raise FileNotFoundError(
            f"No PNG files found in '{data_dir}'. Please set DATA_DIR to the correct folder."
        )
    print(f"Total images found: {len(image_paths)}")

    # Extract labels from filenames
    labels = [_get_label_from_filename(p) for p in image_paths]
    label_counts = Counter(labels)

    print("\nClass distribution:")
    for cls in sorted(label_counts.keys()):
        print(f"  Digit {cls:>2}: {label_counts[cls]:>4}")

    # ── Bar chart of class distribution ───────────────────────────────
    fig, ax = plt.subplots(figsize=(11, 5))
    classes = sorted(label_counts.keys())
    counts  = [label_counts[c] for c in classes]

    ax.bar(
        [str(c) for c in classes], counts,
        color="steelblue", edgecolor="black", linewidth=0.6
    )
    ax.set_xlabel(f"Digit Class (0-{max(label_counts.keys())})", fontsize=12)
    ax.set_ylabel("Number of Images", fontsize=12)
    ax.set_title("Class Distribution", fontsize=14)

    # Add count labels on top of each bar
    for i, v in enumerate(counts):
        ax.text(i, v + 1, str(v), ha="center", va="bottom", fontsize=9)

    plt.tight_layout()
    plt.savefig(conf.IMG_DIR / "class_distribution.png", dpi=400)
    plt.show()

    return image_paths, labels

# -----------------------------------------------------------------------------
# Other functions.
# -----------------------------------------------------------------------------

def show_sample_images(image_paths, labels, n_per_class=5):
    """
    Display a grid of sample images: one row per class, n_per_class columns.
    This gives us a visual sense of what the network will learn from.
    """
    classes = sorted(set(labels))
    n_classes = len(classes)
    fig, axes = plt.subplots(
        n_classes, n_per_class,
        figsize=(n_per_class * 2.2, n_classes * 2.5)
    )

    for row, cls in enumerate(classes):
        cls_paths = [p for p, l in zip(image_paths, labels) if l == cls]
        samples   = random.sample(cls_paths, min(n_per_class, len(cls_paths)))

        for col in range(n_per_class):
            ax = axes[row, col]
            if col < len(samples):
                img = Image.open(samples[col]).convert("RGB")
                ax.imshow(img)
            ax.axis("off")
            if col == 0:
                ax.set_ylabel(
                    f"Digit {cls}", fontsize=9, rotation=0,
                    labelpad=30, va="center"
                )

    plt.suptitle("Sample Images per Class", fontsize=14)
    plt.tight_layout()
    plt.savefig(conf.IMG_DIR / "sample_images.png", dpi=150)
    plt.show()


def plot_training_history(history, title="Training History", save_path=None):
    """
    Plot loss and accuracy curves for training and test sets side by side.
    
    Parameters:
    -----------
    history : dict of lists
        Reports train and test acc and loss, coming from proc.train_model().
    title : str, default='Training History'.
    save_path : str, default=None
        If present, the path and name of the file to save.

    Figures:
    --------
    A side-by-side line plot for loss and accuracy for training and testing.
    """
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))

    # ── Loss ─────────────────────────────────────────────────────────────────
    ax1.plot(
        epochs, history["train_loss"], label="Train", marker="o",
        markersize=2.8, linewidth=1.4
    )
    ax1.plot(
        epochs, history["test_loss"],  label="Test",  marker="o",
        markersize=2.8, linewidth=1.4
    )
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss (CrossEntropy)")
    ax1.set_title(f"{title}\nLoss Curves")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # ── Accuracy ─────────────────────────────────────────────────────────────
    ax2.plot(
        epochs, history["train_acc"], label="Train", marker="o",
        markersize=2.8, linewidth=1.4
    )
    ax2.plot(
        epochs, history["test_acc"],  label="Test",  marker="o",
        markersize=2.8, linewidth=1.4
    )
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy")
    ax2.set_ylim([0, 1.05])    # We always want the accuracy plot to go from 0 to 1.
    ax2.set_title(f"{title}\nAccuracy Curves")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=400)
    plt.show()

    
def plot_confusion_matrix(
    y_true, y_pred, class_names,
    title="Confusion Matrix", save_path=None
):
    """
    Plots an annotated confusion matrix (rows = true, cols = predicted).
    """
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))

    plt.figure(figsize=(10, 8))
    ax = sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=class_names, yticklabels=class_names,
        linewidths=0.5, linecolor="gray"
    )
    
    # Force border visibility.
    for _, spine in ax.spines.items():
        spine.set_visible(True)
        spine.set_color("gray")
        spine.set_linewidth(0.5)
    
    plt.xlabel("Predicted Label", fontsize=11)
    plt.ylabel("True Label", fontsize=11)
    plt.title(title, fontsize=14)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=400)
    plt.show()

    print("Per-class Classification Report:")
    labels_range = list(range(len(class_names)))
    print(classification_report(
            y_true, y_pred,
            labels=labels_range,
            target_names=class_names,
            zero_division=0
        )
    )


def plot_imbalance_comparison(original_labels, imbalanced_labels, save_path=None):
    """Side-by-side bar chart: original vs imbalanced class distribution."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 4))
    orig_cnt = Counter(original_labels)
    imb_cnt  = Counter(imbalanced_labels)
    classes  = sorted(orig_cnt.keys())

    ax1.bar([str(c) for c in classes],
            [orig_cnt[c] for c in classes], color="steelblue", edgecolor="black")
    ax1.set_title("Original Training Distribution")
    ax1.set_xlabel("Digit Class")
    ax1.set_ylabel("Count")

    ax2.bar([str(c) for c in classes],
            [imb_cnt.get(c, 0) for c in classes], color="coral", edgecolor="black")
    ax2.set_title("Artificially Imbalanced Distribution")
    ax2.set_xlabel("Digit Class")
    ax2.set_ylabel("Count")

    plt.suptitle("Experiment 3: Class Distribution Comparison", fontsize=13)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
    plt.show()


