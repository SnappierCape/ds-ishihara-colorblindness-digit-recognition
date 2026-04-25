# Ishihara CNN — Color Blindness Digit Recognition

> A PyTorch convolutional neural network that classifies Ishihara color blindness test charts, reaching **99.6% test accuracy** on a 10-class digit recognition task.

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?style=flat-square&logo=python)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?style=flat-square&logo=pytorch)
![Accuracy](https://img.shields.io/badge/Test%20Accuracy-99.6%25-brightgreen?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-lightgrey?style=flat-square)

---

## Overview

Ishihara charts are circular images composed of colored dots of varying sizes, arranged so that a digit is visible only to people with normal color vision. The digit is not formed by strokes but by **color cluster distributions** — foreground dots share one hue family, background dots another.

This makes the task fundamentally different from standard digit recognition (e.g. MNIST): the model must learn **color relationships and spatial color distributions**, not stroke geometry. This project investigates whether a compact CNN can learn these patterns from a small dataset of 1,400 auto-generated chart images.

<p align="center">
  <img src="img/sample_images.png" alt="Sample Ishihara charts from the dataset" width="600"/>
</p>

---

## Key Results

| Configuration                                | Run     | Resolution | Epochs  | Test Accuracy | Training Time |
|---                                           |---      |---         |---      |---            |---            |
| Baseline (dropout=0.5, ReduceLROnPlateau)    | 0       | 64×64      | 30      | ~31%          | ~38s          |
| Best short run (no scheduler, lr=2e-3)       | 9       | 24x24      | 30      | ~96%          | ~35s          |
| **Final model (CosineAnnealingLR, lr=1e-3)** | **13**  | **24×24**  | **200** | **99.6%**     | **~246s**     |

The most surprising finding: **lower resolution outperforms higher resolution** for this architecture. This is explained by the use of `AdaptiveAvgPool2d` before the classifier, which collapses the entire spatial feature map to a single value per channel regardless of input size. Higher resolution adds computation cost without adding any information to the classification head.

---

## Dataset

**Ishihara Color Blindness Chart Dataset** — [Kaggle source](https://www.kaggle.com/datasets/dupeljan/ishihara-blind-test-cards)

- 1,400 PNG images, 10 classes (digits 0–9)
- ~128–156 images per class (approximately balanced)
- Images are computer-generated through augmentation, not medically prepared
- Label encoded in the filename: `7_FontName_theme.png` → class `7`

<p align="center">
  <img src="img/class_distribution.png" alt="Class distribution" width="550"/>
</p>

The dataset is also included in this repository in the `/data` folder.

---

## Architecture

The model (`IshiharaCNN`) is a deliberately compact network designed for a small dataset (~1,120 training images). For details about the architecture consult the `IshiharaCNN` class in the `/src/cnn.py` module. 

```
Input (3 × H × W)
    │
    ├─ Conv Block 1:  Conv2d(3→32)   + BatchNorm + ReLU + MaxPool  →  (32, H/2, W/2)
    ├─ Conv Block 2:  Conv2d(32→64)  + BatchNorm + ReLU + MaxPool  →  (64, H/4, W/4)
    ├─ Conv Block 3:  Conv2d(64→128) + BatchNorm + ReLU + MaxPool  →  (128, H/8, W/8)
    │
    ├─ AdaptiveAvgPool2d(1,1)                                      →  (128, 1, 1)
    │
    ├─ Flatten                                                     →  (128,)
    ├─ Linear(128 → 256) + ReLU + Dropout
    └─ Linear(256 → 10)                                            →  logits
```

**Total trainable parameters: 129,290**

Key design decisions:
- `AdaptiveAvgPool2d` makes the classifier resolution-independent, keeping parameter count low
- `BatchNorm2d` after every conv layer stabilizes training and reduces sensitivity to learning rate
- Dropout in the FC layer provides regularization for the small dataset size

A larger variant (`IshiharaCNNBig`) with 4 conv blocks, 1.949.450 parameters, and 256×256 input is also included for comparison. It reached only just above 50% accuracy over 500 epochs, confirming that for this dataset, architecture size is not the bottleneck.

---

## Project Structure

```
ishihara-cnn/
│
├── src/
│   ├── __init__.py
│   ├── config.py          # Constants, paths, device configuration
│   ├── cnn.py             # IshiharaCNN and IshiharaCNNBig model definitions
│   ├── processing.py      # Dataset class, imbalance utilities, class weights
│   ├── train.py           # Training loop, evaluation
│   └── visualization.py   # EDA plots, training curves, confusion matrix
│
├── data/        # Dataset folder
├── img/         # Saved plots
├── models/      # Saved model weights
│
├── ishihara_colorblindness.ipynb   # Main experiment notebook
├── ishihara_colorblindness.html    # Html export for fast visualization
├── requirements.txt
├── .gitignore
├── LICENSE
└── README.md
```

---

## Experiments

The notebook is organized as a progressive experiment log. Each run changes one or two variables and documents the outcome.

### Scheduler comparison
Testing ReduceLROnPlateau vs CosineAnnealingLR vs no scheduler. No scheduler produced the best results (~45%) at 30 epochs because ReduceLROnPlateau was cutting the learning rate during the natural early-training plateau, preventing the model from breaking through.

### Resolution and augmentation study
Higher resolution (128×128, 256×256) did not improve results. Because `AdaptiveAvgPool2d` discards spatial information before the FC layers, resolution only adds compute without adding signal. ColorJitter helped generalization; RandomHorizontalFlip also helped slightly — because Ishihara charts encode digits through color cluster patterns rather than stroke direction, mirroring a chart is still a valid sample of the same class (may not be true for 6 and 9 digits).

### Resolution sweet spot
Reducing resolution below 64×64 dramatically improved convergence speed. At 32×32 the model reached ~90% test accuracy in 30 epochs. At 24×24 it reached ~96%. The smaller spatial maps force the convolutional filters to learn color aggregation more directly, which matches the nature of the task.

### Long runs and stability analysis
Running 200 epochs at 24×24 with lr=2e-3 (no scheduler) produced high accuracy but also some test loss spikes — the large learning rate was kicking weights out of the sharp converged minimum. Adding CosineAnnealingLR reduced but did not eliminate the spikes. Reducing lr to 1e-3 with CosineAnnealingLR (Run 12) produced stable 99.6% final accuracy with only one wrong prediction in 280 test samples.

---

## Installation

The project has been built with python 3.12 using `uv environment manager` for speed and reproduceability. The package requirements are established in the `pyproject.toml` file. If using another environment manager please make sure to check out the file and use the right package versions.

The following instructions are for `Ubuntu 24.04.4`, if you are using Windows or Mac, please consult the official `uv` documentation.

Install instructions:

- Navigate to the project folder:
```Bash
cd /your-path/ishihara_colorblindness
```

- Create the `uv.lock` file to tell the system which packages to install:
```Bash
uv lock
```

- Synchronize the environment (here `uv` will actually download the packages):
```Bash
uv sync
```

Download the [Ishihara Color Blindness dataset from Kaggle](https://www.kaggle.com/datasets/dupeljan/ishihara-blind-test-cards) and place all PNG files in the `data/` folder.

The module `config.py` should automatically detect CUDA. If a GPU is available it will be used; otherwise training runs on CPU (expect extremely long training time).

---

## Reproduceability

The notebook was run using a random seed to ensure reproduceability, however, the specific `CUDA` libraries that run on the GPU use non-deterministic algorithms to save time. This results in slightly different results every time at some point in the decimals digits.

Test accuracies can vary slightly from one run to the other because of this.

---

## Limitations

- The dataset is auto-generated and not medically validated. Results should not be interpreted as a clinically useful tool.
- The 99.6% result is on a small test set (280 images). Cross-validation would provide a more robust estimate of generalization.
- The model was tested only on the distribution it was trained on (same generation method, same color themes). Performance on real Ishihara charts would likely be lower.
- The `AdaptiveAvgPool2d` design limits the model's ability to use spatial information. Replacing it with a fixed flatten layer could potentially improve results on higher-resolution inputs.

---

## License

MIT License — see [LICENSE](LICENSE) for details.

---

## Acknowledgements

Dataset: [Ishihara Color Blindness Chart Dataset](https://www.kaggle.com/datasets/dupeljan/ishihara-blind-test-cards) by dupeljan on Kaggle.