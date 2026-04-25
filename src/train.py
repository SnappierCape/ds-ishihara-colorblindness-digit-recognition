# =============================================================================
# MODEL TRAINING MODULE
# =============================================================================

import time

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np

from . import config as conf

# -----------------------------------------------------------------------------
# Function "train_model()" with helpers
# -----------------------------------------------------------------------------

def _evaluate(model, loader, criterion):
    """HELPER
    Evaluates loss and accuracy at each epoch on the test set.
    """
    model.eval()    # Disables Dropout and switches BatchNorm to eval mode.
    running_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():    # Disable gradient computation (saves memory & time).
        for images, batch_labels in loader:    # Iterates through 1 batch, gets called at each epoch.
            images = images.to(conf.DEVICE)
            batch_labels = batch_labels.to(conf.DEVICE)

            outputs = model(images)
            loss = criterion(outputs, batch_labels)

            running_loss += loss.item() * images.size(0)    # Find the TOTAL loss of the batch.
            _, pred = torch.max(outputs, 1)
            total += batch_labels.size(0)
            correct += (pred == batch_labels).sum().item()

    return running_loss / total, correct / total


def train_model(
    model, train_loader, test_loader, scheduler_model=None,
    num_epochs=30, learning_rate=1e-3,
    class_weights=None
):
    """MAIN
    Train a CNN and evaluate on the test set after every epoch.

    Tracks per-epoch metrics: train loss, train accuracy, test loss, test accuracy.
    Measures total wall-clock training time (equivalent to R's system.time / elapsed).

    Parameters:
    -----------
    model : nn.Module
        The PyTorch model to train (already on DEVICE).
    train_loader : DataLoader
        Training data.
    test_loader : DataLoader
        Test data (never used in training!).
    num_epochs : int
        Total training epochs.
    learning_rate : float
        Adam optimizer step size.
    class_weights : Tensor | None, default=None
        Per-class loss weights for imbalanced data. Shape: (NUM_CLASSES,). None = equal weights.

    Returns:
    --------
    history : dict
        {"train_loss", "train_acc", "test_loss", "test_acc"}
    elapsed : float
        Total training time in seconds.
    """
    if class_weights is not None:
        class_weights = class_weights.to(conf.DEVICE)
    history = {
        "train_loss": [], "train_acc": [],
        "test_loss":  [], "test_acc":  []
    }
    
    # ── Loss function ────────────────────────────────────────────────────────
    # CrossEntropyLoss = Softmax(logits) + NegativeLogLikelihood
    # It expects raw logits (before softmax) as model output.
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    # ── Optimizer ────────────────────────────────────────────────────────────
    # Adam: adaptive learning rate per parameter — works well out of the box.
    optimizer = optim.Adam(
        model.parameters(), lr=learning_rate, weight_decay=1e-4
    )

    # ── Learning rate scheduler ──────────────────────────────────────────────
    if scheduler_model == 'ReduceLROnPlateau':
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.5, patience=5
        )
    elif scheduler_model == 'CosineAnnealingLR':
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=num_epochs, eta_min=1e-05
        )
    elif scheduler_model is not None:
        raise ValueError(f'Unknown scheduler: "{scheduler_model}". Use "ReduceLROnPlateau", "CosineAnnealingLR", or None.')

    # ── Time start (equivalent to R's: start <- proc.time()) ─────────────────
    start_time = time.time()

    for epoch in range(num_epochs):

        # ── Training phase ───────────────────────────────────────────────────
        model.train()    # Enables Dropout and BatchNorm training mode.
        running_loss = 0.0
        correct = 0
        total = 0

        for images, batch_labels in train_loader:
            images = images.to(conf.DEVICE)
            batch_labels = batch_labels.to(conf.DEVICE)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, batch_labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * images.size(0)
            _, pred = torch.max(outputs, dim=1)
            total += batch_labels.size(0)
            correct += (pred == batch_labels).sum().item()

        train_loss = running_loss / total
        train_acc  = correct / total

        # ── Testing phase ────────────────────────────────────────────────────
        test_loss, test_acc = _evaluate(model, test_loader, criterion)

        if scheduler_model == 'ReduceLROnPlateau':
            scheduler.step(test_loss)
        elif scheduler_model == 'CosineAnnealingLR':
            scheduler.step()

        # Store epoch metrics
        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["test_loss"].append(test_loss)
        history["test_acc"].append(test_acc)

        # Print progress every epoch.
        print(
            f"  Epoch [{epoch+1:>3}/{num_epochs}] | "
            f"Train Loss: {train_loss:.4f}, Acc: {train_acc:.3f} | "
            f"Test  Loss: {test_loss:.4f}, Acc: {test_acc:.3f}"
        )

    # ── Time end (equivalent to R's: elapsed <- proc.time() - start) ─────────
    elapsed = time.time() - start_time
    print(f"\n  Training complete — Total time: {elapsed:.2f} seconds "
          f"({elapsed/60:.2f} min)")

    return history, elapsed

# -----------------------------------------------------------------------------
# Other functions
# -----------------------------------------------------------------------------

def get_all_predictions(model, loader):
    """
    Runs the model on every sample in a DataLoader (without training).
    Returns two numpy arrays: (true_labels, predicted_labels).
    Used for computing the confusion matrix and classification report.
    """
    model.eval()
    all_pred = []
    all_true = []

    with torch.no_grad():
        for images, batch_labels in loader:
            images = images.to(conf.DEVICE)
            outputs = model(images)
            _, pred = torch.max(outputs, 1)
            all_pred.extend(pred.cpu().numpy())
            all_true.extend(batch_labels.numpy())    # They are already in the RAM.

    return np.array(all_true), np.array(all_pred)