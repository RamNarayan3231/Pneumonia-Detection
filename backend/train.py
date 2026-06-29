"""
train.py
--------
End-to-end training pipeline for Pneumonia detection.

Usage:
    python train.py --model resnet50   --epochs 20 --batch_size 32
    python train.py --model densenet121 --epochs 20 --batch_size 16
"""

import os
import argparse
import time
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision.datasets import ImageFolder
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix, roc_curve
)
from tqdm import tqdm

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

from model_utils import (
    get_model, save_checkpoint,
    TRAIN_TRANSFORMS, EVAL_TRANSFORMS,
    DEVICE, CLASS_NAMES
)


# ─────────────────────────────────────────
# 1. ARGUMENT PARSING
# ─────────────────────────────────────────
def parse_args():
    p = argparse.ArgumentParser(description="Train Pneumonia Detection CNN")
    p.add_argument("--model",       default="resnet50", choices=["resnet50", "densenet121"])
    # p.add_argument("--data_dir",    default="../data/chest_xray")
    p.add_argument(
    "--data_dir",
    default=os.path.join(BASE_DIR, "data", "chest_xray")
)
    p.add_argument("--epochs",      type=int,   default=20)
    p.add_argument("--batch_size",  type=int,   default=32)
    p.add_argument("--lr",          type=float, default=1e-4)
    p.add_argument("--weight_decay",type=float, default=1e-5)
    p.add_argument("--freeze",      action="store_true", help="Freeze backbone for first N epochs")
    p.add_argument("--unfreeze_at", type=int,   default=5,  help="Unfreeze backbone at this epoch")
    # p.add_argument("--output_dir",  default="../models")
    p.add_argument(
    "--output_dir",
    default=os.path.join(BASE_DIR, "models")
    )
    return p.parse_args()


# ─────────────────────────────────────────
# 2. DATA LOADING WITH CLASS BALANCING
# ─────────────────────────────────────────
def get_dataloaders(data_dir: str, batch_size: int):
    """
    Creates train/val/test DataLoaders.
    Uses WeightedRandomSampler to handle class imbalance
    (dataset has ~3x more Pneumonia than Normal cases).
    """
    train_dir = os.path.join(data_dir, "train")
    val_dir   = os.path.join(data_dir, "val")
    test_dir  = os.path.join(data_dir, "test")

    # Datasets
    train_ds = ImageFolder(train_dir, transform=TRAIN_TRANSFORMS)
    val_ds   = ImageFolder(val_dir,   transform=EVAL_TRANSFORMS)
    test_ds  = ImageFolder(test_dir,  transform=EVAL_TRANSFORMS)

    # ── Weighted sampler for class imbalance ──
    class_counts  = np.bincount(train_ds.targets)
    class_weights = 1.0 / class_counts
    sample_weights = [class_weights[t] for t in train_ds.targets]
    sampler = WeightedRandomSampler(sample_weights, num_samples=len(train_ds), replacement=True)

    train_loader = DataLoader(train_ds, batch_size=batch_size,
                              sampler=sampler, num_workers=4, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size,
                              shuffle=False, num_workers=4, pin_memory=True)
    test_loader  = DataLoader(test_ds,  batch_size=batch_size,
                              shuffle=False, num_workers=4, pin_memory=True)

    print(f"\n📦 Dataset loaded from: {data_dir}")
    print(f"   Train: {len(train_ds)} images  |  Class distribution: {dict(zip(CLASS_NAMES, class_counts))}")
    print(f"   Val:   {len(val_ds)} images")
    print(f"   Test:  {len(test_ds)} images\n")

    return train_loader, val_loader, test_loader


# ─────────────────────────────────────────
# 3. TRAINING LOOP (ONE EPOCH)
# ─────────────────────────────────────────
def train_one_epoch(model, loader, criterion, optimizer, epoch, total_epochs):
    model.train()
    running_loss, correct, total = 0.0, 0, 0

    pbar = tqdm(loader, desc=f"Epoch [{epoch}/{total_epochs}] Train", leave=False)
    for images, labels in pbar:
        images, labels = images.to(DEVICE), labels.to(DEVICE)

        optimizer.zero_grad()
        outputs = model(images)
        loss    = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        preds         = outputs.argmax(dim=1)
        correct      += (preds == labels).sum().item()
        total        += labels.size(0)
        pbar.set_postfix(loss=f"{loss.item():.4f}", acc=f"{correct/total:.4f}")

    return running_loss / total, correct / total


# ─────────────────────────────────────────
# 4. VALIDATION / EVALUATION
# ─────────────────────────────────────────
@torch.no_grad()
def evaluate(model, loader, criterion, split="Val"):
    model.eval()
    running_loss = 0.0
    all_preds, all_labels, all_probs = [], [], []

    for images, labels in tqdm(loader, desc=f"  → {split}", leave=False):
        images, labels = images.to(DEVICE), labels.to(DEVICE)
        outputs = model(images)
        loss    = criterion(outputs, labels)

        probs   = torch.softmax(outputs, dim=1)[:, 1]   # P(Pneumonia)
        preds   = outputs.argmax(dim=1)

        running_loss += loss.item() * images.size(0)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
        all_probs.extend(probs.cpu().numpy())

    y_true, y_pred, y_prob = (np.array(x) for x in (all_labels, all_preds, all_probs))

    metrics = {
        "loss":      running_loss / len(y_true),
        "accuracy":  accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall":    recall_score(y_true, y_pred, zero_division=0),
        "f1":        f1_score(y_true, y_pred, zero_division=0),
        "auc":       roc_auc_score(y_true, y_prob),
    }
    return metrics, y_true, y_pred, y_prob


# ─────────────────────────────────────────
# 5. PLOTS
# ─────────────────────────────────────────
def plot_training_history(history, output_dir):
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle("Training History", fontsize=14, fontweight="bold")

    # Loss
    axes[0].plot(history["train_loss"], label="Train Loss", color="#2563EB")
    axes[0].plot(history["val_loss"],   label="Val Loss",   color="#DC2626")
    axes[0].set_title("Loss"); axes[0].legend(); axes[0].grid(alpha=0.3)

    # Accuracy
    axes[1].plot(history["train_acc"], label="Train Acc", color="#2563EB")
    axes[1].plot(history["val_acc"],   label="Val Acc",   color="#DC2626")
    axes[1].set_title("Accuracy"); axes[1].legend(); axes[1].grid(alpha=0.3)

    # AUC
    axes[2].plot(history["val_auc"], label="Val AUC", color="#7C3AED")
    axes[2].set_title("Validation AUC"); axes[2].legend(); axes[2].grid(alpha=0.3)

    plt.tight_layout()
    path = os.path.join(output_dir, "training_history.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    print(f"  📊 Training history saved → {path}")
    plt.close()


def plot_confusion_matrix(y_true, y_pred, output_dir):
    cm  = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES, ax=ax)
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    ax.set_title("Confusion Matrix (Test Set)", fontweight="bold")
    path = os.path.join(output_dir, "confusion_matrix.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    print(f"  📊 Confusion matrix saved → {path}")
    plt.close()


def plot_roc_curve(y_true, y_prob, auc_score, output_dir):
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, color="#2563EB", lw=2, label=f"AUC = {auc_score:.4f}")
    ax.plot([0,1],[0,1], "k--", lw=1)
    ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve (Test Set)", fontweight="bold")
    ax.legend(loc="lower right"); ax.grid(alpha=0.3)
    path = os.path.join(output_dir, "roc_curve.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    print(f"  📊 ROC curve saved → {path}")
    plt.close()


# ─────────────────────────────────────────
# 6. MAIN TRAINING LOOP
# ─────────────────────────────────────────
def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"  🩺 Pneumonia Detection — Training Pipeline")
    print(f"  Model: {args.model.upper()}  |  Device: {DEVICE}")
    print(f"  Epochs: {args.epochs}  |  Batch size: {args.batch_size}")
    print(f"{'='*60}\n")

    # ── Data ──────────────────────────────
    train_loader, val_loader, test_loader = get_dataloaders(args.data_dir, args.batch_size)

    # ── Model ─────────────────────────────
    model = get_model(args.model, pretrained=True)
    print(f"  ✅ Model: {args.model} loaded (pretrained=True, device={DEVICE})\n")

    # ── Loss with class weights ────────────
    # Gives more penalty for missing Pneumonia cases (higher recall)
    class_weights = torch.tensor([1.0, 2.5], dtype=torch.float).to(DEVICE)
    criterion     = nn.CrossEntropyLoss(weight=class_weights)

    # ── Optimizer & Scheduler ─────────────
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)

    # ── Training loop ─────────────────────
    history    = {"train_loss":[], "train_acc":[], "val_loss":[], "val_acc":[], "val_auc":[]}
    best_auc   = 0.0
    start_time = time.time()

    for epoch in range(1, args.epochs + 1):

        # Optional: unfreeze backbone after N epochs (progressive training)
        if args.freeze and epoch == args.unfreeze_at:
            print(f"\n  🔓 Unfreezing backbone at epoch {epoch}")
            for param in model.parameters():
                param.requires_grad = True
            optimizer = optim.AdamW(model.parameters(), lr=args.lr * 0.1, weight_decay=args.weight_decay)

        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, epoch, args.epochs)
        val_metrics, _, _, _  = evaluate(model, val_loader, criterion, "Val")
        scheduler.step()

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_metrics["loss"])
        history["val_acc"].append(val_metrics["accuracy"])
        history["val_auc"].append(val_metrics["auc"])

        print(
            f"Epoch {epoch:02d}/{args.epochs} | "
            f"Train Loss: {train_loss:.4f}  Acc: {train_acc:.4f} | "
            f"Val   Loss: {val_metrics['loss']:.4f}  Acc: {val_metrics['accuracy']:.4f}  "
            f"AUC: {val_metrics['auc']:.4f}"
        )

        # Save best model
        if val_metrics["auc"] > best_auc:
            best_auc = val_metrics["auc"]
            save_checkpoint(model, optimizer, epoch, best_auc, args.model)

    elapsed = time.time() - start_time
    print(f"\n  ⏱️  Training complete in {elapsed/60:.1f} minutes")

    # ── Final test evaluation ──────────────
    print("\n" + "="*60)
    print("  📋 FINAL TEST SET EVALUATION")
    print("="*60)

    # Reload best checkpoint
    best_path = os.path.join(args.output_dir, f"{args.model}_best.pth")
    checkpoint = torch.load(best_path, map_location=DEVICE)
    model.load_state_dict(checkpoint["model_state"])

    test_metrics, y_true, y_pred, y_prob = evaluate(model, test_loader, criterion, "Test")

    print(f"\n  Accuracy  : {test_metrics['accuracy']:.4f}")
    print(f"  Precision : {test_metrics['precision']:.4f}")
    print(f"  Recall    : {test_metrics['recall']:.4f}")
    print(f"  F1 Score  : {test_metrics['f1']:.4f}")
    print(f"  AUC-ROC   : {test_metrics['auc']:.4f}")

    # ── Plots ─────────────────────────────
    print("\n  📈 Generating plots...")
    plot_training_history(history, args.output_dir)
    plot_confusion_matrix(y_true, y_pred, args.output_dir)
    plot_roc_curve(y_true, y_prob, test_metrics["auc"], args.output_dir)

    print(f"\n  ✅ All outputs saved to: {args.output_dir}")
    print(f"  🚀 Start the API: python app.py\n")


if __name__ == "__main__":
    main()
