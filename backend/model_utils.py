"""
model_utils.py
--------------
Model architectures (ResNet50, DenseNet121), preprocessing,
and inference utilities for Pneumonia detection.
"""

import os
import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image
import numpy as np


# ─────────────────────────────────────────
# 1. CONFIG
# ─────────────────────────────────────────
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
NUM_CLASSES = 2          # NORMAL, PNEUMONIA
IMG_SIZE    = 224
MODEL_DIR   = os.path.join(os.path.dirname(__file__), "..", "models")

CLASS_NAMES = ["NORMAL", "PNEUMONIA"]


# ─────────────────────────────────────────
# 2. IMAGE TRANSFORMS
# ─────────────────────────────────────────
TRAIN_TRANSFORMS = transforms.Compose([
    transforms.Resize((IMG_SIZE + 32, IMG_SIZE + 32)),
    transforms.RandomCrop(IMG_SIZE),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])

EVAL_TRANSFORMS = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])


# ─────────────────────────────────────────
# 3. MODEL BUILDERS
# ─────────────────────────────────────────
def build_resnet50(pretrained: bool = True, freeze_backbone: bool = False) -> nn.Module:
    """
    ResNet-50 with custom classifier head for binary classification.
    Transfer learning from ImageNet weights.
    """
    model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None)

    if freeze_backbone:
        for param in model.parameters():
            param.requires_grad = False

    # Replace final FC layer
    in_features = model.fc.in_features
    model.fc = nn.Sequential(   # type: ignore
        nn.Dropout(p=0.4),
        nn.Linear(in_features, 256),
        nn.ReLU(),
        nn.Dropout(p=0.2),
        nn.Linear(256, NUM_CLASSES),
    )
    return model.to(DEVICE)


def build_densenet121(pretrained: bool = True, freeze_backbone: bool = False) -> nn.Module:
    """
    DenseNet-121 with custom classifier head.
    Often outperforms ResNet on medical imaging tasks.
    """
    model = models.densenet121(weights=models.DenseNet121_Weights.IMAGENET1K_V1 if pretrained else None)

    if freeze_backbone:
        for name, param in model.named_parameters():
            if "classifier" not in name:
                param.requires_grad = False

    # Replace classifier
    in_features = model.classifier.in_features
    model.classifier = nn.Sequential(   # type: ignore
        nn.Dropout(p=0.4),
        nn.Linear(in_features, 256),
        nn.ReLU(),
        nn.Dropout(p=0.2),
        nn.Linear(256, NUM_CLASSES),
    )
    return model.to(DEVICE)


def get_model(architecture: str = "resnet50", pretrained: bool = True) -> nn.Module:
    """Factory function to get model by name."""
    builders = {
        "resnet50":    build_resnet50,
        "densenet121": build_densenet121,
    }
    if architecture not in builders:
        raise ValueError(f"Unknown architecture '{architecture}'. Choose from: {list(builders.keys())}")
    return builders[architecture](pretrained=pretrained)


# ─────────────────────────────────────────
# 4. SAVE / LOAD CHECKPOINTS
# ─────────────────────────────────────────
def save_checkpoint(model: nn.Module, optimizer, epoch: int,
                    val_auc: float, architecture: str):
    os.makedirs(MODEL_DIR, exist_ok=True)
    path = os.path.join(MODEL_DIR, f"{architecture}_best.pth")
    torch.save({
        "epoch":        epoch,
        "architecture": architecture,
        "model_state":  model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "val_auc":      val_auc,
    }, path)
    print(f"  ✅ Checkpoint saved → {path}  (AUC={val_auc:.4f})")


def load_checkpoint(architecture: str = "resnet50") -> nn.Module:
    """Load the best saved model for inference."""
    path = os.path.join(MODEL_DIR, f"{architecture}_best.pth")
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"No saved model found at {path}.\n"
            f"Run: python train.py --model {architecture}"
        )
    checkpoint = torch.load(path, map_location=DEVICE)
    model = get_model(architecture, pretrained=False)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    print(f"  ✅ Loaded {architecture} checkpoint (epoch={checkpoint['epoch']}, AUC={checkpoint['val_auc']:.4f})")
    return model


# ─────────────────────────────────────────
# 5. INFERENCE
# ─────────────────────────────────────────
# def predict_image(image: Image.Image, model: nn.Module) -> dict:
#     """
#     Run inference on a single PIL image.

#     Returns:
#         {
#           "prediction":   "PNEUMONIA" | "NORMAL",
#           "confidence":   0.0–1.0,
#           "probabilities": {"NORMAL": float, "PNEUMONIA": float}
#         }
#     """
#     model.eval()
#     img_rgb = image.convert("RGB")
#     # tensor  = EVAL_TRANSFORMS(img_rgb).unsqueeze(0).to(DEVICE)
#     img_tensor = EVAL_TRANSFORMS(img_rgb)  # type: ignore
#     tensor = img_tensor.unsqueeze(0).to(DEVICE)

#     with torch.no_grad():
#         logits = model(tensor)                         # (1, 2)
#         probs  = torch.softmax(logits, dim=1)[0]       # (2,)

#     probs_np = probs.cpu().numpy()
#     pred_idx = int(np.argmax(probs_np))

#     return {
#         "prediction":    CLASS_NAMES[pred_idx],
#         "confidence":    float(probs_np[pred_idx]),
#         "probabilities": {
#             "NORMAL":    float(probs_np[0]),
#             "PNEUMONIA": float(probs_np[1]),
#         },
#     }


def predict_image(image: Image.Image, model: nn.Module) -> dict:
    """
    Run inference on a single image.
    """

    model.eval()

    # Convert grayscale/RGBA to RGB
    img_rgb = image.convert("RGB")

    tensor = EVAL_TRANSFORMS(img_rgb).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        outputs = model(tensor)
        probs = torch.softmax(outputs, dim=1)[0]

    probs_np = probs.cpu().numpy()
    pred_idx = int(np.argmax(probs_np))

    return {
        "prediction": CLASS_NAMES[pred_idx],
        "confidence": float(probs_np[pred_idx]),
        "probabilities": {
            "NORMAL": float(probs_np[0]),
            "PNEUMONIA": float(probs_np[1]),
        },
    }