"""
Unified Evaluation Script for S3 vs Benchmark Comparison.

Evaluates all models on the SAME val set with IDENTICAL metric computation.
Each model uses its own preprocessing (CLAHE for benchmark-trained, no CLAHE for S3).

Usage:
    python unified_eval.py --model_type fr_unet --checkpoint logs/FR_UNet_300/FIVES/Soft_clDice/best_model.pth
    python unified_eval.py --model_type resnest101e --checkpoint logs/ResNeSt101e_300/FIVES/Soft_clDice/best_model.pth
    python unified_eval.py --model_type s3_resnest101e --checkpoint /path/to/s3/best_model.pth --no_clahe --size 1024
"""

import argparse
import os
import cv2
import numpy as np
import torch
import torch.nn as nn
from glob import glob
from tqdm import tqdm
from sklearn.metrics import roc_auc_score, matthews_corrcoef


# ============================================================
# Preprocessing
# ============================================================

def clahe_equalized(image_bgr):
    """CLAHE on LAB L-channel, matching benchmark settings."""
    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
    clahe = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(8, 8))
    lab[..., 0] = clahe.apply(lab[..., 0])
    bgr = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def load_image(path, size, apply_clahe=True):
    """Load and preprocess a single image."""
    image = cv2.imread(path, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Cannot read image: {path}")

    if apply_clahe:
        image = clahe_equalized(image)
    else:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    image = cv2.resize(image, (size, size), interpolation=cv2.INTER_NEAREST)
    image = image / 255.0
    image = np.transpose(image, (2, 0, 1))  # (3, H, W)
    return image.astype(np.float32)


def load_mask(path, size):
    """Load and preprocess a single mask."""
    mask = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise ValueError(f"Cannot read mask: {path}")

    mask = cv2.resize(mask, (size, size), interpolation=cv2.INTER_NEAREST)
    mask = mask / 255.0
    mask = (mask > 0.5).astype(np.float32)  # Binarize
    return mask  # (H, W)


# ============================================================
# Metrics (unified computation)
# ============================================================

def compute_metrics(predict_sigmoid, target, threshold=0.5):
    """
    Compute all metrics on flattened pixel arrays (global pixel-wise).
    Same as benchmark's get_metrics().

    Args:
        predict_sigmoid: sigmoid probabilities, shape (N, 1, H, W) or (H, W)
        target: binary ground truth, shape (N, 1, H, W) or (H, W)
        threshold: binarization threshold
    """
    pred_flat = predict_sigmoid.flatten()
    target_flat = target.flatten()

    predict_b = (pred_flat >= threshold).astype(np.float64)
    target_flat = target_flat.astype(np.float64)

    tp = (predict_b * target_flat).sum()
    tn = ((1 - predict_b) * (1 - target_flat)).sum()
    fp = ((1 - target_flat) * predict_b).sum()
    fn = ((1 - predict_b) * target_flat).sum()

    smooth = 1e-7

    auc = roc_auc_score(target_flat.astype(np.uint8), pred_flat)
    mcc = matthews_corrcoef(target_flat.astype(int), predict_b.astype(int))

    acc = (tp + tn) / (tp + fp + fn + tn + smooth)
    precision = tp / (tp + fp + smooth)
    sensitivity = tp / (tp + fn + smooth)
    specificity = tn / (tn + fp + smooth)
    iou = tp / (tp + fp + fn + smooth)
    f1 = 2 * precision * sensitivity / (precision + sensitivity + smooth)
    dice = (2 * tp) / (2 * tp + fp + fn + smooth)

    return {
        "AUC": round(auc, 4),
        "F1": round(f1, 4),
        "Dice": round(dice, 4),
        "Acc": round(acc, 4),
        "Sen": round(sensitivity, 4),
        "Spe": round(specificity, 4),
        "Pre": round(precision, 4),
        "IOU": round(iou, 4),
        "MCC": round(mcc, 4),
    }


def compute_per_image_f1(all_preds, all_targets, threshold=0.5):
    """Compute per-image F1 and return mean (like S3's validation)."""
    f1_list = []
    for pred, target in zip(all_preds, all_targets):
        pred_b = (pred.flatten() >= threshold).astype(np.float64)
        target_f = target.flatten().astype(np.float64)
        tp = (pred_b * target_f).sum()
        fp = ((1 - target_f) * pred_b).sum()
        fn = ((1 - pred_b) * target_f).sum()
        smooth = 1e-7
        pre = tp / (tp + fp + smooth)
        sen = tp / (tp + fn + smooth)
        f1 = 2 * pre * sen / (pre + sen + smooth)
        f1_list.append(f1)
    return round(np.mean(f1_list), 4), f1_list


# ============================================================
# Model loading
# ============================================================

def load_model(model_type, checkpoint_path, device):
    """Load model from checkpoint."""

    if model_type == "fr_unet":
        import sys
        # Add benchmark networks to path
        benchmark_dir = os.path.dirname(os.path.abspath(__file__))
        sys.path.insert(0, benchmark_dir)
        from networks.fr_unet import FR_UNet
        model = FR_UNet(num_classes=1, num_channels=3)
        state = torch.load(checkpoint_path, map_location=device)
        if "state_dict" in state:
            model.load_state_dict(state["state_dict"])
        else:
            model.load_state_dict(state)

    elif model_type == "resnest101e":
        # Use benchmark's wrapper class (matches training architecture)
        import sys
        benchmark_dir = os.path.dirname(os.path.abspath(__file__))
        sys.path.insert(0, benchmark_dir)
        from networks.unet_resnest101e import Unet_ResNeSt101e
        model = Unet_ResNeSt101e()
        state = torch.load(checkpoint_path, map_location=device)
        if "state_dict" in state:
            model.load_state_dict(state["state_dict"])
        else:
            model.load_state_dict(state)

    elif model_type == "s3_resnest101e":
        # S3 uses bare smp.Unet (no wrapper)
        import segmentation_models_pytorch as smp
        model = smp.Unet(encoder_name="timm-resnest101e",
                         in_channels=3, classes=1, activation=None)
        state = torch.load(checkpoint_path, map_location=device)
        if "state_dict" in state:
            model.load_state_dict(state["state_dict"])
        else:
            model.load_state_dict(state)

    else:
        raise ValueError(f"Unknown model_type: {model_type}")

    model = model.to(device)
    model.eval()
    return model


# ============================================================
# Main evaluation
# ============================================================

def main():
    parser = argparse.ArgumentParser(description="Unified evaluation for S3 vs Benchmark")
    parser.add_argument("--model_type", type=str, required=True,
                        choices=["fr_unet", "resnest101e", "s3_resnest101e"],
                        help="Model architecture type")
    parser.add_argument("--checkpoint", type=str, required=True,
                        help="Path to model checkpoint (.pth)")
    parser.add_argument("--img_dir", type=str,
                        default="/home/sdb_data/nnUNet-exp/109368532/FIVES_Dataset_Origin/train_3channel/Original",
                        help="Path to image directory")
    parser.add_argument("--gt_dir", type=str,
                        default="/home/sdb_data/nnUNet-exp/109368532/FIVES_Dataset_Origin/train_3channel/Ground truth",
                        help="Path to ground truth directory")
    parser.add_argument("--val_txt", type=str,
                        default="/home/s_03/Desktop/109368532/transfer/data/fives/val.txt",
                        help="Path to validation file list")
    parser.add_argument("--size", type=int, default=512,
                        help="Image size for evaluation")
    parser.add_argument("--no_clahe", action="store_true",
                        help="Disable CLAHE preprocessing (for S3 models)")
    parser.add_argument("--threshold", type=float, default=0.5,
                        help="Binarization threshold")
    parser.add_argument("--gpu", type=int, default=0,
                        help="GPU device index")
    args = parser.parse_args()

    # Device
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Load val file list
    with open(args.val_txt, "r") as f:
        val_files = [line.strip() for line in f.readlines() if line.strip()]
    print(f"Validation images: {len(val_files)}")

    # Load model
    print(f"Loading model: {args.model_type} from {args.checkpoint}")
    model = load_model(args.model_type, args.checkpoint, device)
    params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {params / 1e6:.2f}M")

    apply_clahe = not args.no_clahe
    print(f"CLAHE: {'ON' if apply_clahe else 'OFF'}, Size: {args.size}, Threshold: {args.threshold}")

    # Inference
    all_preds = []
    all_targets = []

    with torch.no_grad():
        for fname in tqdm(val_files, desc="Evaluating"):
            img_path = os.path.join(args.img_dir, fname)
            gt_path = os.path.join(args.gt_dir, fname)

            image = load_image(img_path, args.size, apply_clahe=apply_clahe)
            mask = load_mask(gt_path, args.size)

            # Model inference
            img_tensor = torch.from_numpy(image).unsqueeze(0).to(device)  # (1, 3, H, W)
            output = model(img_tensor)  # (1, 1, H, W)
            pred_sigmoid = torch.sigmoid(output).cpu().numpy().squeeze()  # (H, W)

            all_preds.append(pred_sigmoid)
            all_targets.append(mask)

    # Compute global metrics (all pixels concatenated)
    all_preds_concat = np.concatenate([p.flatten() for p in all_preds])
    all_targets_concat = np.concatenate([t.flatten() for t in all_targets])
    global_metrics = compute_metrics(all_preds_concat, all_targets_concat, threshold=args.threshold)

    # Compute per-image F1
    per_image_f1_mean, per_image_f1_list = compute_per_image_f1(all_preds, all_targets, threshold=args.threshold)

    # Print results
    print("\n" + "=" * 60)
    print(f"MODEL: {args.model_type}")
    print(f"CHECKPOINT: {os.path.basename(args.checkpoint)}")
    print(f"CLAHE: {'ON' if apply_clahe else 'OFF'}, Size: {args.size}")
    print("=" * 60)
    print("\n--- Global Pixel-wise Metrics ---")
    for k, v in global_metrics.items():
        print(f"  {k:>6s}: {v:.4f}")
    print(f"\n--- Per-Image F1 (mean) ---")
    print(f"  F1 (per-image avg): {per_image_f1_mean:.4f}")
    print(f"  F1 range: [{min(per_image_f1_list):.4f}, {max(per_image_f1_list):.4f}]")
    print("=" * 60)


if __name__ == "__main__":
    main()
