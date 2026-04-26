## Basic
import os
from argparse import ArgumentParser
from pathlib import Path
from tqdm import tqdm
import ssl
from utils import *
from itertools import cycle
from datetime import datetime
## DeepLearning
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import CosineAnnealingLR
import  lightning.pytorch as pl
from lightning.fabric import Fabric
from lightning.fabric.loggers import CSVLogger
## Model
from networks import net_factory
import segmentation_models_pytorch as smp
## Data & Augmentation
from dataset_3channel import ImageDataSet_Train, ImageDataSet_Valid, ImageDataSet_Semi2
from transforms import get_train_augmentation
from transforms.RandAugment import RandAugment_rgb_preserving
## Loss
from soft_cldice import Soft_clDice
## Visualization
import cv2
import numpy as np
## Initial
ssl._create_default_https_context = ssl._create_unverified_context


# ============================================================
# Structured Log Helpers
# ============================================================
def log_step(log_file, step_name, content):
    """Write structured log with step header"""
    with open(log_file, 'a') as f:
        f.write(f"\n{'='*80}\n")
        f.write(f"{step_name}\n")
        f.write(f"{'='*80}\n")
        f.write(content)

def log_append(log_file, content):
    """Append content to log without header"""
    with open(log_file, 'a') as f:
        f.write(content)

def log_warning(log_file, message):
    """Write warning message to log"""
    with open(log_file, 'a') as f:
        f.write(f"[WARNING] {message}\n")

def check_rgb_variance(tensor, log_file, label=""):
    """Check RGB channel variance to verify color is preserved.
    tensor shape: (B, 3, H, W) or (3, H, W)
    """
    if tensor.ndim == 3:
        tensor = tensor.unsqueeze(0)
    r_mean = tensor[:, 0].mean().item()
    g_mean = tensor[:, 1].mean().item()
    b_mean = tensor[:, 2].mean().item()
    rgb_variance = np.var([r_mean, g_mean, b_mean])
    with open(log_file, 'a') as f:
        f.write(f"[RGB CHECK] {label}\n")
        f.write(f"  R channel mean: {r_mean:.4f}\n")
        f.write(f"  G channel mean: {g_mean:.4f}\n")
        f.write(f"  B channel mean: {b_mean:.4f}\n")
        f.write(f"  RGB variance: {rgb_variance:.6f}")
        if rgb_variance < 0.0001:
            f.write(f" << LOW - color may be lost!\n")
        else:
            f.write(f" (color preserved)\n")
    if rgb_variance < 0.0001:
        log_warning(log_file, f"RGB variance < 0.0001 for {label} - Color information may be lost!")
    return rgb_variance

def save_comparison_images(imgs, labels, preds, save_dir, epoch, batch_idx, num_samples=3):
    """
    Save image, label, and prediction comparison for visual inspection

    Args:
        imgs: Input images (B, 3, H, W), range [0, 1], RGB format
        labels: Ground truth (B, 1, H, W), range [0, 1], binary {0, 1}
        preds: Model predictions (B, 1, H, W), raw logits
        save_dir: Directory to save images
        epoch: Current epoch number
        batch_idx: Current batch index
        num_samples: Number of samples to save from batch
    """
    # Create comparison directory
    comp_dir = save_dir / "comparisons-10_keepLoss" / f"epoch_{epoch}"
    comp_dir.mkdir(parents=True, exist_ok=True)

    # Convert to numpy and process predictions
    imgs_np = imgs.detach().cpu().numpy()
    labels_np = labels.detach().cpu().numpy()
    preds_np = torch.sigmoid(preds).detach().cpu().numpy()  # Convert logits to probabilities

    num_samples = min(num_samples, imgs.shape[0])

    for i in range(num_samples):
        # Extract single sample
        # For 3-channel RGB: (3, H, W) -> (H, W, 3)
        img = imgs_np[i].transpose(1, 2, 0)  # (H, W, 3) RGB
        label = labels_np[i, 0]  # (H, W)
        pred = preds_np[i, 0]    # (H, W)

        # Convert to [0, 255] uint8
        img_255 = (img * 255).astype(np.uint8)
        img_bgr = cv2.cvtColor(img_255, cv2.COLOR_RGB2BGR)  # RGB to BGR for cv2
        label_255 = (label * 255).astype(np.uint8)
        pred_255 = (pred * 255).astype(np.uint8)

        # Create binary prediction at threshold 0.5
        pred_binary = ((pred > 0.5).astype(np.float32) * 255).astype(np.uint8)

        # Create difference maps
        # False Positives (FP): pred=1, label=0 -> RED
        # False Negatives (FN): pred=0, label=1 -> BLUE
        # True Positives (TP): pred=1, label=1 -> GREEN
        fp_map = ((pred > 0.5) & (label < 0.5)).astype(np.uint8) * 255
        fn_map = ((pred <= 0.5) & (label > 0.5)).astype(np.uint8) * 255
        tp_map = ((pred > 0.5) & (label > 0.5)).astype(np.uint8) * 255

        # Create color-coded error map (BGR format for cv2)
        h, w = pred.shape
        error_map = np.zeros((h, w, 3), dtype=np.uint8)
        error_map[:, :, 2] = fp_map  # False Positive = RED
        error_map[:, :, 0] = fn_map  # False Negative = BLUE
        error_map[:, :, 1] = tp_map  # True Positive = GREEN

        # Save individual images
        sample_name = f"batch{batch_idx}_sample{i}"
        cv2.imwrite(str(comp_dir / f"{sample_name}_1_input.png"), img_bgr)
        cv2.imwrite(str(comp_dir / f"{sample_name}_2_label.png"), label_255)
        cv2.imwrite(str(comp_dir / f"{sample_name}_3_pred_prob.png"), pred_255)
        cv2.imwrite(str(comp_dir / f"{sample_name}_4_pred_binary.png"), pred_binary)
        cv2.imwrite(str(comp_dir / f"{sample_name}_5_error_map.png"), error_map)

        # Create side-by-side comparison
        comparison = np.hstack([
            img_bgr,
            cv2.cvtColor(label_255, cv2.COLOR_GRAY2BGR),
            cv2.cvtColor(pred_binary, cv2.COLOR_GRAY2BGR),
            error_map
        ])
        cv2.imwrite(str(comp_dir / f"{sample_name}_comparison.png"), comparison)

    return comp_dir

def create_model(norm=True, ema=False):
    # 3-channel RGB input, using ImageNet pretrained weights
    net = smp.Unet("timm-resnest101e", in_channels=3, classes=1)
    # timm-resnest101e efficientnet-b5 efficientnet-b6
    # net = net_factory('unet',1,1)  # 'unet','enet','pnet'

    model = net

    if ema:
        for param in model.parameters():
            param.detach_()
    return model

def save_model(fabric,model, best_target, current_target, save_dir, epoch, best_epoch):
    if current_target > best_target:
        model_path = os.path.join(save_dir,'best.pt')
        torch.save(model.state_dict(), model_path)
        best_target = current_target
        best_epoch = epoch
        return best_target, best_epoch
    else:
        return best_target, best_epoch

class Adaptive_threshold(object):
    def __init__(self, alpha=0.7):
        self.alpha = alpha
        self.loss = None
        self.loss2 = None
        self.confidence = 0.7  # Reduced from 0.9 to 0.7 for better pseudo-label coverage
        self.warmup = 0
        
    def __call__(self, loss):
        if self.loss is None:
            if self.warmup > 5:
                self.loss = loss
                self.loss2 = loss
            else:
                self.warmup = self.warmup + 1
        else:
            if loss < self.loss and loss < self.loss2:
                new_th = self.confidence * loss / self.loss
                ada_th = self.confidence * self.alpha + (1 - self.alpha) * new_th
                self.confidence = ada_th
                self.loss = loss
                self.loss2 = loss
            else:
                self.loss2 = loss
        # Lower minimum confidence from 0.6 to 0.5 for better adaptation
        if self.confidence < 0.5:
            self.confidence = 0.5

def ema_update(model_t, model_s, alpha=0.999):
    """Exponential Moving Average update: Teacher = alpha * Teacher + (1-alpha) * Student"""
    for t_param, s_param in zip(model_t.parameters(), model_s.parameters()):
        t_param.data.mul_(alpha).add_(s_param.data, alpha=1 - alpha)


def train(fabric, model, train_loader, loss, optimizer, scheduler, train_history, epoch, ada_th, log_file, mode="full_s3", fix=0, warmup_epochs=100):
    model_t, model_s = model
    optimizer_t, optimizer_s = optimizer
    scheduler_t, scheduler_s = scheduler
    train_loader_l, train_loader_u = train_loader
    loss_l, loss_u = loss

    model_t.train()
    model_s.train()
    su_loss = 0
    un_loss = 0
    threshold = ada_th.confidence
    is_first_batch = True  # Log details only for first batch per epoch

    # Fix 1+: delayed start — pure supervised during warmup
    effective_mode = mode
    if fix >= 1 and epoch < warmup_epochs:
        effective_mode = "supervised"

    # Fix 4+: high fixed threshold (0.9), no adaptive
    if fix >= 4:
        threshold = 0.9

    log_step(log_file, f"STEP 3-5: TRAINING EPOCH {epoch}",
        f"[TRAIN] Mode: {effective_mode} (fix={fix})\n"
        f"[TRAIN] Threshold: {threshold:.4f}\n"
        f"[TRAIN] Ramp-up input: epoch={epoch}\n\n")

    # === SUPERVISED MODE: pure supervised, no unlabeled data ===
    if effective_mode == "supervised":
        with tqdm(total=len(train_loader_l.dataset), desc="train ", unit="img",
                  bar_format='{l_bar}{bar:50}{r_bar}{bar:-10b}') as pbar:
            for batch_idx, (imgs, labels) in enumerate(train_loader_l):
                imgs, labels = imgs.float(), labels.float()
                optimizer_t.zero_grad()

                preds = model_t(imgs)
                loss_su = loss_l(preds, labels)
                su_loss += loss_su.detach().clone().item() / imgs.shape[0]

                fabric.backward(loss_su)
                torch.nn.utils.clip_grad_norm_(model_t.parameters(), max_norm=1.0)
                optimizer_t.step()

                if is_first_batch:
                    log_append(log_file,
                        f"--- SUPERVISED (batch 0) ---\n"
                        f"  Input:  {imgs.shape}\n"
                        f"  Output: {preds.shape}\n"
                        f"  Loss:   {loss_su.item():.6f}\n")
                    is_first_batch = False

                pbar.update(imgs.shape[0])

        scheduler_t.step()
        train_history["train"]["loss"].append(su_loss)
        return train_history

    # === FULL S3 AND OTHER ABLATION MODES ===
    with tqdm(total=len(train_loader_u.dataset), desc="train ", unit="img",
              bar_format='{l_bar}{bar:50}{r_bar}{bar:-10b}') as pbar:
        for batch_idx, ((imgs, labels), (un_w, un_s)) in enumerate(zip(cycle(train_loader_l), train_loader_u)):
            imgs, labels = imgs.float(), labels.float()
            un_w, un_s = un_w.float(), un_s.float()

            assert labels.ndim == 4
            assert labels.max() <= 1.0 and labels.min() >= 0
            optimizer_t.zero_grad()
            optimizer_s.zero_grad()
            un_batch_size = un_s.shape[0]

            # === STEP 3: Teacher Forward ===
            if effective_mode == "teacher_only":
                preds = model_t(imgs)
            elif fix >= 2:
                # Fix 2+: separate forward pass to avoid BN contamination
                preds = model_t(imgs)
                with torch.no_grad():
                    pred_w = model_t(un_w)
                pred_s = model_t(un_s)
            else:
                # Original: concat all images
                imgs_all = torch.cat((imgs, un_w, un_s))
                preds_all = model_t(imgs_all)
                preds, pred_w, pred_s = preds_all.split([imgs.shape[0], un_w.shape[0], un_s.shape[0]])
                del imgs_all, preds_all

            if batch_idx == 0 and epoch % 10 == 0:
                save_comparison_images(imgs, labels, preds, Path("./logs"), epoch, batch_idx, num_samples=2)

            if is_first_batch:
                log_append(log_file,
                    f"--- STEP 3: TEACHER FORWARD (batch 0) ---\n"
                    f"  Mode: {effective_mode}, Fix: {fix}\n"
                    f"  Separate forward: {fix >= 2}\n"
                    f"  Output: {preds.shape}\n")
                check_rgb_variance(imgs, log_file, f"Epoch {epoch} labeled batch")

            # === STEP 4: Loss Computation ===
            loss_su = loss_l(preds, labels)
            su_loss += loss_su.detach().clone().item() / imgs.shape[0]

            cons_loss_val = 0.0
            if effective_mode in ("pseudo_fixed", "pseudo_rampup", "full_s3"):
                if effective_mode == "pseudo_fixed":
                    cons_weight = 0.01
                else:
                    cons_weight = get_current_consistency_weight(epoch)
                mask = (torch.sigmoid(pred_w).ge(threshold)).to(dtype=torch.float32)
                pseudo_labels = torch.sigmoid(pred_w.detach()) * mask
                raw_cons_loss = loss_u(pred_s, pseudo_labels)
                cons_loss = cons_weight * raw_cons_loss
                cons_loss_val = cons_loss.detach().clone().item() / un_batch_size

                if is_first_batch:
                    total_pixels = mask.numel()
                    confident_pixels = mask.sum().item()
                    coverage_pct = confident_pixels / total_pixels * 100
                    log_append(log_file,
                        f"\n--- STEP 4: LOSS (batch 0) ---\n"
                        f"  [Supervised] loss: {loss_su.item():.6f}\n"
                        f"  [Pseudo] threshold: {threshold:.4f}, coverage: {coverage_pct:.1f}%\n"
                        f"  [Consistency] weight: {cons_weight:.6f}, loss: {cons_loss.item():.6f}\n"
                        f"  [Fix3] cons backprop to Teacher: {fix < 3}\n")
            else:
                cons_loss = torch.tensor(0.0, device=loss_su.device)
                if is_first_batch:
                    log_append(log_file,
                        f"\n--- STEP 4: LOSS (batch 0) ---\n"
                        f"  [Supervised] loss: {loss_su.item():.6f}\n"
                        f"  [Consistency] DISABLED (mode={effective_mode})\n")

            un_loss += cons_loss_val

            # Fix 3+: cons_loss does NOT backprop to Teacher
            if fix >= 3:
                t_loss = loss_su  # Teacher only learns from supervised loss
            else:
                t_loss = loss_su + cons_loss
            fabric.backward(t_loss)
            grad_norm_t = torch.nn.utils.clip_grad_norm_(model_t.parameters(), max_norm=1.0)
            optimizer_t.step()

            # === STEP 5: Student Learning ===
            if effective_mode == "full_s3":
                mask = (torch.sigmoid(pred_w.detach()).ge(threshold)).to(dtype=torch.float32)
                pseudo_labels = torch.sigmoid(pred_w.detach()) * mask
                student_pred = model_s(un_w)
                s_loss_u = loss_u(student_pred, pseudo_labels)

                # Fix 3+: add cons_loss to Student instead of Teacher
                if fix >= 3:
                    s_loss_total = s_loss_u + cons_loss.detach()  # Student gets consistency signal
                else:
                    s_loss_total = s_loss_u

                if is_first_batch:
                    log_append(log_file,
                        f"\n--- STEP 5: STUDENT LEARNING (batch 0) ---\n"
                        f"  Student loss: {s_loss_u.item():.6f}\n"
                        f"  Teacher grad norm: {grad_norm_t:.4f}\n")

                fabric.backward(s_loss_total)
                grad_norm_s = torch.nn.utils.clip_grad_norm_(model_s.parameters(), max_norm=1.0)
                if is_first_batch:
                    log_append(log_file, f"  Student grad norm: {grad_norm_s:.4f}\n")
                optimizer_s.step()

                # Fix 5: EMA update Teacher from Student
                if fix >= 5:
                    ema_update(model_t, model_s, alpha=0.999)

            if is_first_batch:
                is_first_batch = False

            pbar.update(un_batch_size)

    # Adaptive threshold update (skip for fix>=4 which uses fixed threshold)
    if effective_mode in ("pseudo_rampup", "full_s3") and fix < 4:
        ada_th(un_loss / len(train_loader_u))

    scheduler_t.step()
    scheduler_s.step()
    train_history["train"]["loss"].append(su_loss + un_loss)
    return train_history

def valid(fabric, model, valid_loader, train_history, log_file, epoch, save_dir=None):
    model.eval()
    v_SE = 0.0
    v_SP = 0.0
    v_PR = 0.0
    v_F1 = 0.0
    with torch.no_grad():
        with tqdm(total=len(valid_loader), desc="valid ", unit="img",
                    bar_format='{l_bar}{bar:50}{r_bar}{bar:-10b}') as pbar:
            for batch_idx, (imgs, labels) in enumerate(valid_loader):
                imgs, labels = imgs.float(), labels.float()
                preds = model(imgs)

                # Save comparison images for first batch
                if batch_idx == 0 and save_dir is not None:
                    save_comparison_images(imgs, labels, preds, save_dir, epoch, batch_idx, num_samples=3)

                # First batch NaN/Inf check
                if batch_idx == 0:
                    has_nan = torch.isnan(preds).any()
                    has_inf = torch.isinf(preds).any()
                    if has_nan or has_inf:
                        log_warning(log_file, f"Validation epoch {epoch}: preds contain NaN={has_nan.item()}, Inf={has_inf.item()}")

                SP = get_specificity(preds, labels)
                SE = get_sensitivity(preds, labels)
                PR = get_precision(preds, labels)
                F1 = get_F1(preds, labels)
                v_SE += SE
                v_SP += SP
                v_PR += PR
                v_F1 += F1
                pbar.update(imgs.shape[0])

    avg_SE = v_SE / len(valid_loader)
    avg_SP = v_SP / len(valid_loader)
    avg_PR = v_PR / len(valid_loader)
    avg_F1 = v_F1 / len(valid_loader)

    train_history["valid"]["SE"].append(avg_SE)
    train_history["valid"]["SP"].append(avg_SP)
    train_history["valid"]["PR"].append(avg_PR)
    train_history["valid"]["F1"].append(avg_F1)

    # STEP 6: Structured validation log
    log_step(log_file, f"STEP 6: VALIDATION EPOCH {epoch}",
        f"[VALID] Sensitivity (SE): {avg_SE:.4f}\n"
        f"[VALID] Specificity (SP): {avg_SP:.4f}\n"
        f"[VALID] Precision (PR):   {avg_PR:.4f}\n"
        f"[VALID] F1/Dice:          {avg_F1:.4f}\n")

    logs = {'valid_dice_score': avg_F1,
            'valid_precision': avg_PR,
            'valid_sensitivity': avg_SE,
            'valid_specificity': avg_SP,
            }
    fabric.log_dict(logs)
    return train_history, avg_F1

def main(args):
    # Setup log file
    args.s_dir.mkdir(exist_ok=True, parents=True)
    log_file = args.s_dir / "training_flow_log_0310.txt"

    # ================================================================
    # [INIT] Header + Script Info
    # ================================================================
    from PIL import Image as PILImage
    init_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with open(log_file, 'w') as f:
        f.write("="*80 + "\n")
        f.write("          S3 TRAINING FLOW LOG - FIVES 3-Channel RGB\n")
        f.write("="*80 + "\n\n")
        f.write(f"[INIT] {init_time}\n")
        f.write(f"  Script: train_s3_FIVES_origin_2.py\n")
        f.write(f"  Dataset module: dataset_3channel.py\n")
        f.write(f"  Augmentation: RandAugment_rgb_preserving\n")
        f.write(f"  Model: smp.Unet(timm-resnest101e, in_ch=3, ImageNet pretrained)\n\n")

        # Hyperparameter summary
        f.write("[HYPERPARAMETERS]\n")
        f.write(f"  Learning rate:   {args.lr}\n")
        f.write(f"  Batch size (L):  {args.bl}\n")
        f.write(f"  Batch size (U):  {args.bu}\n")
        f.write(f"  Epochs:          {args.e}\n")
        f.write(f"  Image size:      {args.size}\n")
        f.write(f"  GPU:             {args.g}\n")
        f.write(f"  Num workers:     {args.c}\n")
        f.write(f"  Loss:            Soft_clDice (supervised) + BCE (unsupervised)\n")
        f.write(f"  Precision:       16-mixed\n")
        f.write(f"  Optimizer:       AdamW (wd=1e-2)\n")
        f.write(f"  Scheduler:       CosineAnnealingLR\n\n")

        # Paths
        f.write("[PATHS]\n")
        f.write(f"  Image dir:       {args.i_dir} (exists: {args.i_dir.exists()})\n")
        f.write(f"  Label dir:       {args.l_dir} (exists: {args.l_dir.exists()})\n")
        f.write(f"  Save dir:        {args.s_dir}\n")
        f.write(f"  Labeled txt:     {args.t_txt_path}\n")
        f.write(f"  Unlabeled txt:   {args.t_un_txt_path}\n")
        f.write(f"  Validation txt:  {args.v_txt_path}\n\n")

    # Dataset size check
    try:
        with open(args.t_txt_path, 'r') as txt_f:
            labeled_files = [line.strip() for line in txt_f.readlines()]
        with open(args.t_un_txt_path, 'r') as txt_f:
            unlabeled_files = [line.strip() for line in txt_f.readlines()]
        with open(args.v_txt_path, 'r') as txt_f:
            val_files = [line.strip() for line in txt_f.readlines()]

        log_append(log_file,
            f"[DATASET SUMMARY]\n"
            f"  Labeled samples:   {len(labeled_files)}\n"
            f"  Unlabeled samples: {len(unlabeled_files)}\n"
            f"  Validation samples:{len(val_files)}\n\n")

        # First image PIL mode + shape verification
        first_file = labeled_files[0]
        img_path = args.i_dir / first_file
        label_path = args.l_dir / first_file
        if img_path.exists():
            pil_img = PILImage.open(str(img_path))
            img_raw = cv2.imread(str(img_path), cv2.IMREAD_UNCHANGED)
            log_append(log_file,
                f"[FIRST IMAGE CHECK] {first_file}\n"
                f"  PIL mode:          {pil_img.mode}\n"
                f"  PIL size (W,H):    {pil_img.size}\n"
                f"  Raw shape (cv2):   {img_raw.shape if img_raw is not None else 'Failed'}\n"
                f"  Raw dtype:         {img_raw.dtype if img_raw is not None else 'N/A'}\n"
                f"  Raw range:         [{img_raw.min()}, {img_raw.max()}]\n")
            if pil_img.mode != 'RGB':
                log_warning(log_file, f"First image PIL mode is '{pil_img.mode}', expected 'RGB'!")
            pil_img.close()

        if label_path.exists():
            label_raw = cv2.imread(str(label_path), cv2.IMREAD_UNCHANGED)
            log_append(log_file,
                f"[FIRST LABEL CHECK] {first_file}\n"
                f"  Shape:             {label_raw.shape if label_raw is not None else 'Failed'}\n"
                f"  Unique values:     {np.unique(label_raw).tolist() if label_raw is not None else 'N/A'}\n"
                f"  Binary mask:       {len(np.unique(label_raw)) == 2 if label_raw is not None else 'N/A'}\n\n")

        # Validation files pairing check
        missing_imgs = [f for f in val_files[:5] if not (args.i_dir / f).exists()]
        missing_labels = [f for f in val_files[:5] if not (args.l_dir / f).exists()]
        if missing_imgs or missing_labels:
            log_warning(log_file, f"Missing val images: {missing_imgs}, Missing val labels: {missing_labels}")

    except Exception as e:
        log_warning(log_file, f"Dataset check failed: {str(e)}")

    moving_dot_product = torch.empty(1)
    limit = 3.0 ** (0.5)  # 3 = 6 / (f_in + f_out)
    nn.init.uniform_(moving_dot_product, -limit, limit)
    train_history = createTrainHistory(["loss", "SE", "SP", "PR", "F1"])
    csv_logger = CSVLogger(root_dir=args.s_dir)
    fabric = Fabric(accelerator="gpu", 
                    devices=[args.g],
                    precision="16-mixed",
                    loggers=csv_logger)
    fabric.launch()
    """
    Setup Model, Optimizer, Scheduler, Loss
    Option: pytorch 2.0 compile model
    """
    model_t = create_model()
    model_s = create_model()
    print("=" * 50)
    print("teacher model parameters: {:.2f}M".format(sum(p.numel() for p in model_t.parameters())/1e6))
    print("student model parameters: {:.2f}M".format(sum(p.numel() for p in model_s.parameters())/1e6))
    print("=" * 50)

    # Model architecture structured log
    t_params = sum(p.numel() for p in model_t.parameters()) / 1e6
    s_params = sum(p.numel() for p in model_s.parameters()) / 1e6
    log_step(log_file, "MODEL ARCHITECTURE",
        f"[MODEL] Teacher: {type(model_t).__name__} ({t_params:.2f}M params)\n"
        f"[MODEL] Student: {type(model_s).__name__} ({s_params:.2f}M params)\n"
        f"[MODEL] Encoder: timm-resnest101e, in_channels=3, ImageNet pretrained\n"
        f"[MODEL] Expected input:  (B, 3, {args.size[0]}, {args.size[1]})\n"
        f"[MODEL] Expected output: (B, 1, {args.size[0]}, {args.size[1]})\n")

    # Dummy forward pass to verify shapes (batch_size=2 to avoid BatchNorm issues)
    dummy_input = torch.randn(2, 3, args.size[0], args.size[1])
    model_t.eval()
    model_s.eval()
    with torch.no_grad():
        dummy_output_t = model_t(dummy_input)
    model_t.train()
    model_s.train()
    log_append(log_file,
        f"[MODEL VERIFY] Dummy input:  {dummy_input.shape}\n"
        f"[MODEL VERIFY] Dummy output: {dummy_output_t.shape}\n"
        f"[MODEL VERIFY] Logits range: [{dummy_output_t.min().item():.4f}, {dummy_output_t.max().item():.4f}]\n\n")

    loss = Soft_clDice(iter_=5, alpha=0.5, smooth=1.)
    loss_un = nn.BCEWithLogitsLoss()  # No pos_weight; for soft pseudo labels

    log_append(log_file,
        f"[LOSS] Supervised:   Soft_clDice (iter=5, alpha=0.5)\n"
        f"[LOSS] Unsupervised: BCEWithLogitsLoss (no pos_weight)\n\n")
    # Switch to AdamW for better stability with pretrained weights
    # AdamW advantages: adaptive learning rates, better for fine-tuning, less sensitive to LR
    optimizer_t = torch.optim.AdamW(
        params=model_t.parameters(),
        lr=args.lr,
        betas=(0.9, 0.999),
        weight_decay=1e-2  # Higher weight decay for AdamW
    )
    scheduler_t = CosineAnnealingLR(optimizer=optimizer_t, T_max=300)

    optimizer_s = torch.optim.AdamW(
        params=model_s.parameters(),
        lr=args.lr,
        betas=(0.9, 0.999),
        weight_decay=1e-2
    )
    scheduler_s = CosineAnnealingLR(optimizer=optimizer_s, T_max=300)
    # scheduler_s = get_cosine_schedule_with_warmup(optimizer=optimizer_s, num_training_steps=600)
    model_t, optimizer_t = fabric.setup(model_t, optimizer_t)
    model_s, optimizer_s = fabric.setup(model_s, optimizer_s)
    # ================================================================
    # STEP 1: DATA LOADING
    # ================================================================
    train_dataset = ImageDataSet_Train(
        txt_path=args.t_txt_path,
        img_dir=args.i_dir,
        label_dir=args.l_dir,
        size=args.size,
        transform=get_train_augmentation())
    valid_dataset = ImageDataSet_Valid(
        txt_path=args.v_txt_path,
        img_dir=args.i_dir,
        label_dir=args.l_dir,
        size=args.size,
        sort=True)
    train_dataset_u = ImageDataSet_Semi2(
        un_txtPath=args.t_un_txt_path,
        img_dir=args.i_dir,
        size=args.size,
        transform=RandAugment_rgb_preserving(1, 20),
        transform_weak=weak_aug()
    )
    train_loader = DataLoader(
        dataset=train_dataset,
        batch_size=args.bl,
        num_workers=args.c,
        shuffle=True,
        pin_memory=True,
        drop_last=True,)
    train_loader_u = DataLoader(
        dataset=train_dataset_u,
        batch_size=args.bu,
        shuffle=True,
        num_workers=args.c,
        pin_memory=True,
        drop_last=True,)
    valid_loader = DataLoader(
        dataset=valid_dataset,
        batch_size=1,
        num_workers=args.c,
        shuffle=False,
        pin_memory=True)
    train_loader = fabric.setup_dataloaders(train_loader)
    train_loader_u = fabric.setup_dataloaders(train_loader_u)
    valid_loader = fabric.setup_dataloaders(valid_loader)

    log_step(log_file, "STEP 1: DATA LOADING",
        f"[DATA] Labeled dataset:   {len(train_dataset)} samples, batch_size={args.bl}\n"
        f"[DATA] Unlabeled dataset: {len(train_dataset_u)} samples, batch_size={args.bu}\n"
        f"[DATA] Validation dataset:{len(valid_dataset)} samples, batch_size=1\n"
        f"[DATA] Labeled batches:   {len(train_loader)}\n"
        f"[DATA] Unlabeled batches: {len(train_loader_u)}\n"
        f"[DATA] Validation batches:{len(valid_loader)}\n\n")

    # ================================================================
    # DATA VERIFICATION: Check first 3 images from each split
    # ================================================================
    log_append(log_file, "[DATA VERIFICATION] Checking first 3 images from each split...\n")
    for split_name, txt_path in [("labeled", args.t_txt_path), ("unlabeled", args.t_un_txt_path), ("val", args.v_txt_path)]:
        try:
            with open(txt_path, 'r') as f:
                files = [line.strip() for line in f.readlines() if line.strip()][:3]
            for fname in files:
                img_path = args.i_dir / fname
                if img_path.exists():
                    pil_img = PILImage.open(str(img_path))
                    arr = np.array(pil_img)
                    is_rgb = (pil_img.mode == 'RGB')
                    if is_rgb:
                        r, g, b = arr[:,:,0], arr[:,:,1], arr[:,:,2]
                        channels_differ = not (np.array_equal(r, g) and np.array_equal(g, b))
                    else:
                        channels_differ = False
                    log_append(log_file,
                        f"  [{split_name}] {fname}: mode={pil_img.mode}, shape={arr.shape}, "
                        f"RGB_channels_differ={channels_differ}\n")
                    if not is_rgb:
                        log_warning(log_file, f"{fname} is NOT RGB (mode={pil_img.mode})! 3-channel training expects RGB images.")
                    if is_rgb and not channels_differ:
                        log_warning(log_file, f"{fname} is RGB but R==G==B — effectively grayscale!")
                    pil_img.close()
        except Exception as e:
            log_warning(log_file, f"{split_name} verification failed: {e}")
    log_append(log_file, "\n")

    # ================================================================
    # STEP 2: AUGMENTATION PIPELINE
    # ================================================================
    log_step(log_file, "STEP 2: AUGMENTATION PIPELINE",
        f"[AUG] Labeled Data:\n"
        f"  albumentations (flip, rotate, etc.)\n"
        f"[AUG] Unlabeled Data:\n"
        f"  Weak: rotation(-90/0/90) + hflip + vflip\n"
        f"  Strong: RandAugment_rgb_preserving(n=1, m=20)\n"
        f"    Pool: [Brightness, Contrast, Sharpness, Blur, Smooth, Detail]\n\n")

    # First batch RGB variance check
    try:
        first_batch_l = next(iter(train_loader))
        first_imgs_l = first_batch_l[0]
        check_rgb_variance(first_imgs_l, log_file, "First labeled batch")

        first_batch_u = next(iter(train_loader_u))
        first_un_w, first_un_s = first_batch_u
        check_rgb_variance(first_un_w, log_file, "First unlabeled weak batch")
        check_rgb_variance(first_un_s, log_file, "First unlabeled strong batch (augmented)")
        log_append(log_file, "\n")
    except Exception as e:
        log_warning(log_file, f"First batch RGB check failed: {str(e)}")
    
    best_target = 0
    best_epoch = 0
    patience = 50  # Early stopping patience
    ada_th = Adaptive_threshold()

    # Select validation model based on mode
    if args.fix > 0:
        val_model = model_t  # Fix mode: always validate with Teacher
    elif args.mode == "full_s3":
        val_model = model_s  # Original S3: validate with Student
    else:
        val_model = model_t  # All other modes: validate with Teacher
    save_model_ref = val_model

    for epoch in range(args.e):
        train_history = train(fabric, [model_t, model_s],
                              [train_loader, train_loader_u],
                              [loss, loss_un],
                              [optimizer_t, optimizer_s],
                              [scheduler_t, scheduler_s], train_history, epoch, ada_th, log_file,
                              mode=args.mode, fix=args.fix, warmup_epochs=args.warmup_epochs)
        train_history, current_target = valid(fabric, val_model, valid_loader, train_history, log_file, epoch, save_dir=args.s_dir)
        best_target, best_epoch = save_model(fabric, save_model_ref, best_target, current_target, args.s_dir, epoch, best_epoch)

        # Console output
        ep_loss = train_history['train']['loss'][epoch]
        ep_SE = train_history['valid']['SE'][epoch]
        ep_SP = train_history['valid']['SP'][epoch]
        ep_PR = train_history['valid']['PR'][epoch]
        ep_F1 = train_history['valid']['F1'][epoch]
        is_best = "*" if current_target >= best_target else ""

        print(f"Epoch {epoch + 1:03d} "
              f"loss: {ep_loss:2.5f}, "
              f"SE: {ep_SE:2.5f}, SP: {ep_SP:2.5f}, "
              f"PR: {ep_PR:2.5f}, F1: {ep_F1:2.5f} {is_best}")
        print(f"Best F1/DSC {best_target:.5f} on Epoch {best_epoch} / th {ada_th.confidence:.4f}")

        # EPOCH SUMMARY table in log
        if epoch == 0:
            log_step(log_file, "EPOCH SUMMARY",
                f"{'Epoch':>5s}   {'Loss':>8s}    {'SE':>6s}   {'SP':>6s}   {'PR':>6s}   {'F1':>6s}   {'Best':>4s}   {'Threshold':>9s}\n"
                f"{'-----':>5s}   {'------':>8s}    {'------':>6s}   {'------':>6s}   {'------':>6s}   {'------':>6s}   {'----':>4s}   {'---------':>9s}\n")

        best_mark = "*" if current_target >= best_target else ""
        log_append(log_file,
            f"{epoch + 1:5d}   {ep_loss:8.4f}    {ep_SE:6.4f}   {ep_SP:6.4f}   {ep_PR:6.4f}   {ep_F1:6.4f}   {best_mark:>4s}   {ada_th.confidence:9.4f}\n")

        # Early stopping (account for warmup period in fix mode)
        min_epoch_for_stop = args.warmup_epochs + 50 if args.fix >= 1 else 50
        if epoch - best_epoch >= patience and epoch > min_epoch_for_stop:
            log_warning(log_file, f"Early stopping at epoch {epoch}. Best F1={best_target:.4f} at epoch {best_epoch}.")
            print(f"Early stopping at epoch {epoch}. Best F1={best_target:.4f} at epoch {best_epoch}.")
            break
    #     vis_pl(model_t, model_s)
    # vis_pl.save_result()
    fabric.logger.save()
    saveDict(args.s_dir/'train_history.pickle', train_history)
    from test import test
    test(fabric, val_model, valid_loader, args.s_dir)
    return

if __name__ == "__main__":
    pl.seed_everything(1234)
    parser = ArgumentParser()
    parser.add_argument("--bl", "--batch_size_labeled", default=2, type=int)  # For 1024x1024 resolution
    parser.add_argument("--bu", "--batch_size_un", default=2, type=int)  # For 1024x1024 resolution
    parser.add_argument("--e", "--Epoch", default=1000, type=int)
    parser.add_argument("--c", "--cpu_core", default=10, type=int)
    parser.add_argument("--g", "--gpu", default=0, type=int) #use 0 or 2
    """
    FIVES Dataset - 3-channel RGB
    """
    parser.add_argument("--size", "--image_size", default=(1024,1024))  # Reduced from 2048 due to GPU memory
    parser.add_argument("--i_dir", type=Path, default=Path("/home/sdb_data/nnUNet-exp/109368532/FIVES_Dataset_Origin/train_3channel/Original"))
    parser.add_argument("--l_dir", type=Path, default=Path("/home/sdb_data/nnUNet-exp/109368532/FIVES_Dataset_Origin/train_3channel/Ground truth"))
    parser.add_argument("--s_dir", type=Path, default=Path("./logs/FIVES/S3_pretrained"))
    parser.add_argument("--t_txt_path", type=str, default="./data/fives/labeled.txt")
    parser.add_argument("--t_un_txt_path", type=str, default="./data/fives/unlabeled.txt")
    parser.add_argument("--v_txt_path", type=str, default="./data/fives/val.txt")
    """
    STARE Dataset Labeled 20 and Unlabeled 377
    Dataset split to train and valid : 18/2
    Image resize to (704,704)
    """
    # parser.add_argument("--size", "--image_size", default=(704,704))
    # parser.add_argument("--i_dir", "--img_dir", default=Path("./data/stare/original"))
    # parser.add_argument("--l_dir", "--label_dir", default=Path("./data/stare/label"))
    # parser.add_argument("--s_dir", "--save_dir", default=Path("./logs/STARE/F6/18_377/S3_best2"))
    # parser.add_argument("--t_txt_path", "--train_txt_path", default="./data/stare/train6.txt")
    # parser.add_argument("--t_un_txt_path", "--train_un_txt_path", default="./data/stare/unlabeled.txt") # unlabeled_clean
    # parser.add_argument("--v_txt_path", "--valid_txt_path", default="./data/stare/val6.txt")
    """
    DCA1 Dataset Labeled 134
    Dataset split to train and valid : 100/34
    Image resize to (320,320)
    """
    # parser.add_argument("--size", "--image_size", default=(320,320))
    # parser.add_argument("--i_dir", "--img_dir", default=Path("./data/DCA1/img"))
    # parser.add_argument("--l_dir", "--label_dir", default=Path("./data/DCA1/gt"))
    # parser.add_argument("--s_dir", "--save_dir", default=Path("./logs/DCA1/5_95/S3"))
    # parser.add_argument("--t_txt_path", "--train_txt_path", default="./data/DCA1/DCA1_train_l_5.txt") # DCA1_train_l_5 DCA1_train_l_10
    # parser.add_argument("--t_un_txt_path", "--train_un_txt_path", default="./data/DCA1/DCA1_train_u_95.txt") # DCA1_train_u_95 DCA1_train_u_90 
    # parser.add_argument("--v_txt_path", "--valid_txt_path", default="./data/DCA1/DCA1_val_34.txt")
    
    parser.add_argument("--lr", "--learning_rate", default=5e-5)  # Reduced from 1e-4 to prevent gradient explosion
    # pretrained_path removed - using ImageNet pretrained weights instead
    parser.add_argument("--mode", type=str, default="full_s3",
                        choices=["supervised", "teacher_only", "pseudo_fixed", "pseudo_rampup", "full_s3"],
                        help="Ablation mode: supervised=pure supervised, full_s3=original S3")
    parser.add_argument("--fix", type=int, default=0, choices=[0, 1, 2, 3, 4, 5],
                        help="Fix level: 0=original S3, 1=delayed start, 2=+separate fwd, 3=+no cons backprop, 4=+high threshold, 5=+EMA")
    parser.add_argument("--warmup_epochs", type=int, default=100,
                        help="Number of warmup epochs before enabling pseudo labels (fix>=1)")
    args = parser.parse_args()
    if args.fix > 0:
        args.mode = "full_s3"  # fix mode overrides mode
    
    begin_time = datetime.now()
    main(args)
    finish_time = datetime.now()
    print("*" * 150)
    print(f"training end at {finish_time}")
    print(f"Total Training Time : {finish_time - begin_time}")
    print("*" * 150)