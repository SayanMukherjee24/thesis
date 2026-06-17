"""
Training Script: Full Multimodal Pipeline
Trains the MultiModal model on IU-CXR dataset.

Features:
- Automatic device detection (M1 MPS, CUDA GPU, or CPU)
- Asymmetric Loss for imbalanced medical labels
- AUC-ROC evaluation per disease
- Best model checkpointing
- Clean progress logging
"""

import os
import sys
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score
from tqdm import tqdm

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from dataset_loader import IUCXRDataset, LABELS
from models.multimodal_model import MultiModalDiagnosisModel

# ============================================================
# CONFIGURATION — Change these values if needed
# ============================================================
CONFIG = {
    "csv_path":    "data/iu-cxr/preprocessed_reports.csv",
    "images_dir":  "data/iu-cxr/images",
    "output_dir":  "outputs/",
    "batch_size":  8,           # Reduce to 4 if you run out of memory
    "num_epochs":  20,
    "lr":          2e-4,
    "weight_decay": 1e-4,
    "num_classes": 7,
    "image_size":  224,
    "max_text_len": 256,
}
# ============================================================


def get_device():
    """Automatically picks the best available device."""
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"[Device] Using NVIDIA GPU: {torch.cuda.get_device_name(0)}")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
        print("[Device] Using Apple M1/M2 MPS (built-in GPU) ✓")
    else:
        device = torch.device("cpu")
        print("[Device] Using CPU (no GPU detected)")
    return device


class AsymmetricLoss(nn.Module):
    """
    Asymmetric Loss for multi-label classification on imbalanced medical datasets.
    Penalizes false negatives (missing a disease) more than false positives.
    Source: Ben-Baruch et al., 2021
    """
    def __init__(self, gamma_neg=4, gamma_pos=0, clip=0.05):
        super().__init__()
        self.gamma_neg = gamma_neg
        self.gamma_pos = gamma_pos
        self.clip = clip

    def forward(self, logits, targets):
        probs = torch.sigmoid(logits)
        probs_neg = 1 - probs

        if self.clip > 0:
            probs_neg = (probs_neg + self.clip).clamp(max=1)

        loss_pos = targets       * torch.log(probs.clamp(min=1e-8))
        loss_neg = (1 - targets) * torch.log(probs_neg.clamp(min=1e-8))

        loss = loss_pos * (1 - probs) ** self.gamma_pos + \
               loss_neg * probs      ** self.gamma_neg

        return -loss.mean()


def evaluate(model, loader, device):
    """Runs evaluation and returns mean AUC-ROC across all 7 diseases."""
    model.eval()
    all_labels = []
    all_probs  = []

    with torch.no_grad():
        for batch in loader:
            image         = batch["image"].to(device)
            input_ids     = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels        = batch["labels"]

            logits, _ = model(image, input_ids, attention_mask)
            probs = torch.sigmoid(logits).cpu()

            all_labels.append(labels.numpy())
            all_probs.append(probs.numpy())

    all_labels = np.concatenate(all_labels, axis=0)
    all_probs  = np.concatenate(all_probs,  axis=0)

    # Compute AUC per disease (only for diseases that appear in validation set)
    aucs = []
    for i, label in enumerate(LABELS):
        if all_labels[:, i].sum() > 0:
            auc = roc_auc_score(all_labels[:, i], all_probs[:, i])
            aucs.append(auc)
        else:
            aucs.append(float("nan"))

    mean_auc = np.nanmean(aucs)
    return mean_auc, aucs


def train():
    print("\n" + "="*60)
    print("  M.Tech Thesis: Multimodal Training")
    print("="*60)

    device = get_device()
    os.makedirs(CONFIG["output_dir"], exist_ok=True)

    # ---- Datasets ----
    print("\n[1/4] Loading datasets...")
    train_dataset = IUCXRDataset(
        csv_path=CONFIG["csv_path"],
        images_dir=CONFIG["images_dir"],
        split="train"
    )
    val_dataset = IUCXRDataset(
        csv_path=CONFIG["csv_path"],
        images_dir=CONFIG["images_dir"],
        split="val"
    )

    train_loader = DataLoader(train_dataset, batch_size=CONFIG["batch_size"],
                              shuffle=True,  num_workers=0, pin_memory=False)
    val_loader   = DataLoader(val_dataset,   batch_size=CONFIG["batch_size"],
                              shuffle=False, num_workers=0, pin_memory=False)

    # ---- Model ----
    print("\n[2/4] Building model...")
    model = MultiModalDiagnosisModel(
        image_size=CONFIG["image_size"],
        num_classes=CONFIG["num_classes"]
    ).to(device)

    # ---- Loss & Optimizer ----
    print("\n[3/4] Setting up training...")
    criterion = AsymmetricLoss()
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=CONFIG["lr"],
        weight_decay=CONFIG["weight_decay"]
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=CONFIG["num_epochs"]
    )

    # ---- Training Loop ----
    print("\n[4/4] Starting training...\n")
    best_auc   = 0.0
    log_rows   = []

    for epoch in range(1, CONFIG["num_epochs"] + 1):
        model.train()
        total_loss = 0.0

        progress = tqdm(train_loader, desc=f"Epoch {epoch:02d}/{CONFIG['num_epochs']}")

        for batch in progress:
            image          = batch["image"].to(device)
            input_ids      = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels         = batch["labels"].to(device)

            optimizer.zero_grad()
            logits, _ = model(image, input_ids, attention_mask)
            loss = criterion(logits, labels)
            loss.backward()

            # Gradient clipping (prevents exploding gradients)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            total_loss += loss.item()
            progress.set_postfix(loss=f"{loss.item():.4f}")

        scheduler.step()
        avg_loss = total_loss / len(train_loader)

        # --- Validation ---
        mean_auc, per_disease_aucs = evaluate(model, val_loader, device)

        print(f"\nEpoch {epoch:02d} | Loss: {avg_loss:.4f} | Mean AUC: {mean_auc:.4f}")
        for i, label in enumerate(LABELS):
            auc_str = f"{per_disease_aucs[i]:.4f}" if not np.isnan(per_disease_aucs[i]) else "N/A"
            print(f"  {label:<20} AUC: {auc_str}")

        log_rows.append({
            "epoch": epoch,
            "train_loss": avg_loss,
            "mean_auc": mean_auc,
            **{f"auc_{l}": per_disease_aucs[i] for i, l in enumerate(LABELS)}
        })

        # --- Save Best Model ---
        if mean_auc > best_auc:
            best_auc = mean_auc
            ckpt_path = os.path.join(CONFIG["output_dir"], "best_model.pt")
            torch.save(model.state_dict(), ckpt_path)
            print(f"  *** New best model saved! AUC: {best_auc:.4f} ***")

        print()

    # --- Save training log to CSV ---
    log_df = pd.DataFrame(log_rows)
    log_path = os.path.join(CONFIG["output_dir"], "training_log.csv")
    log_df.to_csv(log_path, index=False)
    print(f"\n[Done] Training complete! Best AUC: {best_auc:.4f}")
    print(f"[Done] Training log saved to: {log_path}")
    print(f"[Done] Best model saved to:   {CONFIG['output_dir']}best_model.pt")


if __name__ == "__main__":
    train()
