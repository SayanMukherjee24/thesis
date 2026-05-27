"""
Part 1 — Training Script
Full training loop with:
  - LoRA fine-tuning on Bio_ClinicalBERT
  - Asymmetric Loss
  - AUC-ROC evaluation per epoch
  - WandB logging
  - Best checkpoint saving
"""
import os
import json
import torch
import numpy as np
import yaml
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, get_linear_schedule_with_warmup
from torch.optim import AdamW
from sklearn.metrics import roc_auc_score, f1_score
from pathlib import Path
from loguru import logger
import wandb
from tqdm import tqdm

from models.clinical_nlp_model import LightweightClinicalNLP, AsymmetricLoss, CHEXPERT_LABELS


# ==================== Dataset ====================
class MIMICCXRTextDataset(Dataset):
    def __init__(self, data_path: str, tokenizer, max_length: int = 512):
        with open(data_path) as f:
            self.data = json.load(f)
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        encoding = self.tokenizer(
            item["input_text"],
            max_length=self.max_length,
            truncation=True,
            padding="max_length",
            return_tensors="pt"
        )
        labels = torch.tensor(item["labels"], dtype=torch.float32)
        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "labels": labels,
            "study_id": item["study_id"],
        }


# ==================== Evaluation ====================
def evaluate(model, dataloader, device, threshold=0.5):
    model.eval()
    all_probs, all_labels = [], []

    with torch.no_grad():
        for batch in dataloader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].numpy()

            out = model(input_ids=input_ids, attention_mask=attention_mask)
            probs = torch.sigmoid(out["logits"]).cpu().numpy()

            all_probs.append(probs)
            all_labels.append(labels)

    all_probs = np.vstack(all_probs)
    all_labels = np.vstack(all_labels)

    # Per-class AUC-ROC
    aucs = []
    for i, label_name in enumerate(CHEXPERT_LABELS):
        if all_labels[:, i].sum() > 0:  # skip if no positive samples
            auc = roc_auc_score(all_labels[:, i], all_probs[:, i])
            aucs.append(auc)

    macro_auc = np.mean(aucs) if aucs else 0.0

    # Micro F1 at threshold
    preds = (all_probs >= threshold).astype(int)
    micro_f1 = f1_score(all_labels, preds, average="micro", zero_division=0)

    return {"macro_auc": macro_auc, "micro_f1": micro_f1, "per_class_auc": aucs}


# ==================== Training ====================
def train(config_path: str = "shared/configs/config.yaml"):
    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    p1 = cfg["part1"]
    device = torch.device(cfg["project"]["device"] if torch.cuda.is_available() else "cpu")
    seed = cfg["project"]["seed"]
    torch.manual_seed(seed)
    np.random.seed(seed)

    # WandB
    wandb.init(project=cfg["project"]["name"], name="part1_clinical_nlp", config=p1)

    # Tokenizer & Model
    tokenizer = AutoTokenizer.from_pretrained(p1["model_name"])
    model = LightweightClinicalNLP.from_config(config_path)
    model = model.to(device)

    trainable, total, pct = model.get_trainable_parameters()
    logger.info(f"Trainable: {trainable:,} / {total:,} ({pct:.2f}%)")

    # Datasets
    train_ds = MIMICCXRTextDataset("outputs/cache/train.json", tokenizer, p1["max_seq_length"])
    val_ds   = MIMICCXRTextDataset("outputs/cache/val.json",   tokenizer, p1["max_seq_length"])

    train_dl = DataLoader(train_ds, batch_size=p1["batch_size"], shuffle=True,  num_workers=4)
    val_dl   = DataLoader(val_ds,   batch_size=p1["batch_size"], shuffle=False, num_workers=4)

    # Loss, Optimizer, Scheduler
    criterion = AsymmetricLoss(gamma_neg=4.0, gamma_pos=0.0, clip=0.05)
    optimizer = AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=p1["learning_rate"],
        weight_decay=p1["weight_decay"]
    )
    total_steps = len(train_dl) * p1["num_epochs"]
    warmup_steps = int(total_steps * p1["warmup_ratio"])
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    best_auc = 0.0
    output_dir = Path(p1["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, p1["num_epochs"] + 1):
        model.train()
        epoch_losses = []

        pbar = tqdm(train_dl, desc=f"Epoch {epoch}/{p1['num_epochs']}")
        for batch in pbar:
            input_ids     = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels        = batch["labels"].to(device)

            optimizer.zero_grad()
            out = model(input_ids=input_ids, attention_mask=attention_mask)
            loss = criterion(out["logits"], labels)
            loss.backward()

            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()

            epoch_losses.append(loss.item())
            pbar.set_postfix({"loss": f"{loss.item():.4f}"})

        avg_loss = np.mean(epoch_losses)
        val_metrics = evaluate(model, val_dl, device)

        logger.info(
            f"Epoch {epoch}: loss={avg_loss:.4f}, "
            f"val_auc={val_metrics['macro_auc']:.4f}, "
            f"val_f1={val_metrics['micro_f1']:.4f}"
        )
        wandb.log({
            "epoch": epoch,
            "train/loss": avg_loss,
            "val/macro_auc": val_metrics["macro_auc"],
            "val/micro_f1": val_metrics["micro_f1"],
            "lr": scheduler.get_last_lr()[0],
        })

        # Save best checkpoint
        if val_metrics["macro_auc"] > best_auc:
            best_auc = val_metrics["macro_auc"]
            model.encoder.save_pretrained(output_dir / "best_model")
            tokenizer.save_pretrained(output_dir / "best_model")
            torch.save(model.classifier.state_dict(), output_dir / "best_classifier.pt")
            logger.success(f"New best AUC: {best_auc:.4f} — checkpoint saved.")

    wandb.finish()
    logger.success(f"Training complete. Best val AUC: {best_auc:.4f}")


if __name__ == "__main__":
    train()
