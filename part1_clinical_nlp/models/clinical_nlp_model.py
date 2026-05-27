"""
Part 1 — Lightweight Clinical NLP Model
Architecture: Distilled Bio_ClinicalBERT + LoRA fine-tuning
Task: Multi-label chest disease classification
"""
import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer
from peft import get_peft_model, LoraConfig, TaskType
from typing import Optional
import yaml


CHEXPERT_LABELS = [
    "No Finding", "Enlarged Cardiomediastinum", "Cardiomegaly",
    "Lung Opacity", "Lung Lesion", "Edema", "Consolidation",
    "Pneumonia", "Atelectasis", "Pneumothorax", "Pleural Effusion",
    "Pleural Other", "Fracture", "Support Devices"
]


class ClinicalClassificationHead(nn.Module):
    """Multi-label classification head with dropout regularization."""
    def __init__(self, hidden_size: int, num_labels: int, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.dense = nn.Linear(hidden_size, hidden_size // 2)
        self.activation = nn.GELU()
        self.classifier = nn.Linear(hidden_size // 2, num_labels)

    def forward(self, pooled_output: torch.Tensor) -> torch.Tensor:
        x = self.dropout(pooled_output)
        x = self.dense(x)
        x = self.activation(x)
        x = self.dropout(x)
        return self.classifier(x)  # raw logits, no sigmoid (used in loss)


class LightweightClinicalNLP(nn.Module):
    """
    Part 1 Model:
    - Bio_ClinicalBERT backbone (optionally distilled to 6 layers)
    - LoRA adapters for efficient fine-tuning
    - Multi-label classification head
    - Returns both logits and CLS embeddings (for downstream fusion in Part 2)
    """

    def __init__(
        self,
        model_name: str = "emilyalsentzer/Bio_ClinicalBERT",
        num_labels: int = 14,
        lora_r: int = 16,
        lora_alpha: int = 32,
        lora_dropout: float = 0.1,
        lora_target_modules: list = None,
        classifier_dropout: float = 0.1,
    ):
        super().__init__()
        self.num_labels = num_labels
        self.label_names = CHEXPERT_LABELS

        # Load base encoder
        self.encoder = AutoModel.from_pretrained(model_name)
        hidden_size = self.encoder.config.hidden_size

        # Apply LoRA adapters
        if lora_target_modules is None:
            lora_target_modules = ["query", "value"]

        lora_config = LoraConfig(
            task_type=TaskType.FEATURE_EXTRACTION,
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            target_modules=lora_target_modules,
            bias="none",
        )
        self.encoder = get_peft_model(self.encoder, lora_config)

        # Classification head
        self.classifier = ClinicalClassificationHead(
            hidden_size=hidden_size,
            num_labels=num_labels,
            dropout=classifier_dropout,
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        token_type_ids: Optional[torch.Tensor] = None,
    ) -> dict:
        outputs = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            output_attentions=True,     # needed for attention-based interpretability
            output_hidden_states=True,  # needed for Integrated Gradients
        )

        # CLS token representation
        cls_embedding = outputs.last_hidden_state[:, 0, :]  # (B, H)

        # Classification logits
        logits = self.classifier(cls_embedding)  # (B, num_labels)

        return {
            "logits": logits,
            "cls_embedding": cls_embedding,               # for Part 2 fusion
            "last_hidden_state": outputs.last_hidden_state,  # for Integrated Gradients
            "attentions": outputs.attentions,             # for attention viz
        }

    def get_trainable_parameters(self) -> tuple:
        """Print trainable vs total parameters (LoRA efficiency check)."""
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.parameters())
        pct = 100 * trainable / total
        return trainable, total, pct

    @classmethod
    def from_config(cls, config_path: str) -> "LightweightClinicalNLP":
        with open(config_path) as f:
            cfg = yaml.safe_load(f)
        p1 = cfg["part1"]
        return cls(
            model_name=p1["model_name"],
            num_labels=p1["num_labels"],
            lora_r=p1["lora"]["r"],
            lora_alpha=p1["lora"]["alpha"],
            lora_dropout=p1["lora"]["dropout"],
            lora_target_modules=p1["lora"]["target_modules"],
        )


class AsymmetricLoss(nn.Module):
    """
    Asymmetric Loss for multi-label classification.
    Tackles class imbalance common in medical datasets.
    Paper: 'Asymmetric Loss For Multi-Label Classification' (Ridnik et al., 2021)
    """
    def __init__(self, gamma_neg: float = 4.0, gamma_pos: float = 0.0,
                 clip: float = 0.05, eps: float = 1e-8):
        super().__init__()
        self.gamma_neg = gamma_neg
        self.gamma_pos = gamma_pos
        self.clip = clip
        self.eps = eps

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = torch.sigmoid(logits)

        # Shift probabilities for negative examples (hard negative mining)
        probs_neg = (probs - self.clip).clamp(min=0)

        loss_pos = targets * torch.log(probs.clamp(min=self.eps))
        loss_neg = (1 - targets) * torch.log((1 - probs_neg).clamp(min=self.eps))

        # Asymmetric focusing
        with torch.no_grad():
            pt_pos = probs
            pt_neg = 1 - probs_neg
            factor_pos = (1 - pt_pos) ** self.gamma_pos
            factor_neg = pt_neg ** self.gamma_neg

        loss = -(factor_pos * loss_pos + factor_neg * loss_neg)
        return loss.mean()


# ---- Quick model inspection ----
if __name__ == "__main__":
    model = LightweightClinicalNLP()
    trainable, total, pct = model.get_trainable_parameters()
    print(f"Trainable params: {trainable:,} / {total:,} ({pct:.2f}%)")

    # Dummy forward pass
    tokenizer = AutoTokenizer.from_pretrained("emilyalsentzer/Bio_ClinicalBERT")
    text = "Bilateral infiltrates with pleural effusion. No pneumothorax."
    enc = tokenizer(text, return_tensors="pt", max_length=128, truncation=True)
    out = model(**enc)
    print("Logits shape:", out["logits"].shape)       # (1, 14)
    print("CLS embedding:", out["cls_embedding"].shape)  # (1, 768)
