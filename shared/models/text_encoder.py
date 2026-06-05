"""
Text Encoder: LoRA-adapted Bio_ClinicalBERT
Extracts 512-d text embeddings from radiology reports.
"""

import torch
import torch.nn as nn
from transformers import AutoModel
from peft import get_peft_model, LoraConfig, TaskType


class ClinicalTextEncoder(nn.Module):
    """
    Bio_ClinicalBERT with LoRA adaptation for parameter-efficient
    fine-tuning on radiology text.

    Instead of training 110M parameters (full BERT), LoRA only trains
    ~0.5M parameters by injecting small trainable matrices into the
    attention layers. This is fast and runs on a MacBook M1.
    """

    def __init__(self, model_name="emilyalsentzer/Bio_ClinicalBERT",
                 output_dim=512, lora_r=8, lora_alpha=16, lora_dropout=0.1):
        super().__init__()

        # Load the base BERT model
        base_model = AutoModel.from_pretrained(model_name)

        # Apply LoRA — only trains a tiny fraction of the weights
        lora_config = LoraConfig(
            task_type=TaskType.FEATURE_EXTRACTION,
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            target_modules=["query", "value"],  # Only adapt attention Q and V
            bias="none"
        )
        self.encoder = get_peft_model(base_model, lora_config)

        # Count trainable parameters
        trainable = sum(p.numel() for p in self.encoder.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.encoder.parameters())
        print(f"[TextEncoder] Trainable params: {trainable:,} / {total:,} "
              f"({100 * trainable / total:.2f}%)")

        # Project [CLS] token (768-d) to shared embedding space (512-d)
        self.projection = nn.Sequential(
            nn.Linear(768, output_dim),
            nn.LayerNorm(output_dim),
            nn.GELU()
        )

    def forward(self, input_ids, attention_mask):
        """
        Args:
            input_ids:      (B, seq_len) tokenized report text
            attention_mask: (B, seq_len) 1 for real tokens, 0 for padding

        Returns:
            text_embed:     (B, output_dim) — global sentence-level embedding
            token_embeds:   (B, seq_len, 768) — per-token embeddings for cross-attention
        """
        outputs = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True
        )

        # Last hidden state: all token embeddings (B, seq_len, 768)
        token_embeds = outputs.last_hidden_state

        # [CLS] token = global summary of the entire report
        cls_embed = token_embeds[:, 0, :]  # (B, 768)

        # Project to shared 512-d space
        text_embed = self.projection(cls_embed)  # (B, 512)

        return text_embed, token_embeds


if __name__ == "__main__":
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained("emilyalsentzer/Bio_ClinicalBERT")
    model = ClinicalTextEncoder()

    # Dummy batch
    sample_text = ["Heart size is mildly enlarged. No pneumothorax or pleural effusion.",
                   "Lungs are clear. No acute cardiopulmonary process."]

    enc = tokenizer(sample_text, padding="max_length", truncation=True,
                    max_length=256, return_tensors="pt")

    text_embed, token_embeds = model(enc["input_ids"], enc["attention_mask"])
    print(f"[TextEncoder] Global embed shape: {text_embed.shape}")      # (2, 512)
    print(f"[TextEncoder] Token embeds shape: {token_embeds.shape}")    # (2, 256, 768)
    print("[SUCCESS] Text encoder works!")
