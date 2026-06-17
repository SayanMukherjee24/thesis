"""
MultiModal Model: Full Pipeline
Wires together Vision Mamba + ClinicalBERT + HCAB into one end-to-end model.

Architecture:
  Input: (Chest X-Ray image) + (Radiology report text)
  |
  |-- Vision Mamba Encoder --> image_embed (512-d) + image_patches (196 x 512)
  |-- ClinicalBERT Encoder --> text_embed  (512-d) + text_tokens  (256 x 768)
  |
  HCAB (Hierarchical Cross-Attention Bridge)
  |-- Level 1: Global CLS alignment
  |-- Level 2: Image patches attend to text tokens
  |-- Level 3: Text tokens attend to image patches
  |
  MLP Classifier --> logits (7 disease probabilities)
"""

import torch
import torch.nn as nn
import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.vision_mamba_encoder import VisionMambaEncoder
from models.text_encoder import ClinicalTextEncoder
from models.hcab import HierarchicalCrossAttentionBridge


class MultiModalDiagnosisModel(nn.Module):
    """
    Complete end-to-end multimodal model for chest X-ray diagnosis.
    This is the primary model for the M.Tech thesis.
    """

    def __init__(self,
                 image_size=224,
                 patch_size=16,
                 embed_dim=256,
                 mamba_depth=4,
                 shared_dim=512,
                 text_model="emilyalsentzer/Bio_ClinicalBERT",
                 num_classes=7,
                 dropout=0.2):
        super().__init__()

        print("[Model] Initializing Vision Mamba encoder...")
        self.vision_encoder = VisionMambaEncoder(
            image_size=image_size,
            patch_size=patch_size,
            in_channels=3,
            embed_dim=embed_dim,
            depth=mamba_depth,
            output_dim=shared_dim
        )

        # Also expose patch-level features (before projection head)
        # We need these for Level 2 and 3 cross-attention in HCAB
        self.patch_projector = nn.Sequential(
            nn.Linear(embed_dim, shared_dim),
            nn.LayerNorm(shared_dim)
        )

        print("[Model] Initializing Clinical Text encoder...")
        self.text_encoder = ClinicalTextEncoder(
            model_name=text_model,
            output_dim=shared_dim
        )

        print("[Model] Initializing HCAB fusion module...")
        self.hcab = HierarchicalCrossAttentionBridge(
            image_dim=shared_dim,
            text_dim=768,
            fusion_dim=shared_dim,
            num_heads=8,
            num_classes=num_classes,
            dropout=dropout
        )

        print("[Model] Full multimodal model assembled successfully.")

    def forward(self, image, input_ids, attention_mask):
        """
        Args:
            image:          (B, 3, H, W)    chest X-ray image tensor
            input_ids:      (B, seq_len)    tokenized report text
            attention_mask: (B, seq_len)    padding mask

        Returns:
            logits:         (B, num_classes) raw disease prediction scores
            attn_weights:   dict of attention maps for interpretability
        """

        # === 1. Encode the Image ===
        # Get patch embeddings before the final projection
        patches = self.vision_encoder.patch_embed(image)       # (B, num_patches, embed_dim)
        patches = patches + self.vision_encoder.pos_embed[:, 1:, :]  # add positional embedding

        # Run through Mamba blocks
        for block in self.vision_encoder.blocks:
            patches = patches + block(patches)
        patches = self.vision_encoder.norm(patches)

        # Project patches to shared_dim for cross-attention
        image_patches = self.patch_projector(patches)          # (B, num_patches, shared_dim)

        # Get global image embedding (CLS token output)
        cls_tokens = self.vision_encoder.cls_token.expand(image.size(0), -1, -1)
        full_seq = torch.cat((cls_tokens, patches), dim=1)
        full_seq = full_seq + self.vision_encoder.pos_embed
        for block in self.vision_encoder.blocks:
            full_seq = full_seq + block(full_seq)
        full_seq = self.vision_encoder.norm(full_seq)
        image_embed = self.vision_encoder.projection(full_seq[:, 0])  # (B, shared_dim)

        # === 2. Encode the Text ===
        text_embed, text_tokens = self.text_encoder(input_ids, attention_mask)
        # text_embed:  (B, shared_dim)
        # text_tokens: (B, seq_len, 768)

        # === 3. Fuse with HCAB ===
        logits, attn_weights = self.hcab(
            image_embed=image_embed,
            image_patches=image_patches,
            text_embed=text_embed,
            text_tokens=text_tokens,
            text_mask=attention_mask
        )

        return logits, attn_weights


if __name__ == "__main__":
    print("\n" + "="*60)
    print("FULL MULTIMODAL MODEL - UNIT TEST")
    print("="*60 + "\n")

    B = 2  # small batch for testing
    model = MultiModalDiagnosisModel()

    # Count total parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\n[Model] Total parameters:     {total_params:,}")
    print(f"[Model] Trainable parameters: {trainable_params:,} ({100*trainable_params/total_params:.2f}%)")

    # Dummy inputs
    image = torch.randn(B, 3, 224, 224)
    input_ids = torch.randint(0, 28996, (B, 256))
    attention_mask = torch.ones(B, 256, dtype=torch.long)

    print("\nRunning forward pass...")
    with torch.no_grad():
        logits, attn = model(image, input_ids, attention_mask)

    print(f"\n[Output] Logits shape:       {logits.shape}")        # (2, 7)
    print(f"[Output] Raw predictions:    {logits[0].tolist()}")
    print(f"[Output] img->txt attn map:  {attn['img_to_text'].shape}")  # (2, 8, 196, 256)
    print("\n[SUCCESS] Full multimodal model works end-to-end!\n")
