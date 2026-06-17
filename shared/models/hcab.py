"""
HCAB: Hierarchical Cross-Attention Bridge
The core novel architecture of the M.Tech thesis.

This module fuses image features (from Vision Mamba) and
text features (from ClinicalBERT) using bidirectional
cross-attention at multiple levels of abstraction.

Novel contribution: Instead of simple concatenation or
single-level cross-attention, HCAB performs alignment
at 3 hierarchical levels:
  Level 1 (Global):  CLS-to-CLS alignment
  Level 2 (Patch):   Image patches attend to text tokens
  Level 3 (Token):   Text tokens attend to image patches
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class ScaledDotProductAttention(nn.Module):
    """Standard scaled dot-product attention."""
    def __init__(self, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)

    def forward(self, Q, K, V, mask=None):
        d_k = Q.size(-1)
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(d_k)
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)
        weights = F.softmax(scores, dim=-1)
        weights = self.dropout(weights)
        return torch.matmul(weights, V), weights


class CrossAttentionBlock(nn.Module):
    """
    One cross-attention head where:
      - Query (Q) comes from modality A
      - Key (K) and Value (V) come from modality B

    This forces modality A to 'search' modality B for
    complementary information.
    """
    def __init__(self, query_dim, key_dim, num_heads=8, dropout=0.1):
        super().__init__()
        assert query_dim % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = query_dim // num_heads

        self.q_proj = nn.Linear(query_dim, query_dim)
        self.k_proj = nn.Linear(key_dim, query_dim)
        self.v_proj = nn.Linear(key_dim, query_dim)
        self.out_proj = nn.Linear(query_dim, query_dim)

        self.attention = ScaledDotProductAttention(dropout)
        self.norm = nn.LayerNorm(query_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, query, context, context_mask=None):
        """
        Args:
            query:        (B, Nq, query_dim) — the modality that is searching
            context:      (B, Nk, key_dim)   — the modality being searched
            context_mask: (B, Nk) optional mask for text padding

        Returns:
            out:      (B, Nq, query_dim) — enriched query features
            weights:  (B, num_heads, Nq, Nk) — attention weights (interpretable!)
        """
        B, Nq, _ = query.shape

        Q = self.q_proj(query)
        K = self.k_proj(context)
        V = self.v_proj(context)

        # Reshape for multi-head attention
        def split_heads(x):
            B, N, D = x.shape
            return x.view(B, N, self.num_heads, self.head_dim).transpose(1, 2)

        Q, K, V = split_heads(Q), split_heads(K), split_heads(V)

        # Expand mask for all heads
        if context_mask is not None:
            context_mask = context_mask.unsqueeze(1).unsqueeze(2)  # (B, 1, 1, Nk)

        attended, weights = self.attention(Q, K, V, mask=context_mask)

        # Recombine heads
        attended = attended.transpose(1, 2).contiguous().view(B, Nq, -1)
        attended = self.out_proj(attended)

        # Residual connection + LayerNorm
        out = self.norm(query + self.dropout(attended))

        return out, weights


class HierarchicalCrossAttentionBridge(nn.Module):
    """
    HCAB: The Novel Fusion Module

    Performs 3-level hierarchical cross-modal fusion between
    image (from Vision Mamba encoder) and text (from ClinicalBERT).

    Architecture:
      Level 1: Image global vector  <-> Text global vector  (CLS alignment)
      Level 2: Image patch tokens   ->  Text tokens          (Image queries Text)
      Level 3: Text tokens          ->  Image patch tokens   (Text queries Image)
      Merge:   Concatenate all enriched representations + MLP head
    """

    def __init__(self, image_dim=512, text_dim=768, fusion_dim=512,
                 num_heads=8, num_classes=7, dropout=0.2):
        super().__init__()

        # Project text tokens (768-d) to match image_dim (512-d) for cross-attention
        self.text_token_proj = nn.Linear(text_dim, image_dim)

        # Level 1: Global-to-global alignment (simple bilinear)
        self.global_align = nn.Bilinear(image_dim, image_dim, fusion_dim)

        # Level 2: Image patches attend to text tokens
        self.img_to_text_attn = CrossAttentionBlock(
            query_dim=image_dim, key_dim=image_dim,
            num_heads=num_heads, dropout=dropout
        )

        # Level 3: Text tokens attend to image patches
        self.text_to_img_attn = CrossAttentionBlock(
            query_dim=image_dim, key_dim=image_dim,
            num_heads=num_heads, dropout=dropout
        )

        # Pooling: reduce sequence dimension to single vector
        self.img_pool = nn.AdaptiveAvgPool1d(1)
        self.text_pool = nn.AdaptiveAvgPool1d(1)

        # Final MLP classification head
        # Input: global_align (512) + pooled_img (512) + pooled_text (512) = 1536
        self.classifier = nn.Sequential(
            nn.Linear(fusion_dim + image_dim + image_dim, 512),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(512, 256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes)
        )

    def forward(self, image_embed, image_patches, text_embed, text_tokens, text_mask=None):
        """
        Args:
            image_embed:   (B, image_dim)          — global image vector
            image_patches: (B, num_patches, img_d) — patch-level image features
            text_embed:    (B, image_dim)          — global text vector
            text_tokens:   (B, seq_len, text_dim)  — token-level text features
            text_mask:     (B, seq_len)            — padding mask

        Returns:
            logits:        (B, num_classes)
            attn_weights:  dict of attention maps for interpretability
        """

        # Project text tokens to image_dim for cross-attention compatibility
        text_tokens_proj = self.text_token_proj(text_tokens)  # (B, seq_len, image_dim)

        # === Level 1: Global CLS Alignment ===
        global_fused = self.global_align(image_embed, text_embed)  # (B, fusion_dim)
        global_fused = torch.tanh(global_fused)

        # === Level 2: Image patches query Text tokens ===
        # "Which text words explain what I see in this image region?"
        enriched_patches, img2txt_weights = self.img_to_text_attn(
            query=image_patches,
            context=text_tokens_proj,
            context_mask=text_mask
        )  # (B, num_patches, image_dim)

        # === Level 3: Text tokens query Image patches ===
        # "Which image regions support what this word says?"
        enriched_text, txt2img_weights = self.text_to_img_attn(
            query=text_tokens_proj,
            context=image_patches,
        )  # (B, seq_len, image_dim)

        # Pool the sequence dimensions to single vectors
        img_pooled = self.img_pool(
            enriched_patches.transpose(1, 2)
        ).squeeze(-1)  # (B, image_dim)

        txt_pooled = self.text_pool(
            enriched_text.transpose(1, 2)
        ).squeeze(-1)  # (B, image_dim)

        # === Merge all 3 levels ===
        merged = torch.cat([global_fused, img_pooled, txt_pooled], dim=-1)  # (B, 1536)

        # Classification
        logits = self.classifier(merged)  # (B, num_classes)

        attn_weights = {
            "img_to_text": img2txt_weights,  # Useful for GradCAM-style visualization
            "text_to_img": txt2img_weights,  # Useful for Integrated Gradients
        }

        return logits, attn_weights


if __name__ == "__main__":
    print("Testing HCAB module...")
    B = 4          # batch size
    P = 196        # number of image patches (14x14 for 224px with 16px patches)
    T = 256        # text sequence length

    # Simulate inputs from Vision Mamba + ClinicalBERT
    image_embed   = torch.randn(B, 512)     # global image vector
    image_patches = torch.randn(B, P, 512)  # patch-level features
    text_embed    = torch.randn(B, 512)     # global text vector
    text_tokens   = torch.randn(B, T, 768)  # token-level text features
    text_mask     = torch.ones(B, T).long() # no padding in this test

    model = HierarchicalCrossAttentionBridge(
        image_dim=512, text_dim=768,
        fusion_dim=512, num_heads=8,
        num_classes=7
    )

    logits, attn = model(image_embed, image_patches, text_embed, text_tokens, text_mask)

    print(f"  Logits shape:               {logits.shape}")         # (4, 7)
    print(f"  img->text attn map shape:   {attn['img_to_text'].shape}")  # (4, 8, 196, 256)
    print(f"  text->img attn map shape:   {attn['text_to_img'].shape}")  # (4, 8, 256, 196)
    print("[SUCCESS] HCAB is working correctly!")
