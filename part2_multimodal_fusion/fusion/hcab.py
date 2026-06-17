"""
Part 2 — Hierarchical Cross-Attention Bridge (HCAB)
The core novel fusion module for Part 2.

HCAB fuses visual and text features at 3 levels:
  Level 1 (fine): patch-level image ↔ token-level text
  Level 2 (mid):  region-level image ↔ sentence-level text
  Level 3 (coarse): global image ↔ document-level text
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


class CrossAttentionBlock(nn.Module):
    """
    Single cross-attention block: query from modality A, key/value from modality B.
    """
    def __init__(self, dim: int, num_heads: int = 8, dropout: float = 0.1):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(dropout)
        self.norm_q = nn.LayerNorm(dim)
        self.norm_kv = nn.LayerNorm(dim)

    def forward(
        self,
        query: torch.Tensor,    # (B, Nq, D)
        key_value: torch.Tensor # (B, Nkv, D)
    ) -> torch.Tensor:
        B, Nq, D = query.shape
        _, Nkv, _ = key_value.shape

        query   = self.norm_q(query)
        key_value = self.norm_kv(key_value)

        Q = self.q_proj(query)
        K = self.k_proj(key_value)
        V = self.v_proj(key_value)

        # Multi-head reshape
        Q = rearrange(Q, 'b n (h d) -> b h n d', h=self.num_heads)
        K = rearrange(K, 'b n (h d) -> b h n d', h=self.num_heads)
        V = rearrange(V, 'b n (h d) -> b h n d', h=self.num_heads)

        attn = torch.matmul(Q, K.transpose(-2, -1)) * self.scale
        attn = F.softmax(attn, dim=-1)
        attn = self.dropout(attn)

        out = torch.matmul(attn, V)
        out = rearrange(out, 'b h n d -> b n (h d)')
        out = self.out_proj(out)

        return out + query  # residual connection


class FeedForward(nn.Module):
    def __init__(self, dim: int, expansion: int = 4, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim * expansion),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * expansion, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return x + self.net(x)


class HierarchicalCrossAttentionBridge(nn.Module):
    """
    HCAB — Novel Part 2 Contribution

    3-level hierarchical cross-modal fusion:
      Level 1 (fine-grained): all image patches ↔ all text tokens
      Level 2 (mid-level): pooled region features ↔ sentence features
      Level 3 (coarse): global CLS features fused together

    Both modalities enrich each other bidirectionally at each level.
    """

    def __init__(
        self,
        visual_dim: int = 768,
        text_dim: int = 768,
        fusion_dim: int = 768,
        num_heads: int = 8,
        num_levels: int = 3,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.num_levels = num_levels

        # Project to common fusion dimension
        self.visual_proj = nn.Linear(visual_dim, fusion_dim)
        self.text_proj   = nn.Linear(text_dim, fusion_dim)

        # Level-specific cross-attention blocks
        # Bidirectional: image→text and text→image at each level
        self.img_to_txt = nn.ModuleList([
            CrossAttentionBlock(fusion_dim, num_heads, dropout)
            for _ in range(num_levels)
        ])
        self.txt_to_img = nn.ModuleList([
            CrossAttentionBlock(fusion_dim, num_heads, dropout)
            for _ in range(num_levels)
        ])
        self.ffn_img = nn.ModuleList([
            FeedForward(fusion_dim, dropout=dropout) for _ in range(num_levels)
        ])
        self.ffn_txt = nn.ModuleList([
            FeedForward(fusion_dim, dropout=dropout) for _ in range(num_levels)
        ])

        # Level 2: pooling to reduce sequence length
        self.img_pool_l2 = nn.AdaptiveAvgPool1d(32)  # 196 patches → 32 regions
        self.txt_pool_l2 = nn.AdaptiveAvgPool1d(32)  # 512 tokens → 32 sentences

        # Level 3: global pooling to single vector
        self.global_img_pool = nn.AdaptiveAvgPool1d(1)
        self.global_txt_pool = nn.AdaptiveAvgPool1d(1)

        # Final fusion MLP
        self.fusion_head = nn.Sequential(
            nn.LayerNorm(fusion_dim * 2),
            nn.Linear(fusion_dim * 2, fusion_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        # Learnable level weights
        self.level_weights = nn.Parameter(torch.ones(num_levels) / num_levels)

    def _pool_seq(self, x: torch.Tensor, target_len: int) -> torch.Tensor:
        """Pool sequence dimension: (B, N, D) → (B, target_len, D)"""
        return F.adaptive_avg_pool1d(
            x.transpose(1, 2), target_len
        ).transpose(1, 2)

    def forward(
        self,
        visual_feats: torch.Tensor,  # (B, Npatch, visual_dim)
        text_feats: torch.Tensor,    # (B, Ntoken, text_dim)
    ) -> dict:
        # Project to fusion dim
        v = self.visual_proj(visual_feats)  # (B, Npatch, D)
        t = self.text_proj(text_feats)      # (B, Ntoken, D)

        level_outputs = []

        for level in range(self.num_levels):
            if level == 1:  # mid: pool to shorter sequences
                v = self._pool_seq(v, 32)
                t = self._pool_seq(t, 32)
            elif level == 2:  # coarse: pool to single vector each
                v = self._pool_seq(v, 1)
                t = self._pool_seq(t, 1)

            # Bidirectional cross-attention
            v_new = self.img_to_txt[level](query=v, key_value=t)
            t_new = self.txt_to_img[level](query=t, key_value=v)

            # Feed-forward
            v = self.ffn_img[level](v_new)
            t = self.ffn_txt[level](t_new)

            # Save global representation at this level
            v_global = v.mean(dim=1)  # (B, D)
            t_global = t.mean(dim=1)  # (B, D)
            level_outputs.append(torch.cat([v_global, t_global], dim=-1))  # (B, 2D)

        # Weighted combination of all levels
        weights = torch.softmax(self.level_weights, dim=0)
        fused = sum(w * out for w, out in zip(weights, level_outputs))  # (B, 2D)

        # Final fusion
        fused_embedding = self.fusion_head(fused)  # (B, D)

        return {
            "fused_embedding": fused_embedding,   # main output
            "level_weights": weights.detach(),     # for interpretability
            "level_outputs": level_outputs,        # for ablation
        }


# ---- Quick Shape Test ----
if __name__ == "__main__":
    B, Npatch, Ntoken, D = 2, 196, 128, 768
    hcab = HierarchicalCrossAttentionBridge(
        visual_dim=D, text_dim=D, fusion_dim=D, num_heads=8, num_levels=3
    )
    v = torch.randn(B, Npatch, D)
    t = torch.randn(B, Ntoken, D)
    out = hcab(v, t)
    print("Fused embedding shape:", out["fused_embedding"].shape)  # (2, 768)
    print("Level weights:", out["level_weights"])
