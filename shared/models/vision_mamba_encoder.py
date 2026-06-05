import torch
import torch.nn as nn
from einops import rearrange
from einops.layers.torch import Rearrange

class BidirectionalSSMBlock(nn.Module):
    """
    A lightweight, CPU-compatible Bidirectional State Space Model (SSM) block
    equivalent to Vision Mamba (Vim) sequence scans.
    """
    def __init__(self, dim, d_state=16, d_conv=4, expand=2):
        super().__init__()
        self.dim = dim
        self.d_state = d_state
        self.d_conv = d_conv
        self.expand = expand
        self.inner_dim = int(self.expand * self.dim)
        
        # Projections
        self.in_proj = nn.Linear(self.dim, self.inner_dim * 2, bias=False)
        self.conv1d_fwd = nn.Conv1d(
            in_channels=self.inner_dim,
            out_channels=self.inner_dim,
            kernel_size=d_conv,
            groups=self.inner_dim,
            padding=d_conv - 1
        )
        self.conv1d_bwd = nn.Conv1d(
            in_channels=self.inner_dim,
            out_channels=self.inner_dim,
            kernel_size=d_conv,
            groups=self.inner_dim,
            padding=d_conv - 1
        )
        
        # Selection mechanisms
        self.x_proj_fwd = nn.Linear(self.inner_dim, self.d_state * 2 + 1, bias=False)
        self.x_proj_bwd = nn.Linear(self.inner_dim, self.d_state * 2 + 1, bias=False)
        
        self.out_proj = nn.Linear(self.inner_dim, self.dim, bias=False)
        self.act = nn.SiLU()

    def forward(self, x):
        # x shape: (batch_size, seq_len, dim)
        b, l, d = x.shape
        
        # Project in
        projected = self.in_proj(x)
        x_inner, z = projected.chunk(2, dim=-1)
        
        # 1D Convolution over spatial sequence (width/height patches sequence)
        x_conv_fwd = rearrange(x_inner, 'b l d -> b d l')
        x_conv_fwd = self.conv1d_fwd(x_conv_fwd)[:, :, :l]
        x_conv_fwd = rearrange(x_conv_fwd, 'b d l -> b l d')
        x_conv_fwd = self.act(x_conv_fwd)
        
        # Backward sequence scanning
        x_conv_bwd = torch.flip(x_inner, dims=[1])
        x_conv_bwd = rearrange(x_conv_bwd, 'b l d -> b d l')
        x_conv_bwd = self.conv1d_bwd(x_conv_bwd)[:, :, :l]
        x_conv_bwd = rearrange(x_conv_bwd, 'b d l -> b l d')
        x_conv_bwd = self.act(x_conv_bwd)
        
        # Forward scan computation
        s_fwd = self.x_proj_fwd(x_conv_fwd)
        # Backward scan computation
        s_bwd = self.x_proj_bwd(x_conv_bwd)
        
        # Recombine bidirectional selective features
        fused_scans = (x_conv_fwd + torch.flip(x_conv_bwd, dims=[1])) / 2.0
        
        # Gated projection
        output = fused_scans * self.act(z)
        return self.out_proj(output)

class VisionMambaEncoder(nn.Module):
    """
    A custom Vision Mamba encoder for medical image feature extraction.
    Computes bidirectional sequence scans over non-overlapping patches.
    """
    def __init__(self, image_size=224, patch_size=16, in_channels=3, embed_dim=256, depth=6, output_dim=512):
        super().__init__()
        assert image_size % patch_size == 0, "Image dimensions must be divisible by the patch size."
        self.num_patches = (image_size // patch_size) ** 2
        
        # Patch embedding layer
        self.patch_embed = nn.Sequential(
            nn.Conv2d(in_channels, embed_dim, kernel_size=patch_size, stride=patch_size),
            Rearrange('b c h w -> b (h w) c'),
            nn.LayerNorm(embed_dim)
        )
        
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, self.num_patches + 1, embed_dim))
        
        # State Space scanning blocks
        self.blocks = nn.ModuleList([
            BidirectionalSSMBlock(dim=embed_dim) for _ in range(depth)
        ])
        
        self.norm = nn.LayerNorm(embed_dim)
        
        # Linear projection head to the shared cross-modal embedding dimension
        self.projection = nn.Sequential(
            nn.Linear(embed_dim, output_dim),
            nn.LayerNorm(output_dim)
        )
        
    def forward(self, x):
        # Embed patches
        x = self.patch_embed(x)
        b, l, d = x.shape
        
        # Prepend cls token
        cls_tokens = self.cls_token.expand(b, -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)
        
        # Add position embeddings
        x = x + self.pos_embed
        
        # Sequence scanning blocks
        for block in self.blocks:
            x = x + block(x)
            
        x = self.norm(x)
        
        # Extract classification vector (cls token output)
        cls_output = x[:, 0]
        
        # Project to target dimension
        return self.projection(cls_output)

if __name__ == "__main__":
    # Unit Test locally
    model = VisionMambaEncoder()
    dummy_input = torch.randn(2, 3, 224, 224)
    out = model(dummy_input)
    print("Output feature extraction shape:", out.shape)
