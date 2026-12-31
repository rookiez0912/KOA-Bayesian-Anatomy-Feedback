# -*- coding: utf-8 -*-
"""
Self-Attention and Dependency-Guided Structural Attention (CDSA) 3D Modules
strictly implementing Section III.C and Section III.E (Equation 3) of the paper.
"""
import math
from typing import Optional
import torch
import torch.nn as nn
import torch.nn.functional as F


class VolumetricSelfAttention3D(nn.Module):
    """
    3D Self-Attention inserted into the bottleneck and decoder stages (Section III.C):
        Attention(Q, K, V) = softmax(Q K^T / sqrt(d_k)) V
    where Q = W_Q E_L, K = W_K E_L, V = W_V E_L with learnable W_Q, W_K, W_V in R^(C x d_k).

    For high-resolution decoder feature maps where N = D*H*W exceeds `max_kv_tokens`,
    K and V are adaptively pooled in 3D space so exact full-query spatial attention
    runs comfortably within 24 GB GPU memory on high-resolution 3D knee MRI volumes.
    """
    def __init__(
        self,
        channels: int,
        num_heads: int = 4,
        max_kv_tokens: int = 2048,
        attn_dropout: float = 0.0,
    ):
        super().__init__()
        if channels % num_heads != 0:
            num_heads = 1
        self.channels = channels
        self.num_heads = num_heads
        self.head_dim = channels // num_heads  # d_k per head
        self.max_kv_tokens = max_kv_tokens

        self.norm = nn.GroupNorm(num_groups=min(8, channels), num_channels=channels)
        self.w_q = nn.Conv3d(channels, channels, kernel_size=1, bias=False)
        self.w_k = nn.Conv3d(channels, channels, kernel_size=1, bias=False)
        self.w_v = nn.Conv3d(channels, channels, kernel_size=1, bias=False)
        self.proj_out = nn.Conv3d(channels, channels, kernel_size=1, bias=True)
        self.dropout = nn.Dropout(attn_dropout)

        # Initialize output projection near zero for stable residual warm-up
        nn.init.zeros_(self.proj_out.bias)
        nn.init.normal_(self.proj_out.weight, mean=0.0, std=1e-3)

    def _pool_kv_if_needed(self, feat: torch.Tensor) -> torch.Tensor:
        _, _, d, h, w = feat.shape
        total_tokens = d * h * w
        if total_tokens <= self.max_kv_tokens:
            return feat
        scale = (float(total_tokens) / float(self.max_kv_tokens)) ** (1.0 / 3.0)
        td = max(1, int(round(d / scale)))
        th = max(1, int(round(h / scale)))
        tw = max(1, int(round(w / scale)))
        return F.adaptive_avg_pool3d(feat, output_size=(td, th, tw))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Tensor of shape [B, C, D, H, W] (intermediate representation E_L)
        Returns:
            Refined tensor of shape [B, C, D, H, W]
        """
        b, c, d, h, w = x.shape
        e_l = self.norm(x)
        kv_input = self._pool_kv_if_needed(e_l)
        n_q = d * h * w
        n_kv = kv_input.shape[2] * kv_input.shape[3] * kv_input.shape[4]

        # Q: [B, heads, N_q, d_k], K/V: [B, heads, N_kv, d_k]
        q = self.w_q(e_l).view(b, self.num_heads, self.head_dim, n_q).permute(0, 1, 3, 2)
        k = self.w_k(kv_input).view(b, self.num_heads, self.head_dim, n_kv).permute(0, 1, 3, 2)
        v = self.w_v(kv_input).view(b, self.num_heads, self.head_dim, n_kv).permute(0, 1, 3, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(float(self.head_dim))
        attn = F.softmax(scores, dim=-1)
        attn = self.dropout(attn)

        out = torch.matmul(attn, v)  # [B, heads, N_q, d_k]
        out = out.permute(0, 1, 3, 2).contiguous().view(b, c, d, h, w)
        return x + self.proj_out(out)


class CDSASpatialAttentionGate3D(nn.Module):
    """
    Dependency-Guided Structural Attention (CDSA) Spatial Gate embedded in skip connections
    (Section III.E, Equation 3):
        F'_l = sigma(Conv3D(A_l)) * F_l
    where * denotes element-wise multiplication, sigma is sigmoid activation,
    and A in [0, 1]^(D x H x W) is the min-max normalized BN-derived spatial importance map.

    When `attention_prior` is None (Stage 1 Warm-up), returns `f_l` directly without
    introducing circular dependency.
    """
    def __init__(self, feature_channels: int, hidden_channels: int = 8):
        super().__init__()
        mid = max(4, min(hidden_channels, feature_channels))
        self.conv_gate = nn.Sequential(
            nn.Conv3d(1, mid, kernel_size=3, padding=1, bias=True),
            nn.BatchNorm3d(mid),
            nn.ReLU(inplace=True),
            nn.Conv3d(mid, feature_channels, kernel_size=3, padding=1, bias=True),
        )
        # Smooth identity-like initialization so Stage 3 fine-tuning starts gently
        nn.init.normal_(self.conv_gate[-1].weight, mean=0.0, std=1e-2)
        nn.init.constant_(self.conv_gate[-1].bias, 1.0)

    def forward(
        self,
        f_l: torch.Tensor,
        attention_prior: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            f_l: Intermediate skip-connection feature map [B, C_l, D_l, H_l, W_l]
            attention_prior: Spatial importance map A [B, 1, D, H, W] normalized to [0, 1],
                             or None during Stage 1 warm-up.
        """
        if attention_prior is None:
            return f_l

        if attention_prior.dim() == 4:
            attention_prior = attention_prior.unsqueeze(1)

        target_spatial = f_l.shape[2:]
        if attention_prior.shape[2:] != target_spatial:
            a_l = F.interpolate(
                attention_prior,
                size=target_spatial,
                mode="trilinear",
                align_corners=False,
            )
        else:
            a_l = attention_prior

        gate = torch.sigmoid(self.conv_gate(a_l))  # sigma(Conv3D(A)) in (0, 1)
        return gate * f_l
