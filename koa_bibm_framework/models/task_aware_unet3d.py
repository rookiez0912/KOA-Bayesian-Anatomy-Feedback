# -*- coding: utf-8 -*-
"""
Task-Aware 3D U-Net with Bottleneck/Decoder Self-Attention and Skip-Connection CDSA Gates
(Section III.C & Section III.E).
"""
from typing import Dict, List, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

from .attention import CDSASpatialAttentionGate3D, VolumetricSelfAttention3D


class Conv3DBlock(nn.Module):
    """Standard 3D U-Net encoder/decoder block: 2 x (Conv3D -> BatchNorm3D -> ReLU)."""
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv3d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm3d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv3d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm3d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class TaskAware3DUNet(nn.Module):
    """
    Task-Aware 3D U-Net enhanced by:
      1. Self-attention layers in the bottleneck and decoder stages (Section III.C)
      2. Dependency-guided structural attention (CDSA) gates in skip connections (Section III.E)

    Segmentation classes K = 5 by default:
      0: background, 1: femur, 2: femoral_cartilage, 3: tibia, 4: tibial_cartilage.
    """
    def __init__(
        self,
        in_channels: int = 1,
        num_classes: int = 5,
        base_channels: int = 16,
        channel_multipliers: Tuple[int, ...] = (1, 2, 4, 8),
        attention_heads: int = 4,
        attention_max_tokens: int = 2048,
        decoder_self_attention_levels: Tuple[int, ...] = (0, 1, 2, 3),
    ):
        super().__init__()
        self.in_channels = in_channels
        self.num_classes = num_classes
        chs = [base_channels * m for m in channel_multipliers]
        bottleneck_ch = chs[-1] * 2

        # Encoder pathway: 3D Conv + BN + ReLU + MaxPool3d(2)
        self.encoders = nn.ModuleList()
        self.pools = nn.ModuleList()
        prev_ch = in_channels
        for ch in chs:
            self.encoders.append(Conv3DBlock(prev_ch, ch))
            self.pools.append(nn.MaxPool3d(kernel_size=2, stride=2))
            prev_ch = ch

        # Bottleneck + 3D Self-Attention
        self.bottleneck_conv = Conv3DBlock(chs[-1], bottleneck_ch)
        self.bottleneck_attn = VolumetricSelfAttention3D(
            channels=bottleneck_ch,
            num_heads=attention_heads,
            max_kv_tokens=attention_max_tokens,
        )

        # CDSA spatial attention gates on skip connections (top-down matching decoder order)
        rev_chs = list(reversed(chs))
        self.cdsa_gates = nn.ModuleList([
            CDSASpatialAttentionGate3D(feature_channels=ch) for ch in rev_chs
        ])

        # Decoder pathway: Transposed Conv3D upsampling + skip concat + Conv3DBlock + Self-Attention
        self.upconvs = nn.ModuleList()
        self.decoders = nn.ModuleList()
        self.decoder_attns = nn.ModuleList()

        cur_ch = bottleneck_ch
        for dec_idx, skip_ch in enumerate(rev_chs):
            self.upconvs.append(nn.ConvTranspose3d(cur_ch, skip_ch, kernel_size=2, stride=2))
            self.decoders.append(Conv3DBlock(skip_ch * 2, skip_ch))
            if dec_idx in decoder_self_attention_levels:
                self.decoder_attns.append(
                    VolumetricSelfAttention3D(
                        channels=skip_ch,
                        num_heads=attention_heads,
                        max_kv_tokens=attention_max_tokens,
                    )
                )
            else:
                self.decoder_attns.append(nn.Identity())
            cur_ch = skip_ch

        # Final voxel-wise segmentation head: Y_hat in R^(B x K x D x H x W)
        self.seg_head = nn.Conv3d(cur_ch, num_classes, kernel_size=1)

    def forward(
        self,
        x: torch.Tensor,
        attention_prior: Optional[torch.Tensor] = None,
        return_gate_maps: bool = False,
    ):
        """
        Args:
            x: Input MRI volume tensor [B, C, D, H, W]
            attention_prior: Optional spatial importance map A in [0, 1] of shape [B, 1, D, H, W].
                             Pass None during Stage 1 warm-up; pass A during Stage 3 fine-tuning & test.
            return_gate_maps: If True, also returns intermediate attention-refined skip tensors.
        """
        skips: List[torch.Tensor] = []
        h = x
        for enc, pool in zip(self.encoders, self.pools):
            f_l = enc(h)
            skips.append(f_l)
            h = pool(f_l)

        h = self.bottleneck_conv(h)
        h = self.bottleneck_attn(h)

        refined_skips: List[torch.Tensor] = []
        for idx, (up, dec, dec_attn, gate) in enumerate(
            zip(self.upconvs, self.decoders, self.decoder_attns, self.cdsa_gates)
        ):
            skip_feat = skips[-(idx + 1)]
            h = up(h)
            if h.shape[2:] != skip_feat.shape[2:]:
                h = F.interpolate(h, size=skip_feat.shape[2:], mode="trilinear", align_corners=False)

            # Inject CDSA feedback into skip connection (Eq. 3)
            skip_refined = gate(skip_feat, attention_prior=attention_prior)
            refined_skips.append(skip_refined)

            h = torch.cat([skip_refined, h], dim=1)
            h = dec(h)
            h = dec_attn(h)

        logits = self.seg_head(h)
        if return_gate_maps:
            return logits, refined_skips
        return logits

    def set_feedback_finetune_mode(self, freeze_early_encoder: bool = False) -> None:
        """Configure trainable parameters for Stage 3 feedback fine-tuning."""
        for p in self.parameters():
            p.requires_grad = True
        if freeze_early_encoder and len(self.encoders) >= 2:
            for enc in self.encoders[:2]:
                for p in enc.parameters():
                    p.requires_grad = False
