# -*- coding: utf-8 -*-
"""
Segmentation losses for Stage 1 Warm-up and Stage 3 Feedback Fine-Tuning:
  - Stage 1 (Section III.C): L_seg   = lambda_1 * L_Dice + lambda_2 * L_CE
  - Stage 3 (Section III.E): L_total = lambda_1 * L_Dice + lambda_2 * L_RWCE
"""
from typing import Optional
import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiClassSoftDiceLoss(nn.Module):
    """Multi-class soft Dice loss over the anatomical classes."""
    def __init__(self, num_classes: int = 5, include_background: bool = False, smooth: float = 1e-5):
        super().__init__()
        self.num_classes = num_classes
        self.include_background = include_background
        self.smooth = smooth

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        class_weights: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            logits:  [B, K, D, H, W]
            targets: [B, D, H, W] integer labels in 0..K-1
            class_weights: Optional [K] relevance weights
        """
        probs = F.softmax(logits, dim=1)
        one_hot = F.one_hot(targets.clamp(0, self.num_classes - 1), num_classes=self.num_classes)
        one_hot = one_hot.permute(0, 4, 1, 2, 3).float()

        start_c = 0 if self.include_background else 1
        probs_fg = probs[:, start_c:]
        target_fg = one_hot[:, start_c:]

        dims = (0, 2, 3, 4)
        intersection = torch.sum(probs_fg * target_fg, dim=dims)
        cardinality = torch.sum(probs_fg + target_fg, dim=dims)
        dice_per_class = (2.0 * intersection + self.smooth) / (cardinality + self.smooth)
        loss_per_class = 1.0 - dice_per_class

        if class_weights is not None:
            w = class_weights[start_c:].to(logits.device).float()
            w = w / torch.clamp(w.sum(), min=1e-6)
            return torch.sum(loss_per_class * w)
        return loss_per_class.mean()


class WarmupSegmentationLoss(nn.Module):
    """
    Stage 1 Supervised Warm-up Loss (Section III.C):
        L_seg = lambda_1 * L_Dice + lambda_2 * L_CE
    """
    def __init__(self, num_classes: int = 5, lambda_dice: float = 0.5, lambda_ce: float = 0.5):
        super().__init__()
        self.lambda_dice = lambda_dice
        self.lambda_ce = lambda_ce
        self.dice_loss = MultiClassSoftDiceLoss(num_classes=num_classes, include_background=False)
        self.ce_loss = nn.CrossEntropyLoss()

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        l_dice = self.dice_loss(logits, targets)
        l_ce = self.ce_loss(logits, targets)
        return self.lambda_dice * l_dice + self.lambda_ce * l_ce


class RegionWeightedCrossEntropyLoss(nn.Module):
    """
    Region-Weighted Cross-Entropy Loss (L_RWCE, Section III.E) emphasizing accurate
    delineation of KOA-related structures by combining:
      1. Structure-level BN diagnostic class weights (derived from structure IG relevance), and
      2. Voxel-level spatial importance map A(x, y, z) in [0, 1]: w_voxel = 1 + gamma * A(x, y, z).
    """
    def __init__(self, prior_gain: float = 1.5):
        super().__init__()
        self.prior_gain = prior_gain

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        spatial_prior: Optional[torch.Tensor] = None,
        class_weights: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        w_cls = class_weights.to(logits.device).float() if class_weights is not None else None
        voxel_ce = F.cross_entropy(logits, targets, weight=w_cls, reduction="none")  # [B, D, H, W]

        if spatial_prior is not None:
            prior = spatial_prior.squeeze(1) if spatial_prior.dim() == 5 else spatial_prior
            if prior.shape[1:] != voxel_ce.shape[1:]:
                prior = F.interpolate(
                    prior.unsqueeze(1),
                    size=voxel_ce.shape[1:],
                    mode="trilinear",
                    align_corners=False,
                ).squeeze(1)
            voxel_weights = 1.0 + self.prior_gain * torch.clamp(prior, 0.0, 1.0)
            return torch.sum(voxel_ce * voxel_weights) / torch.clamp(voxel_weights.sum(), min=1e-6)

        return voxel_ce.mean()


class FeedbackFineTuningLoss(nn.Module):
    """
    Stage 3 Feedback Fine-Tuning Total Loss (Section III.E):
        L_total = lambda_1 * L_Dice + lambda_2 * L_RWCE
    """
    def __init__(
        self,
        num_classes: int = 5,
        lambda_dice: float = 0.5,
        lambda_rwce: float = 0.5,
        prior_gain: float = 1.5,
    ):
        super().__init__()
        self.lambda_dice = lambda_dice
        self.lambda_rwce = lambda_rwce
        self.dice_loss = MultiClassSoftDiceLoss(num_classes=num_classes, include_background=False)
        self.rwce_loss = RegionWeightedCrossEntropyLoss(prior_gain=prior_gain)

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        spatial_prior: Optional[torch.Tensor] = None,
        class_weights: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        l_dice = self.dice_loss(logits, targets, class_weights=class_weights)
        l_rwce = self.rwce_loss(logits, targets, spatial_prior=spatial_prior, class_weights=class_weights)
        return self.lambda_dice * l_dice + self.lambda_rwce * l_rwce
