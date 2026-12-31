# -*- coding: utf-8 -*-
"""
Unified hyperparameters, anatomical label definitions, KL staging mappings,
and path configurations strictly aligned with the IEEE BIBM 2026 paper.
"""
import os
from dataclasses import dataclass, field
from typing import Dict, List, Tuple


# Default workspace paths wired directly to d:\CNN_Bayesian
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DEFAULT_LABEL_CSV = os.path.join(PROJECT_ROOT, "csv", "labels_with_id.csv")
DEFAULT_DATA_DIR = os.path.join(PROJECT_ROOT, "data")
DEFAULT_OUTPUT_DIR = os.path.join(PROJECT_ROOT, "output", "bibm_framework")


# Four key KOA anatomical structures defined in Section III.C of the paper
# (K = 5 segmentation classes: background 0 + 4 structures)
ANATOMICAL_STRUCTURES: Dict[int, str] = {
    1: "femur",
    2: "femoral_cartilage",
    3: "tibia",
    4: "tibial_cartilage",
}

ANATOMICAL_STRUCTURES_CN: Dict[int, str] = {
    1: "股骨",
    2: "股骨软骨",
    3: "胫骨",
    4: "胫骨软骨",
}

# Raw OAI-ZIB mask label mapping -> 4 paper anatomical structures:
# Raw mask labels in d:\CNN_Bayesian\data\mask\*.nii are {0, 1, 2, 3, 4, 5},
# where 4 = medial tibial cartilage and 5 = lateral tibial cartilage.
RAW_MASK_TO_PAPER_LABEL: Dict[int, int] = {
    0: 0,  # background
    1: 1,  # femur
    2: 2,  # femoral_cartilage
    3: 3,  # tibia
    4: 4,  # tibial_cartilage (medial)
    5: 4,  # tibial_cartilage (lateral)
}

# Three ordinal KOA severity stages defined in Section III.D.3 & Section IV.A:
# KL 0-2 -> early-to-mild (0), KL 3 -> moderate (1), KL 4 -> severe (2)
KL_TO_STAGE_ID: Dict[int, int] = {
    0: 0,
    1: 0,
    2: 0,
    3: 1,
    4: 2,
}

STAGE_ID_TO_NAME: Dict[int, str] = {
    0: "early-to-mild",
    1: "moderate",
    2: "severe",
}


def map_kl_to_stage(kl_grade: int) -> int:
    """Map Kellgren-Lawrence grade (0-4) to 3-class KOA severity stage (0, 1, 2)."""
    g = int(kl_grade)
    if g in (0, 1, 2):
        return 0
    if g == 3:
        return 1
    if g == 4:
        return 2
    raise ValueError(f"Unsupported KL grade: {kl_grade} (expected integer in 0..4)")


@dataclass
class SegmentationConfig:
    """Hyperparameters for Task-Aware 3D U-Net + CDSA (Section III.C, III.E, IV.A)."""
    in_channels: int = 1
    num_classes: int = 5  # background + 4 anatomical structures
    base_channels: int = 16
    channel_multipliers: Tuple[int, ...] = (1, 2, 4, 8)
    attention_heads: int = 4
    attention_max_tokens: int = 2048  # adaptive spatial pooling ceiling for 3D self-attention
    target_volume_shape: Tuple[int, int, int] = (96, 160, 160)  # (D, H, W) standardized 3D grid
    target_spacing_mm: Tuple[float, float, float] = (0.7, 0.3646, 0.3646)

    # Optimization (Section IV.A: Adam, lr=1e-4, batch_size=2, early stopping patience=50)
    learning_rate: float = 1e-4
    weight_decay: float = 1e-5
    batch_size: int = 2
    warmup_epochs: int = 120
    finetune_epochs: int = 80
    early_stopping_patience: int = 50
    val_fraction_within_train_fold: float = 0.15

    # Loss weights: L_seg = lambda1 * L_Dice + lambda2 * L_CE / L_RWCE
    lambda_dice: float = 0.5
    lambda_ce: float = 0.5
    rwce_prior_gain: float = 1.5  # region-weighted cross-entropy amplification factor


@dataclass
class FeatureAndBNConfig:
    """Hyperparameters for 640-D Feature Extraction, MRMR, and pgmpy BN (Section III.D)."""
    merge_tibial_cartilage: bool = True
    glcm_levels: int = 16
    glcm_distances: Tuple[int, ...] = (1, 2, 3)

    # Dimensionality reduction (Section III.D.2 & III.D.3)
    min_mi_threshold: float = 1e-3  # filter out features with low MI with target before BN
    mrmr_num_features: int = 15     # k retained features passed to BN structure learning
    mrmr_mi_bins: int = 5           # quantile bins for fast empirical mutual information

    # Bayesian Network structure & parameter learning (Section III.D.3)
    bn_discretize_bins: int = 3
    bn_discretize_strategy: str = "quantile"
    pc_significance_level: float = 0.01  # alpha = 0.01
    pc_ci_test: str = "chi_square"
    pc_max_cond_vars: int = 2
    mle_laplace_smoothing: float = 1e-3  # tiny safeguard only for unseen parent combinations

    # PCA variance attribution analysis (Section IV.B interpretability analysis)
    pca_n_components: int = 20


@dataclass
class ExperimentConfig:
    """Master experiment configuration for 5-fold patient-level CV & Three-Stage training."""
    label_csv_path: str = DEFAULT_LABEL_CSV
    data_dir: str = DEFAULT_DATA_DIR
    output_dir: str = DEFAULT_OUTPUT_DIR
    n_splits: int = 5
    random_seed: int = 42
    bootstrap_iterations: int = 1000
    use_cuda: bool = True
    seg: SegmentationConfig = field(default_factory=SegmentationConfig)
    bn: FeatureAndBNConfig = field(default_factory=FeatureAndBNConfig)
