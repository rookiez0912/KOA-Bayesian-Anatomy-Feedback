# -*- coding: utf-8 -*-
"""
Dependency-Guided Structural Attention (CDSA) Feature-to-Voxel Spatial Mapping
strictly implementing Section III.E Equation (2) of the paper:

    A(x, y, z) = sum_{i=1}^{d} IG(X_i; Y) * M_{i, v(x, y, z)}

where IG(X_i; Y) is the mutual information (information gain) between selected feature X_i
and KOA stage Y, and M in R^(d x V) is the feature-to-region mapping matrix encoding how
strongly each voxel v(x, y, z) contributes to feature X_i.
"""
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np
import pandas as pd
from scipy.ndimage import binary_erosion, gaussian_filter

from ..config import ANATOMICAL_STRUCTURES
from ..features.anatomical_extractor import FeatureDescriptor


class FeatureToVoxelMapper:
    """
    Connects structure-level BN feature relevance IG(X_i; Y) to voxel-level 3D importance maps
    A in [0, 1]^(D x H x W) (Section III.E).
    """
    def __init__(self, smooth_sigma: float = 1.0, background_floor: float = 0.05):
        self.smooth_sigma = float(smooth_sigma)
        self.background_floor = float(background_floor)

    def _compute_feature_voxel_row(
        self,
        desc: FeatureDescriptor,
        mask: np.ndarray,
        mri_unit: Optional[np.ndarray] = None,
        structure_cache: Optional[Dict] = None,
    ) -> np.ndarray:
        """
        Compute the spatial contribution field M_{i, :} shaped (D, H, W) for a single feature X_i:
          - 'whole':    anatomical region indicator 1[v in R_{s(i)}]
          - 'octant_k': spatial sub-octant indicator 1[v in R_{s(i), octant_k}]
          - 'boundary': surface shell emphasis within R_{s(i)} (for surface/sphericity/compactness)
          - 'texture':  local intensity-variation modulated response within R_{s(i)} (for GLCM)
        """
        sid = desc.structure_id
        cache = structure_cache if structure_cache is not None else {}

        if ("region", sid) not in cache:
            reg = (mask == sid)
            cache[("region", sid)] = reg
        reg = cache[("region", sid)]

        if not np.any(reg):
            return np.zeros(mask.shape, dtype=np.float32)

        mode = desc.spatial_mode
        if mode.startswith("octant_") and desc.octant_id >= 0:
            key = ("octant", sid, desc.octant_id)
            if key not in cache:
                if ("coords", sid) not in cache:
                    coords = np.argwhere(reg)
                    center = coords.mean(axis=0)
                    b0 = (coords[:, 0] >= center[0]).astype(np.int32)
                    b1 = (coords[:, 1] >= center[1]).astype(np.int32)
                    b2 = (coords[:, 2] >= center[2]).astype(np.int32)
                    cache[("coords", sid)] = (coords, b0 * 4 + b1 * 2 + b2)
                coords, oct_codes = cache[("coords", sid)]
                sub_vol = np.zeros(mask.shape, dtype=np.float32)
                pts = coords[oct_codes == desc.octant_id]
                if pts.size > 0:
                    sub_vol[pts[:, 0], pts[:, 1], pts[:, 2]] = 1.0
                else:
                    sub_vol[reg] = 0.5
                cache[key] = sub_vol
            return cache[key]

        if mode == "boundary":
            key = ("boundary", sid)
            if key not in cache:
                eroded = binary_erosion(reg, iterations=1)
                shell = reg & (~eroded)
                field = reg.astype(np.float32) * 0.6
                field[shell] = 1.0
                cache[key] = field
            return cache[key]

        if mode == "texture" and mri_unit is not None:
            key = ("texture", sid)
            if key not in cache:
                vals = mri_unit[reg]
                mu = float(np.mean(vals))
                dev = np.abs(mri_unit - mu)
                max_dev = float(np.max(dev[reg])) if vals.size > 0 else 1.0
                field = np.zeros(mask.shape, dtype=np.float32)
                field[reg] = 0.5 + 0.5 * (dev[reg] / max(max_dev, 1e-6))
                cache[key] = field
            return cache[key]

        return reg.astype(np.float32)

    def build_explicit_mapping_matrix(
        self,
        mask: np.ndarray,
        selected_descriptors: Sequence[FeatureDescriptor],
        mri_unit: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """
        Materialize the explicit Feature-to-Region Mapping Matrix M in R^(d x V),
        where d = len(selected_descriptors) and V = D * H * W.
        (Recommended on target/resampled segmentation grids; for full 160x384x384 volumes,
        `compute_spatial_importance_map` computes the exact contraction without 100s MB overhead.)
        """
        d = len(selected_descriptors)
        v_total = int(np.prod(mask.shape))
        M = np.zeros((d, v_total), dtype=np.float32)
        cache: Dict = {}
        for i, desc in enumerate(selected_descriptors):
            field = self._compute_feature_voxel_row(desc, mask, mri_unit=mri_unit, structure_cache=cache)
            M[i, :] = field.ravel()
        return M

    def compute_spatial_importance_map(
        self,
        mask: np.ndarray,
        selected_descriptors: Sequence[FeatureDescriptor],
        ig_weights: Sequence[float],
        mri_unit: Optional[np.ndarray] = None,
        eps: float = 1e-8,
    ) -> np.ndarray:
        """
        Compute the min-max normalized 3D spatial importance map A in [0, 1]^(D x H x W)
        according to Equation (2):
            A(x, y, z) = sum_{i=1}^{d} IG(X_i; Y) * M_{i, v(x, y, z)}
        followed by volume-wise min-max normalization to [0, 1].
        """
        if len(selected_descriptors) != len(ig_weights):
            raise ValueError("selected_descriptors and ig_weights must have identical length")

        A = np.zeros(mask.shape, dtype=np.float32)
        cache: Dict = {}
        for desc, w_ig in zip(selected_descriptors, ig_weights):
            w = max(0.0, float(w_ig))
            if w <= 0.0:
                continue
            row_field = self._compute_feature_voxel_row(desc, mask, mri_unit=mri_unit, structure_cache=cache)
            A += w * row_field

        if self.smooth_sigma > 0.0 and np.max(A) > 0.0:
            A = gaussian_filter(A, sigma=self.smooth_sigma)

        a_min = float(np.min(A))
        a_max = float(np.max(A))
        if a_max > a_min + eps:
            A_norm = (A - a_min) / (a_max - a_min)
        else:
            A_norm = (mask > 0).astype(np.float32)

        # Keep soft prior >= background_floor so local anatomical details remain recoverable
        # from image evidence everywhere (Section III.B)
        if self.background_floor > 0.0:
            A_norm = self.background_floor + (1.0 - self.background_floor) * A_norm

        return np.clip(A_norm, 0.0, 1.0).astype(np.float32)


def compute_structure_relevance_summary(
    selected_descriptors: Sequence[FeatureDescriptor],
    ig_weights: Sequence[float],
) -> Tuple[pd.DataFrame, np.ndarray]:
    """
    Aggregate BN feature information gain IG(X_i; Y) by anatomical structure to produce:
      1. Structure relevance summary DataFrame (total IG, normalized share %, feature count)
      2. 5-class segmentation weight vector `[w_bg, w_femur, w_fem_cart, w_tibia, w_tib_cart]`
         for Stage 3 Region-Weighted Cross-Entropy (L_RWCE).
    """
    struct_ig = {sid: 0.0 for sid in ANATOMICAL_STRUCTURES}
    struct_cnt = {sid: 0 for sid in ANATOMICAL_STRUCTURES}

    for desc, w in zip(selected_descriptors, ig_weights):
        val = max(0.0, float(w))
        struct_ig[desc.structure_id] = struct_ig.get(desc.structure_id, 0.0) + val
        struct_cnt[desc.structure_id] = struct_cnt.get(desc.structure_id, 0) + 1

    total_ig = sum(struct_ig.values())
    rows = []
    class_weights = np.ones(5, dtype=np.float32)
    class_weights[0] = 0.5  # lower weight on background relative to KOA structures

    for sid, sname in ANATOMICAL_STRUCTURES.items():
        share = (struct_ig[sid] / total_ig) if total_ig > 1e-12 else 0.25
        rows.append({
            "structure_id": sid,
            "structure_name": sname,
            "selected_feature_count": struct_cnt[sid],
            "total_information_gain": struct_ig[sid],
            "relevance_share_pct": share * 100.0,
        })
        # Diagnostic structure weight in [1.0, 2.5] proportional to BN relevance share
        class_weights[sid] = float(1.0 + 1.5 * share * 4.0 / 2.5)

    summary_df = pd.DataFrame(rows).sort_values("total_information_gain", ascending=False).reset_index(drop=True)
    return summary_df, class_weights
