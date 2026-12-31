# -*- coding: utf-8 -*-
"""
Multi-level Quantitative Anatomical Feature Extractor (Section III.D.1).

Extracts 160 clinically interpretable descriptors from each of the 4 KOA structures
(Femur, Femoral Cartilage, Tibia, Tibial Cartilage) -> 4 x 160 = 640 features (F in R^(N x 640)):
  1. First-order intensity statistics (50/structure):
     18 global descriptors (mean, std, var, skewness, kurtosis, quantiles, energy, entropy, ...)
     + 8 anatomical 3D octants x 4 stats (mean, std, skewness, kurtosis) = 32 sub-region descriptors.
  2. 3D shape & geometric descriptors (26/structure):
     volume, surface area, surface-to-volume ratio, sphericity, compactness (2 variants),
     elongation, flatness, anisotropy, 3 principal-axis lengths, bounding-box extents & fill ratio,
     normalized 3D centroid, 5 cartilage/bone thickness profile stats, medial-lateral & AP ratios.
  3. 3D GLCM-based texture measures (84/structure):
     7 canonical 3D directional offsets x 3 distances (d=1,2,3) x 4 measures
     (contrast, entropy, homogeneity, correlation).
"""
import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np
import pandas as pd
from scipy import stats

from ..config import ANATOMICAL_STRUCTURES
from ..data.nifti_io import load_nifti
from ..data.preprocessing import remap_mask_to_four_structures, standardize_mri_intensity


@dataclass(frozen=True)
class FeatureDescriptor:
    """Metadata linking each column in F (640-D) back to its anatomical structure and spatial mode."""
    index: int
    name: str
    structure_id: int
    structure_name: str
    family: str          # 'firstorder' | 'shape3d' | 'glcm3d'
    spatial_mode: str    # 'whole' | 'octant_0'..'octant_7' | 'boundary' | 'texture'
    octant_id: int = -1


# 7 canonical 3D directional offsets (dz, dy, dx)
_GLCM_DIRECTIONS_3D: Tuple[Tuple[str, Tuple[int, int, int]], ...] = (
    ("ax_x", (0, 0, 1)),
    ("ax_y", (0, 1, 0)),
    ("ax_z", (1, 0, 0)),
    ("diag_xy1", (0, 1, 1)),
    ("diag_xy2", (0, 1, -1)),
    ("diag_xz", (1, 0, 1)),
    ("diag_3d", (1, 1, 1)),
)

_FIRST_ORDER_GLOBAL_NAMES: Tuple[str, ...] = (
    "mean", "std", "variance", "skewness", "kurtosis",
    "median", "iqr", "p10", "p25", "p75", "p90",
    "min", "max", "range", "energy", "rms", "mad", "hist_entropy",
)

_OCTANT_STAT_NAMES: Tuple[str, ...] = ("mean", "std", "skewness", "kurtosis")

_SHAPE_3D_NAMES: Tuple[str, ...] = (
    "volume_mm3", "surface_area_mm2", "surface_to_volume_ratio",
    "sphericity", "compactness_v1", "compactness_v2",
    "elongation", "flatness", "anisotropy",
    "principal_axis_major_mm", "principal_axis_intermediate_mm", "principal_axis_minor_mm",
    "bbox_d_mm", "bbox_h_mm", "bbox_w_mm", "bbox_fill_ratio",
    "centroid_rel_d", "centroid_rel_h", "centroid_rel_w",
    "thickness_mean_mm", "thickness_std_mm", "thickness_max_mm",
    "thickness_p10_mm", "thickness_p90_mm",
    "medial_lateral_volume_ratio", "anterior_posterior_volume_ratio",
)

_GLCM_MEASURE_NAMES: Tuple[str, ...] = ("contrast", "entropy", "homogeneity", "correlation")


def _safe_moments_4(vals: np.ndarray, eps: float = 1e-8) -> Tuple[float, float, float, float]:
    if vals.size == 0:
        return 0.0, 0.0, 0.0, 0.0
    mean_v = float(np.mean(vals))
    if vals.size < 3:
        return mean_v, float(np.std(vals)), 0.0, 0.0
    std_v = float(np.std(vals))
    if std_v <= eps:
        return mean_v, 0.0, 0.0, 0.0
    centered = (vals - mean_v) / std_v
    skew_v = float(np.mean(centered ** 3))
    kurt_v = float(np.mean(centered ** 4) - 3.0)
    return mean_v, std_v, skew_v, kurt_v


class AnatomicalFeatureExtractor640:
    """
    Exact 640-dimensional multi-level quantitative anatomical feature extractor
    with explicit traceability to the 4 segmented knee joint structures.
    """
    def __init__(
        self,
        glcm_levels: int = 16,
        glcm_distances: Tuple[int, ...] = (1, 2, 3),
        merge_tibial_cartilage: bool = True,
    ):
        self.glcm_levels = int(glcm_levels)
        self.glcm_distances = tuple(int(d) for d in glcm_distances)
        self.merge_tibial_cartilage = merge_tibial_cartilage
        self.descriptors: List[FeatureDescriptor] = self._build_catalog()
        assert len(self.descriptors) == 640, f"Expected 640 descriptors, got {len(self.descriptors)}"

    def _build_catalog(self) -> List[FeatureDescriptor]:
        catalog: List[FeatureDescriptor] = []
        idx = 0
        for sid, sname in ANATOMICAL_STRUCTURES.items():
            # 1. Global first-order (18)
            for fn in _FIRST_ORDER_GLOBAL_NAMES:
                catalog.append(FeatureDescriptor(
                    index=idx, name=f"{sname}__firstorder__{fn}",
                    structure_id=sid, structure_name=sname,
                    family="firstorder", spatial_mode="whole", octant_id=-1,
                ))
                idx += 1
            # 2. Octant compartmental first-order (8 x 4 = 32)
            for oct_id in range(8):
                for fn in _OCTANT_STAT_NAMES:
                    catalog.append(FeatureDescriptor(
                        index=idx, name=f"{sname}__firstorder_oct{oct_id}__{fn}",
                        structure_id=sid, structure_name=sname,
                        family="firstorder", spatial_mode=f"octant_{oct_id}", octant_id=oct_id,
                    ))
                    idx += 1
            # 3. 3D shape descriptors (26)
            for fn in _SHAPE_3D_NAMES:
                smode = "boundary" if ("surface" in fn or "sphericity" in fn or "compactness" in fn) else "whole"
                catalog.append(FeatureDescriptor(
                    index=idx, name=f"{sname}__shape3d__{fn}",
                    structure_id=sid, structure_name=sname,
                    family="shape3d", spatial_mode=smode, octant_id=-1,
                ))
                idx += 1
            # 4. 3D GLCM texture measures (7 dirs x 3 dists x 4 = 84)
            for dir_name, _ in _GLCM_DIRECTIONS_3D:
                for dist in self.glcm_distances:
                    for mn in _GLCM_MEASURE_NAMES:
                        catalog.append(FeatureDescriptor(
                            index=idx, name=f"{sname}__glcm3d_{dir_name}_d{dist}__{mn}",
                            structure_id=sid, structure_name=sname,
                            family="glcm3d", spatial_mode="texture", octant_id=-1,
                        ))
                        idx += 1
        return catalog

    @property
    def feature_names(self) -> List[str]:
        return [d.name for d in self.descriptors]

    def _extract_first_order(
        self,
        sub_mri: np.ndarray,
        sub_mask: np.ndarray,
        coords_local: np.ndarray,
    ) -> np.ndarray:
        out = np.zeros(50, dtype=np.float64)
        vals = sub_mri[sub_mask]
        if vals.size == 0:
            return out

        mean_v, std_v, skew_v, kurt_v = _safe_moments_4(vals)
        var_v = std_v * std_v
        q10, q25, q50, q75, q90 = np.percentile(vals, [10, 25, 50, 75, 90])
        min_v, max_v = float(np.min(vals)), float(np.max(vals))
        energy_v = float(np.mean(vals ** 2))
        rms_v = math.sqrt(max(energy_v, 0.0))
        mad_v = float(np.mean(np.abs(vals - mean_v)))

        hist, _ = np.histogram(vals, bins=self.glcm_levels, range=(0.0, 1.0))
        p_hist = hist.astype(np.float64) / max(float(vals.size), 1.0)
        p_pos = p_hist[p_hist > 0]
        ent_v = float(-np.sum(p_pos * np.log2(p_pos)))

        out[:18] = [
            mean_v, std_v, var_v, skew_v, kurt_v,
            float(q50), float(q75 - q25), float(q10), float(q25), float(q75), float(q90),
            min_v, max_v, max_v - min_v, energy_v, rms_v, mad_v, ent_v,
        ]

        # 8 spatial octants around the structure's 3D centroid
        center = coords_local.mean(axis=0)
        b0 = (coords_local[:, 0] >= center[0]).astype(np.int32)
        b1 = (coords_local[:, 1] >= center[1]).astype(np.int32)
        b2 = (coords_local[:, 2] >= center[2]).astype(np.int32)
        oct_codes = b0 * 4 + b1 * 2 + b2  # 0..7

        for oct_id in range(8):
            oct_vals = vals[oct_codes == oct_id]
            om, os_, osk, oku = _safe_moments_4(oct_vals)
            base = 18 + oct_id * 4
            out[base:base + 4] = [om, os_, osk, oku]

        return out

    def _extract_shape_3d(
        self,
        sub_mask: np.ndarray,
        coords_local: np.ndarray,
        bbox_mins: np.ndarray,
        full_shape: Tuple[int, int, int],
        spacing_mm: Tuple[float, float, float],
        eps: float = 1e-8,
    ) -> np.ndarray:
        out = np.zeros(26, dtype=np.float64)
        n_vox = coords_local.shape[0]
        if n_vox == 0:
            return out

        sd, sh, sw = float(spacing_mm[0]), float(spacing_mm[1]), float(spacing_mm[2])
        voxel_vol = sd * sh * sw
        vol_mm3 = float(n_vox) * voxel_vol

        # Exact 6-connected exposed voxel-face physical surface area
        padded = np.pad(sub_mask.astype(np.int8), pad_width=1, mode="constant", constant_values=0)
        faces_d = np.sum(np.abs(np.diff(padded, axis=0))) * (sh * sw)
        faces_h = np.sum(np.abs(np.diff(padded, axis=1))) * (sd * sw)
        faces_w = np.sum(np.abs(np.diff(padded, axis=2))) * (sd * sh)
        area_mm2 = float(faces_d + faces_h + faces_w)

        svr = area_mm2 / max(vol_mm3, eps)
        sphericity = ((math.pi ** (1.0 / 3.0)) * ((6.0 * vol_mm3) ** (2.0 / 3.0))) / max(area_mm2, eps)
        comp_v1 = vol_mm3 / max(math.sqrt(math.pi) * (area_mm2 ** 1.5), eps)
        comp_v2 = (36.0 * math.pi * (vol_mm3 ** 2)) / max(area_mm2 ** 3, eps)

        # Physical 3D principal-axis lengths via inertia covariance eigenvalues
        phys_coords = coords_local.astype(np.float64) * np.array([sd, sh, sw], dtype=np.float64)
        if n_vox >= 4:
            centered = phys_coords - phys_coords.mean(axis=0, keepdims=True)
            cov = (centered.T @ centered) / float(n_vox)
            eigvals = np.linalg.eigvalsh(cov)
            eigvals = np.sort(np.maximum(eigvals, 0.0))[::-1]  # lambda_1 >= lambda_2 >= lambda_3
        else:
            eigvals = np.array([voxel_vol, voxel_vol, voxel_vol], dtype=np.float64)

        l1, l2, l3 = float(eigvals[0]), float(eigvals[1]), float(eigvals[2])
        elongation = 1.0 - math.sqrt(l2 / max(l1, eps)) if l1 > eps else 0.0
        flatness = 1.0 - math.sqrt(l3 / max(l1, eps)) if l1 > eps else 0.0
        anisotropy = math.sqrt(l2 / max(l3, eps)) if l3 > eps else 0.0
        ax_major = 4.0 * math.sqrt(l1)
        ax_inter = 4.0 * math.sqrt(l2)
        ax_minor = 4.0 * math.sqrt(l3)

        bbox_d = float(sub_mask.shape[0]) * sd
        bbox_h = float(sub_mask.shape[1]) * sh
        bbox_w = float(sub_mask.shape[2]) * sw
        bbox_fill = vol_mm3 / max(bbox_d * bbox_h * bbox_w, eps)

        global_centroid = coords_local.mean(axis=0) + bbox_mins
        c_rel_d = float(global_centroid[0]) / max(float(full_shape[0]), 1.0)
        c_rel_h = float(global_centroid[1]) / max(float(full_shape[1]), 1.0)
        c_rel_w = float(global_centroid[2]) / max(float(full_shape[2]), 1.0)

        # Thickness profile along superior-inferior / primary projection axis
        # Choose axis with smallest bounding extent (cartilage sheet thickness axis)
        axis_extents_mm = [bbox_d, bbox_h, bbox_w]
        thick_axis = int(np.argmin(axis_extents_mm))
        thick_vox = np.sum(sub_mask, axis=thick_axis)
        nonzero_thick = thick_vox[thick_vox > 0].astype(np.float64) * float(spacing_mm[thick_axis])
        if nonzero_thick.size > 0:
            t_mean = float(np.mean(nonzero_thick))
            t_std = float(np.std(nonzero_thick))
            t_max = float(np.max(nonzero_thick))
            t_p10, t_p90 = [float(x) for x in np.percentile(nonzero_thick, [10, 90])]
        else:
            t_mean = t_std = t_max = t_p10 = t_p90 = 0.0

        mid_d = sub_mask.shape[0] // 2
        mid_h = sub_mask.shape[1] // 2
        ml_ratio = float(np.sum(sub_mask[:max(1, mid_d)])) / max(float(n_vox), 1.0)
        ap_ratio = float(np.sum(sub_mask[:, :max(1, mid_h), :])) / max(float(n_vox), 1.0)

        out[:] = [
            vol_mm3, area_mm2, svr,
            sphericity, comp_v1, comp_v2,
            elongation, flatness, anisotropy,
            ax_major, ax_inter, ax_minor,
            bbox_d, bbox_h, bbox_w, bbox_fill,
            c_rel_d, c_rel_h, c_rel_w,
            t_mean, t_std, t_max, t_p10, t_p90,
            ml_ratio, ap_ratio,
        ]
        return out

    def _extract_glcm_3d(
        self,
        sub_mri_unit: np.ndarray,
        sub_mask: np.ndarray,
        eps: float = 1e-10,
    ) -> np.ndarray:
        L = self.glcm_levels
        n_total = len(_GLCM_DIRECTIONS_3D) * len(self.glcm_distances) * 4
        out = np.zeros(n_total, dtype=np.float64)
        if not np.any(sub_mask):
            return out

        # Quantize [0, 1] MRI inside sub-box to 0..L-1
        quant = np.clip(np.floor(sub_mri_unit * L).astype(np.int32), 0, L - 1)
        ii, jj = np.meshgrid(np.arange(L, dtype=np.float64), np.arange(L, dtype=np.float64), indexing="ij")
        diff_sq = (ii - jj) ** 2
        inv_diff = 1.0 / (1.0 + np.abs(ii - jj))

        D, H, W = sub_mask.shape
        write_pos = 0

        for _, (dz, dy, dx) in _GLCM_DIRECTIONS_3D:
            for dist in self.glcm_distances:
                sz, sy, sx = dz * dist, dy * dist, dx * dist
                if abs(sz) >= D or abs(sy) >= H or abs(sx) >= W:
                    write_pos += 4
                    continue

                z1 = slice(max(0, -sz), D - max(0, sz))
                z2 = slice(max(0, sz), D - max(0, -sz))
                y1 = slice(max(0, -sy), H - max(0, sy))
                y2 = slice(max(0, sy), H - max(0, -sy))
                x1 = slice(max(0, -sx), W - max(0, sx))
                x2 = slice(max(0, sx), W - max(0, -sx))

                valid = sub_mask[z1, y1, x1] & sub_mask[z2, y2, x2]
                n_pairs = int(np.count_nonzero(valid))
                if n_pairs < 2:
                    write_pos += 4
                    continue

                q1 = quant[z1, y1, x1][valid]
                q2 = quant[z2, y2, x2][valid]

                # Symmetric co-occurrence counts via fast vectorized bincount
                counts = np.bincount(q1 * L + q2, minlength=L * L).reshape(L, L).astype(np.float64)
                counts = counts + counts.T
                p_mat = counts / max(float(counts.sum()), eps)

                contrast = float(np.sum(diff_sq * p_mat))
                p_pos = p_mat[p_mat > 0]
                entropy = float(-np.sum(p_pos * np.log2(p_pos)))
                homogeneity = float(np.sum(inv_diff * p_mat))

                px = np.sum(p_mat, axis=1)
                py = np.sum(p_mat, axis=0)
                ux = float(np.sum(np.arange(L, dtype=np.float64) * px))
                uy = float(np.sum(np.arange(L, dtype=np.float64) * py))
                vx = float(np.sum(((np.arange(L, dtype=np.float64) - ux) ** 2) * px))
                vy = float(np.sum(((np.arange(L, dtype=np.float64) - uy) ** 2) * py))
                denom = math.sqrt(max(vx * vy, 0.0))
                if denom > eps:
                    corr = float(np.sum((ii - ux) * (jj - uy) * p_mat) / denom)
                else:
                    corr = 0.0

                out[write_pos:write_pos + 4] = [contrast, entropy, homogeneity, corr]
                write_pos += 4

        return out

    def extract_single_volume(
        self,
        mri: np.ndarray,
        mask: np.ndarray,
        spacing_mm: Tuple[float, float, float] = (0.7, 0.3646, 0.3646),
        mask_already_remapped: bool = False,
    ) -> np.ndarray:
        """
        Extract the 640-D quantitative feature vector from one 3D MRI and its segmentation mask.
        Uses fast 1D projection bounding-box pre-cropping and O(1) LUT label mapping.
        """
        full_shape = mask.shape
        fg_mask = mask > 0
        if not np.any(fg_mask):
            return np.zeros(640, dtype=np.float64)

        # Fast 1D marginal projections to crop tight joint ROI before voxel processing
        d_idx = np.where(np.any(fg_mask, axis=(1, 2)))[0]
        h_idx = np.where(np.any(fg_mask, axis=(0, 2)))[0]
        w_idx = np.where(np.any(fg_mask, axis=(0, 1)))[0]
        roi_offset = np.array([int(d_idx[0]), int(h_idx[0]), int(w_idx[0])], dtype=np.int64)
        roi_sl = (
            slice(int(d_idx[0]), int(d_idx[-1]) + 1),
            slice(int(h_idx[0]), int(h_idx[-1]) + 1),
            slice(int(w_idx[0]), int(w_idx[-1]) + 1),
        )

        # Fast percentile [0, 1] MRI intensity standardization using strided foreground sampling
        mri_f = mri.astype(np.float32, copy=False)
        sample_vals = mri_f.ravel()[::8]
        fg_sample = sample_vals[sample_vals > 0]
        if fg_sample.size < 32:
            fg_sample = sample_vals
        lo, hi = np.percentile(fg_sample, [0.5, 99.5])
        if hi <= lo + 1e-6:
            lo, hi = float(mri_f.min()), float(mri_f.max())
        mri_roi_unit = np.clip((mri_f[roi_sl] - float(lo)) / max(float(hi - lo), 1e-6), 0.0, 1.0)

        raw_roi_mask = np.rint(mask[roi_sl]).astype(np.int32, copy=False)
        if not mask_already_remapped and self.merge_tibial_cartilage:
            lut = np.array([0, 1, 2, 3, 4, 4], dtype=np.int32)
            proc_mask = lut[np.clip(raw_roi_mask, 0, 5)]
        else:
            proc_mask = raw_roi_mask

        feat_vec = np.zeros(640, dtype=np.float64)

        for s_idx, sid in enumerate(ANATOMICAL_STRUCTURES.keys()):
            offset = s_idx * 160
            region_bool = (proc_mask == sid)
            if not np.any(region_bool):
                continue

            sd_i = np.where(np.any(region_bool, axis=(1, 2)))[0]
            sh_i = np.where(np.any(region_bool, axis=(0, 2)))[0]
            sw_i = np.where(np.any(region_bool, axis=(0, 1)))[0]
            sl = (
                slice(int(sd_i[0]), int(sd_i[-1]) + 1),
                slice(int(sh_i[0]), int(sh_i[-1]) + 1),
                slice(int(sw_i[0]), int(sw_i[-1]) + 1),
            )
            sub_mask = region_bool[sl]
            sub_mri = mri_roi_unit[sl]
            coords_local = np.argwhere(sub_mask)
            global_mins = roi_offset + np.array([int(sd_i[0]), int(sh_i[0]), int(sw_i[0])], dtype=np.int64)

            f_first = self._extract_first_order(sub_mri, sub_mask, coords_local)
            f_shape = self._extract_shape_3d(sub_mask, coords_local, global_mins, full_shape, spacing_mm)
            f_glcm = self._extract_glcm_3d(sub_mri, sub_mask)

            feat_vec[offset:offset + 50] = f_first
            feat_vec[offset + 50:offset + 76] = f_shape
            feat_vec[offset + 76:offset + 160] = f_glcm

        feat_vec = np.nan_to_num(feat_vec, nan=0.0, posinf=0.0, neginf=0.0)
        return feat_vec

    def _extract_row_worker(
        self,
        subj_id: int,
        mri_path: str,
        mask_path: str,
        pred_mask: Optional[np.ndarray] = None,
    ) -> Tuple[int, np.ndarray]:
        mri_vol = load_nifti(mri_path, dtype=np.float32)
        if pred_mask is not None:
            msk_data = pred_mask
            already_mapped = True
        else:
            msk_data = load_nifti(mask_path, dtype=np.int32).data
            already_mapped = False
        vec = self.extract_single_volume(
            mri=mri_vol.data,
            mask=msk_data,
            spacing_mm=mri_vol.spacing_mm,
            mask_already_remapped=already_mapped,
        )
        return subj_id, vec

    def extract_dataset_from_dataframe(
        self,
        df: pd.DataFrame,
        mri_col: str = "mri_path",
        mask_col: str = "mask_path",
        predicted_masks: Optional[Dict[int, np.ndarray]] = None,
        n_jobs: int = 4,
        verbose: bool = True,
    ) -> pd.DataFrame:
        """
        Batch-extract 640-D features for a cohort DataFrame (strictly using warm-up predicted
        masks when `predicted_masks` is provided, or reference masks otherwise).
        Supports multi-worker parallel extraction via `joblib`.
        """
        total = len(df)
        tasks = []
        for idx, (_, row) in enumerate(df.iterrows()):
            subj_id = int(row["ID"]) if "ID" in row else idx
            pm = predicted_masks.get(subj_id) if predicted_masks is not None else None
            tasks.append((subj_id, str(row[mri_col]), str(row[mask_col]), pm))

        use_parallel = (n_jobs != 1) and (predicted_masks is None) and (total >= 8)
        if use_parallel:
            from concurrent.futures import ThreadPoolExecutor
            max_workers = min(max(int(n_jobs), 2), 8) if int(n_jobs) > 0 else 4
            if verbose:
                print(f"[FeatureExtractor640] Extracting {total} 3D scans (threads={max_workers})...", flush=True)
            results = []
            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                futures = [pool.submit(self._extract_row_worker, sid, mp, kp, None) for sid, mp, kp, _ in tasks]
                for idx, fut in enumerate(futures):
                    results.append(fut.result())
                    if verbose and ((idx + 1) % 15 == 0 or (idx + 1) == total):
                        print(f"[FeatureExtractor640] Processed {idx + 1}/{total} scans", flush=True)

        if not use_parallel:
            results = []
            for idx, (sid, mp, kp, pm) in enumerate(tasks):
                results.append(self._extract_row_worker(sid, mp, kp, pm))
                if verbose and ((idx + 1) % 20 == 0 or (idx + 1) == total):
                    print(f"[FeatureExtractor640] Processed {idx + 1}/{total} scans", flush=True)

        ids = [r[0] for r in results]
        rows = [r[1] for r in results]
        mat = np.vstack(rows) if rows else np.zeros((0, 640), dtype=np.float64)
        out_df = pd.DataFrame(mat, columns=self.feature_names)
        out_df.insert(0, "ID", ids)
        return out_df


def build_legacy_640_metadata() -> List[FeatureDescriptor]:
    """
    Build anatomical traceability descriptors for the existing `d:/CNN_Bayesian/feature/features.npy`
    (5 OAI-ZIB sub-structures x 128 features = 640 columns, mapped onto the 4 KOA anatomical targets).
    """
    # Legacy order in `run_feature_extraction.py`: 1=femur, 2=femoral_cartilage, 3=tibia, 4=med_tib_cart, 5=lat_tib_cart
    raw_to_paper = {
        0: (1, "femur"),
        1: (2, "femoral_cartilage"),
        2: (3, "tibia"),
        3: (4, "tibial_cartilage"),
        4: (4, "tibial_cartilage"),
    }
    descs: List[FeatureDescriptor] = []
    for idx in range(640):
        block = idx // 128
        local_i = idx % 128
        sid, sname = raw_to_paper[block]
        sub_tag = "med" if block == 3 else ("lat" if block == 4 else "main")
        descs.append(FeatureDescriptor(
            index=idx,
            name=f"{sname}_{sub_tag}__feat_{local_i:03d}",
            structure_id=sid,
            structure_name=sname,
            family="quantitative",
            spatial_mode="whole",
            octant_id=-1,
        ))
    return descs
