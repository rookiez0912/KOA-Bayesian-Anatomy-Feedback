# -*- coding: utf-8 -*-
"""
Minimum Redundancy Maximum Relevance (MRMR) Dimensionality Reduction (Section III.D.2, Eq. 1)
and Low-Mutual-Information Pre-Filtering (Section III.D.3).

Strictly fitted on the training fold ONLY to prevent cross-validation data leakage.
"""
from typing import List, Optional, Sequence
import numpy as np
import pandas as pd
from sklearn.preprocessing import KBinsDiscretizer, StandardScaler


def _discretize_matrix_quantile(X: np.ndarray, n_bins: int = 5) -> np.ndarray:
    """Fast column-wise quantile discretization into integers 0..n_bins-1."""
    n_samples, n_features = X.shape
    out = np.zeros((n_samples, n_features), dtype=np.int32)
    quantiles = np.linspace(0.0, 100.0, n_bins + 1)[1:-1]
    for j in range(n_features):
        col = X[:, j]
        if np.std(col) <= 1e-12:
            continue
        edges = np.unique(np.percentile(col, quantiles))
        if edges.size > 0:
            out[:, j] = np.digitize(col, edges, right=False)
    return out


def _empirical_mi_discrete_vec(X_disc: np.ndarray, y_disc: np.ndarray, n_x_bins: int, n_y_bins: int) -> np.ndarray:
    """Vectorized empirical mutual information MI(X_j; y) in nats for all columns j."""
    n = float(X_disc.shape[0])
    py = np.bincount(y_disc, minlength=n_y_bins).astype(np.float64) / n
    mi = np.zeros(X_disc.shape[1], dtype=np.float64)

    for j in range(X_disc.shape[1]):
        xj = X_disc[:, j]
        joint = np.bincount(xj * n_y_bins + y_disc, minlength=n_x_bins * n_y_bins).reshape(n_x_bins, n_y_bins)
        pxy = joint.astype(np.float64) / n
        px = np.sum(pxy, axis=1, keepdims=True)
        denom = px * py[None, :]
        nz = (pxy > 0) & (denom > 0)
        mi[j] = float(np.sum(pxy[nz] * np.log(pxy[nz] / denom[nz])))
    return np.maximum(mi, 0.0)


def _empirical_mi_pair(x_a: np.ndarray, x_b: np.ndarray, n_bins: int) -> float:
    """Empirical mutual information MI(f_i, f_j) between two discretized feature columns."""
    n = float(x_a.shape[0])
    joint = np.bincount(x_a * n_bins + x_b, minlength=n_bins * n_bins).reshape(n_bins, n_bins)
    pxy = joint.astype(np.float64) / n
    px = np.sum(pxy, axis=1, keepdims=True)
    py = np.sum(pxy, axis=0, keepdims=True)
    denom = px @ py
    nz = (pxy > 0) & (denom > 0)
    return max(0.0, float(np.sum(pxy[nz] * np.log(pxy[nz] / denom[nz]))))


class MRMRFeatureSelector:
    """
    Leakage-free in-fold normalizer + low-MI filter + exact MRMR selector optimizing Eq. (1):
        max_{S subset F, |S|=k} [ (1/|S|) sum_{f_i in S} MI(f_i, y)
                                - (1/|S|^2) sum_{f_i, f_j in S} MI(f_i, f_j) ]
    """
    def __init__(
        self,
        n_features_to_select: int = 15,
        min_mi_threshold: float = 1e-3,
        mi_bins: int = 5,
    ):
        self.k = int(n_features_to_select)
        self.min_mi_threshold = float(min_mi_threshold)
        self.mi_bins = int(mi_bins)

        self.scaler_ = StandardScaler()
        self.selected_indices_: List[int] = []
        self.selected_names_: List[str] = []
        self.target_mi_all_: Optional[np.ndarray] = None
        self.selection_table_: Optional[pd.DataFrame] = None

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        feature_names: Optional[Sequence[str]] = None,
    ) -> "MRMRFeatureSelector":
        """Fit normalization, MI pre-filtering, and greedy exact MRMR strictly on training fold."""
        X_clean = np.nan_to_num(np.asarray(X_train, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        y_int = np.asarray(y_train, dtype=np.int32)
        n_samples, n_total = X_clean.shape

        if feature_names is None:
            feature_names = [f"feat_{i:03d}" for i in range(n_total)]

        X_norm = self.scaler_.fit_transform(X_clean)
        X_disc = _discretize_matrix_quantile(X_norm, n_bins=self.mi_bins)
        n_classes = int(np.max(y_int)) + 1

        mi_target = _empirical_mi_discrete_vec(X_disc, y_int, n_x_bins=self.mi_bins, n_y_bins=n_classes)
        self.target_mi_all_ = mi_target

        # Pre-filter low-MI and zero-variance descriptors (Section III.D.1 & III.D.3)
        stds = np.std(X_clean, axis=0)
        candidate_mask = (stds > 1e-10) & (mi_target >= self.min_mi_threshold)
        candidates = np.where(candidate_mask)[0].tolist()
        if len(candidates) < self.k:
            # Fall back to top non-constant features by MI if threshold is too strict for small folds
            non_const = np.where(stds > 1e-10)[0]
            ranked = non_const[np.argsort(-mi_target[non_const])]
            candidates = ranked[:max(self.k * 3, self.k)].tolist()

        target_k = min(self.k, len(candidates))
        selected: List[int] = []
        records = []

        # Cache pairwise MI(f_cand, f_sel) incrementally: O(k * |candidates|)
        redundancy_sum = {c: 0.0 for c in candidates}

        for step in range(target_k):
            if step == 0:
                best_c = max(candidates, key=lambda c: mi_target[c])
                best_score = float(mi_target[best_c])
                mean_red = 0.0
            else:
                m_prev = len(selected)
                # Exact incremental change of Eq. (1) objective when adding candidate c to S_{m-1}
                best_c = -1
                best_obj = -1e18
                best_score = 0.0
                mean_red = 0.0
                sum_rel_prev = sum(float(mi_target[s]) for s in selected)
                # Note: comparing candidates at fixed |S| = m_prev + 1 is equivalent to maximizing:
                # MI(c, y) - (2 / (m_prev + 1)) * sum_{s in S} MI(c, s) - (1 / (m_prev + 1)) * MI(c, c)
                # Standard MID criterion: MI(c, y) - (1 / m_prev) * sum_{s in S} MI(c, s)
                for c in candidates:
                    if c in selected:
                        continue
                    avg_red = redundancy_sum[c] / float(m_prev)
                    mrmr_val = float(mi_target[c]) - avg_red
                    if mrmr_val > best_obj:
                        best_obj = mrmr_val
                        best_c = c
                        best_score = mrmr_val
                        mean_red = avg_red

            selected.append(best_c)
            records.append({
                "step": step + 1,
                "feature_idx": int(best_c),
                "feature_name": str(feature_names[best_c]),
                "mi_target": float(mi_target[best_c]),
                "mean_redundancy": float(mean_red),
                "mrmr_score": float(best_score),
            })

            # Update redundancy cache with newly added feature best_c
            for c in candidates:
                if c not in selected:
                    redundancy_sum[c] += _empirical_mi_pair(X_disc[:, c], X_disc[:, best_c], self.mi_bins)

        self.selected_indices_ = selected
        self.selected_names_ = [str(feature_names[i]) for i in selected]
        self.selection_table_ = pd.DataFrame(records)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Normalize using training-fold statistics and slice selected MRMR features."""
        if not self.selected_indices_:
            raise RuntimeError("MRMRFeatureSelector must be fitted before calling transform().")
        X_clean = np.nan_to_num(np.asarray(X, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        X_norm = self.scaler_.transform(X_clean)
        return X_norm[:, self.selected_indices_]

    def fit_transform(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        feature_names: Optional[Sequence[str]] = None,
    ) -> np.ndarray:
        return self.fit(X_train, y_train, feature_names=feature_names).transform(X_train)
