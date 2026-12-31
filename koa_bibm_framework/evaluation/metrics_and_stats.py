# -*- coding: utf-8 -*-
"""
Segmentation & KOA Staging Evaluation Metrics and Statistical Tests (Section IV.A):
  - Segmentation: per-structure Dice & IoU, mean Dice (mDice), mean IoU (mIoU)
  - Staging: Accuracy, Macro-F1, Per-stage F1 (early-to-mild, moderate, severe),
             Macro OvR ROC-AUC, Quadratic Weighted Kappa (QWK)
  - Statistics: Bootstrap 95% confidence intervals and paired Wilcoxon signed-rank test.
"""
from typing import Dict, Optional, Sequence, Tuple
import numpy as np
from scipy import stats
from sklearn.metrics import (
    accuracy_score,
    cohen_kappa_score,
    f1_score,
    roc_auc_score,
)
from sklearn.preprocessing import label_binarize

from ..config import ANATOMICAL_STRUCTURES, STAGE_ID_TO_NAME


def compute_segmentation_metrics(
    pred_mask: np.ndarray,
    true_mask: np.ndarray,
    structure_ids: Sequence[int] = (1, 2, 3, 4),
    eps: float = 1e-7,
) -> Dict[str, float]:
    """
    Compute per-structure Dice & IoU and mean Dice (mDice, %) / mean IoU (mIoU, %)
    over the four KOA anatomical structures (Section IV.A & Table I).
    """
    pred = np.asarray(pred_mask, dtype=np.int32)
    true = np.asarray(true_mask, dtype=np.int32)

    dices = []
    ious = []
    metrics: Dict[str, float] = {}

    for sid in structure_ids:
        sname = ANATOMICAL_STRUCTURES.get(sid, f"class_{sid}")
        p_bin = (pred == sid)
        t_bin = (true == sid)
        inter = float(np.count_nonzero(p_bin & t_bin))
        p_sum = float(np.count_nonzero(p_bin))
        t_sum = float(np.count_nonzero(t_bin))
        union = p_sum + t_sum - inter

        if p_sum == 0.0 and t_sum == 0.0:
            dice_val, iou_val = 100.0, 100.0
        else:
            dice_val = 100.0 * (2.0 * inter + eps) / (p_sum + t_sum + eps)
            iou_val = 100.0 * (inter + eps) / (union + eps)

        metrics[f"dice_{sname}"] = dice_val
        metrics[f"iou_{sname}"] = iou_val
        dices.append(dice_val)
        ious.append(iou_val)

    metrics["mDice"] = float(np.mean(dices)) if dices else 0.0
    metrics["mIoU"] = float(np.mean(ious)) if ious else 0.0
    return metrics


def compute_staging_metrics(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    y_prob: Optional[np.ndarray] = None,
    classes: Tuple[int, ...] = (0, 1, 2),
) -> Dict[str, float]:
    """
    Compute all KOA staging evaluation metrics required by Section IV.A & IV.B:
      Accuracy, Macro-F1, Per-stage F1, Macro OvR AUC, and Quadratic Weighted Kappa (QWK).
    """
    yt = np.asarray(y_true, dtype=np.int32)
    yp = np.asarray(y_pred, dtype=np.int32)

    acc = float(accuracy_score(yt, yp))
    macro_f1 = float(f1_score(yt, yp, labels=list(classes), average="macro", zero_division=0))
    per_cls_f1 = f1_score(yt, yp, labels=list(classes), average=None, zero_division=0)

    try:
        qwk = float(cohen_kappa_score(yt, yp, labels=list(classes), weights="quadratic"))
        if np.isnan(qwk):
            qwk = 0.0
    except Exception:
        qwk = 0.0

    auc_val = float("nan")
    if y_prob is not None:
        probs = np.asarray(y_prob, dtype=np.float64)
        # Ensure rows sum to 1
        row_sums = np.sum(probs, axis=1, keepdims=True)
        probs = np.divide(probs, np.maximum(row_sums, 1e-12))
        try:
            present = np.unique(yt)
            if len(present) == len(classes):
                y_bin = label_binarize(yt, classes=list(classes))
                auc_val = float(roc_auc_score(y_bin, probs, average="macro", multi_class="ovr"))
            elif len(present) == 2:
                c_pos = int(present[1])
                auc_val = float(roc_auc_score((yt == c_pos).astype(int), probs[:, c_pos]))
        except Exception:
            auc_val = float("nan")

    out: Dict[str, float] = {
        "accuracy": acc,
        "macro_f1": macro_f1,
        "auc": auc_val,
        "qwk": qwk,
    }
    for idx, cid in enumerate(classes):
        cname = STAGE_ID_TO_NAME.get(cid, f"stage_{cid}").replace("-", "_")
        out[f"f1_{cname}"] = float(per_cls_f1[idx])
    return out


def compute_bootstrap_ci(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    y_prob: Optional[np.ndarray] = None,
    n_iterations: int = 1000,
    confidence: float = 0.95,
    random_seed: int = 42,
) -> Dict[str, Tuple[float, float]]:
    """
    Non-parametric bootstrap 95% confidence intervals for Accuracy, Macro-F1, AUC, and QWK
    (Section IV.A).
    """
    yt = np.asarray(y_true, dtype=np.int32)
    yp = np.asarray(y_pred, dtype=np.int32)
    probs = np.asarray(y_prob, dtype=np.float64) if y_prob is not None else None
    n = len(yt)
    rng = np.random.default_rng(random_seed)

    keys = ("accuracy", "macro_f1", "auc", "qwk")
    samples: Dict[str, list] = {k: [] for k in keys}

    for _ in range(n_iterations):
        idx = rng.integers(0, n, size=n)
        if len(np.unique(yt[idx])) < 2:
            continue
        m = compute_staging_metrics(yt[idx], yp[idx], probs[idx] if probs is not None else None)
        for k in keys:
            if not np.isnan(m[k]):
                samples[k].append(m[k])

    alpha_tail = (1.0 - confidence) / 2.0 * 100.0
    cis: Dict[str, Tuple[float, float]] = {}
    for k in keys:
        vals = samples[k]
        if len(vals) >= 10:
            lo, hi = np.percentile(vals, [alpha_tail, 100.0 - alpha_tail])
            cis[k] = (float(lo), float(hi))
        else:
            cis[k] = (float("nan"), float("nan"))
    return cis


def paired_wilcoxon_test(
    bn_scores: Sequence[float],
    baseline_scores: Sequence[float],
) -> Dict[str, float]:
    """
    Paired Wilcoxon signed-rank test comparing the proposed BN framework against
    the strongest non-BN baseline across validation folds or paired subject log-likelihoods
    (Section IV.A).
    """
    a = np.asarray(bn_scores, dtype=np.float64)
    b = np.asarray(baseline_scores, dtype=np.float64)
    diffs = a - b
    if np.all(np.abs(diffs) < 1e-12):
        return {"statistic": 0.0, "p_value": 1.0, "mean_diff": 0.0}
    try:
        res = stats.wilcoxon(a, b, zero_method="wilcox", alternative="two-sided")
        return {
            "statistic": float(res.statistic),
            "p_value": float(res.pvalue),
            "mean_diff": float(np.mean(diffs)),
        }
    except Exception:
        return {"statistic": float("nan"), "p_value": float("nan"), "mean_diff": float(np.mean(diffs))}
