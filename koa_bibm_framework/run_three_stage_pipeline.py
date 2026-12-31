# -*- coding: utf-8 -*-
"""
Unified CLI Entrypoint for the IEEE BIBM 2026 Three-Stage KOA Staging Framework:
  1) `--mode full3d` : End-to-end Stage 1 (3D U-Net Warm-up) -> Stage 2 (640-D + MRMR + PC/MLE/MAP BN)
                       -> Stage 3 (CDSA Spatial Attention Feedback Fine-Tuning) -> 5-Fold Evaluation.
  2) `--mode bn_cv`  : Leakage-free 5-fold patient-level CV for 640-D anatomical features + MRMR +
                       PC/MLE/MAP BN + CDSA 3D spatial prior projection + SVM/RF baselines + Wilcoxon & Bootstrap CI.
"""
import argparse
import os
import sys

# Support direct script execution `python koa_bibm_framework/run_three_stage_pipeline.py`
if __package__ is None or __package__ == "":
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from koa_bibm_framework.config import DEFAULT_LABEL_CSV, DEFAULT_OUTPUT_DIR, ExperimentConfig
from koa_bibm_framework.pipeline.three_stage_trainer import ThreeStageKOAFramework


def parse_args():
    parser = argparse.ArgumentParser(
        description="Bayesian Dependency-Guided Anatomy Feedback Framework for Interpretable KOA Staging"
    )
    parser.add_argument(
        "--mode",
        choices=["full3d", "bn_cv"],
        default="full3d",
        help="Execution mode: 'full3d' runs full 3D U-Net + BN + CDSA feedback 3-stage training; "
             "'bn_cv' runs 5-fold 640-D feature + MRMR + BN + CDSA prior projection & statistical evaluation.",
    )
    parser.add_argument("--label_csv", type=str, default=DEFAULT_LABEL_CSV, help="Path to labels_with_id.csv")
    parser.add_argument("--output_dir", type=str, default=DEFAULT_OUTPUT_DIR, help="Output directory")
    parser.add_argument("--precomputed_npy", type=str, default=None, help="Optional pre-extracted (N, 640) .npy matrix")
    parser.add_argument("--max_subjects", type=int, default=None, help="Optional subset size for quick smoke runs")
    parser.add_argument("--n_splits", type=int, default=5, help="Number of patient-level CV folds (default: 5)")
    parser.add_argument("--mrmr_k", type=int, default=15, help="Number of MRMR selected features (default: 15)")
    parser.add_argument("--pc_alpha", type=float, default=0.01, help="PC significance level alpha (default: 0.01)")
    parser.add_argument("--warmup_epochs", type=int, default=120, help="Max Stage-1 warm-up epochs (default: 120)")
    parser.add_argument("--finetune_epochs", type=int, default=80, help="Max Stage-3 CDSA fine-tune epochs (default: 80)")
    parser.add_argument("--patience", type=int, default=50, help="Early stopping patience on val mDice (default: 50)")
    parser.add_argument("--batch_size", type=int, default=2, help="3D U-Net batch size (default: 2)")
    parser.add_argument("--lr", type=float, default=1e-4, help="Adam learning rate (default: 1e-4)")
    parser.add_argument(
        "--volume_shape",
        type=int,
        nargs=3,
        default=[96, 160, 160],
        metavar=("D", "H", "W"),
        help="Standardized 3D segmentation grid shape (default: 96 160 160)",
    )
    parser.add_argument("--fold", type=int, default=None, help="Optional specific fold (1..n_splits) for full3d mode")
    parser.add_argument("--cpu", action="store_true", help="Force CPU execution")
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = ExperimentConfig(
        label_csv_path=args.label_csv,
        output_dir=args.output_dir,
        n_splits=args.n_splits,
        use_cuda=not args.cpu,
    )
    cfg.bn.mrmr_num_features = args.mrmr_k
    cfg.bn.pc_significance_level = args.pc_alpha
    cfg.seg.warmup_epochs = args.warmup_epochs
    cfg.seg.finetune_epochs = args.finetune_epochs
    cfg.seg.early_stopping_patience = args.patience
    cfg.seg.batch_size = args.batch_size
    cfg.seg.learning_rate = args.lr
    cfg.seg.target_volume_shape = tuple(args.volume_shape)

    framework = ThreeStageKOAFramework(cfg)

    if args.mode == "full3d":
        folds = [args.fold] if args.fold is not None else None
        framework.run_full_3d_three_stage_cv(max_subjects=args.max_subjects, folds_to_run=folds)
    else:
        framework.run_feature_and_bn_5fold_cv(
            precomputed_features_npy=args.precomputed_npy,
            extract_from_nifti_limit=args.max_subjects,
        )


if __name__ == "__main__":
    main()
