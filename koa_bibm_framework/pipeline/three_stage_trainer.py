# -*- coding: utf-8 -*-
"""
Three-Stage Delayed-Feedback Orchestrator and Leakage-Free 5-Fold Patient-Level
Cross-Validation Pipeline (Section III.B & Section IV.A-IV.C).

Stages strictly isolated within each training fold:
  - Stage 1: Supervised Warm-up 3D U-Net (L_seg = lambda1*L_Dice + lambda2*L_CE),
             early stopping on validation mDice (patience = 50 epochs).
  - Stage 2: 640-D multi-level anatomical feature extraction from warm-up masks,
             in-fold normalization, MRMR dimensionality reduction, PC-algorithm (alpha=0.01)
             BN structure learning, MLE CPT estimation, and IG(X_i; Y) estimation.
  - Stage 3: Freeze BN structure & relevance weights, project spatial importance maps
             A in [0, 1]^(D x H x W), and fine-tune 3D U-Net with CDSA gates and
             region-weighted loss (L_total = lambda1*L_Dice + lambda2*L_RWCE).
  - Test:    One-shot evaluation on held-out test fold using frozen training-fold BN,
             fixed CDSA gates, paired non-BN baseline comparison (SVM, Random Forest),
             Bootstrap 95% CIs, and paired Wilcoxon signed-rank test.
"""
import copy
import json
import os
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

from ..attention.cdsa_mapping import FeatureToVoxelMapper, compute_structure_relevance_summary
from ..bayesian.bn_staging import BayesianDependencyStagingModel
from ..config import ExperimentConfig
from ..data.dataset import (
    build_patient_stratified_folds,
    build_torch_3d_dataset_class,
    prepare_metadata_dataframe,
    split_train_val_patient_level,
)
from ..data.nifti_io import load_nifti, save_nifti
from ..data.preprocessing import preprocess_mri_and_mask, resample_volume_3d
from ..evaluation.interpretability import (
    analyze_infold_pca_anatomical_attribution,
    export_dependency_contribution_graph,
)
from ..evaluation.metrics_and_stats import (
    compute_bootstrap_ci,
    compute_segmentation_metrics,
    compute_staging_metrics,
    paired_wilcoxon_test,
)
from ..features.anatomical_extractor import (
    AnatomicalFeatureExtractor640,
    FeatureDescriptor,
    build_legacy_640_metadata,
)
from ..features.mrmr import MRMRFeatureSelector


class ThreeStageKOAFramework:
    """End-to-end orchestrator for the BIBM 2026 KOA staging framework."""

    def __init__(self, cfg: Optional[ExperimentConfig] = None):
        self.cfg = cfg or ExperimentConfig()
        os.makedirs(self.cfg.output_dir, exist_ok=True)
        self.extractor = AnatomicalFeatureExtractor640(
            glcm_levels=self.cfg.bn.glcm_levels,
            glcm_distances=self.cfg.bn.glcm_distances,
            merge_tibial_cartilage=self.cfg.bn.merge_tibial_cartilage,
        )
        self.mapper = FeatureToVoxelMapper(smooth_sigma=1.0, background_floor=0.05)

    # --------------------------------------------------------------------------
    # Stage 1 & Stage 3 PyTorch 3D U-Net Training & Mask Inference Helpers
    # --------------------------------------------------------------------------
    def _train_3d_unet_stage(
        self,
        model,
        train_df: pd.DataFrame,
        val_df: pd.DataFrame,
        max_epochs: int,
        use_feedback_prior: bool = False,
        spatial_priors: Optional[Dict[int, np.ndarray]] = None,
        default_global_prior: Optional[np.ndarray] = None,
        class_weights_np: Optional[np.ndarray] = None,
        checkpoint_path: Optional[str] = None,
    ) -> Tuple[object, float]:
        """Train TaskAware3DUNet for Stage 1 (warm-up) or Stage 3 (CDSA feedback fine-tuning)."""
        import torch
        from torch.utils.data import DataLoader
        from ..models.losses import FeedbackFineTuningLoss, WarmupSegmentationLoss

        device = torch.device("cuda" if (self.cfg.use_cuda and torch.cuda.is_available()) else "cpu")
        model = model.to(device)

        DatasetCls = build_torch_3d_dataset_class()
        train_ds = DatasetCls(
            train_df,
            target_shape=self.cfg.seg.target_volume_shape,
            merge_tibial_cartilage=self.cfg.bn.merge_tibial_cartilage,
            spatial_priors=spatial_priors if use_feedback_prior else None,
            default_global_prior=default_global_prior if use_feedback_prior else None,
        )
        val_ds = DatasetCls(
            val_df,
            target_shape=self.cfg.seg.target_volume_shape,
            merge_tibial_cartilage=self.cfg.bn.merge_tibial_cartilage,
            spatial_priors=None,  # strictly apply training-fold attention prior directly at validation time!
            default_global_prior=default_global_prior if use_feedback_prior else None,
        )

        train_loader = DataLoader(train_ds, batch_size=self.cfg.seg.batch_size, shuffle=True, num_workers=0)
        val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=0)

        optimizer = torch.optim.Adam(
            [p for p in model.parameters() if p.requires_grad],
            lr=self.cfg.seg.learning_rate * (0.5 if use_feedback_prior else 1.0),
            weight_decay=self.cfg.seg.weight_decay,
        )

        if use_feedback_prior:
            criterion = FeedbackFineTuningLoss(
                num_classes=self.cfg.seg.num_classes,
                lambda_dice=self.cfg.seg.lambda_dice,
                lambda_rwce=self.cfg.seg.lambda_ce,
                prior_gain=self.cfg.seg.rwce_prior_gain,
            )
            cls_w_tensor = (
                torch.tensor(class_weights_np.tolist(), dtype=torch.float32, device=device)
                if class_weights_np is not None else None
            )
        else:
            criterion = WarmupSegmentationLoss(
                num_classes=self.cfg.seg.num_classes,
                lambda_dice=self.cfg.seg.lambda_dice,
                lambda_ce=self.cfg.seg.lambda_ce,
            )
            cls_w_tensor = None

        best_val_dice = -1.0
        best_state = copy.deepcopy(model.state_dict())
        epochs_no_improve = 0

        for epoch in range(1, max_epochs + 1):
            model.train()
            running_loss = 0.0
            for images, masks, priors, _ in train_loader:
                images = images.to(device)
                masks = masks.to(device)
                prior_in = priors.to(device) if use_feedback_prior else None

                optimizer.zero_grad()
                logits = model(images, attention_prior=prior_in)
                if use_feedback_prior:
                    loss = criterion(logits, masks, spatial_prior=prior_in, class_weights=cls_w_tensor)
                else:
                    loss = criterion(logits, masks)
                loss.backward()
                optimizer.step()
                running_loss += float(loss.item())

            # Validation mDice check for early stopping (Section III.B & IV.A: patience = 50)
            model.eval()
            val_dices = []
            with torch.no_grad():
                for images, masks, priors, _ in val_loader:
                    images = images.to(device)
                    prior_in = priors.to(device) if use_feedback_prior else None
                    logits = model(images, attention_prior=prior_in)
                    preds = torch.argmax(logits, dim=1).cpu().tolist()
                    trues = masks.cpu().tolist()
                    m = compute_segmentation_metrics(np.array(preds[0]), np.array(trues[0]))
                    val_dices.append(m["mDice"])

            mean_val_dice = float(np.mean(val_dices)) if val_dices else 0.0
            stage_tag = "Stage3-Feedback" if use_feedback_prior else "Stage1-Warmup"
            print(
                f"  [{stage_tag}] Epoch {epoch:03d}/{max_epochs:03d} | "
                f"Loss={running_loss / max(len(train_loader), 1):.4f} | Val mDice={mean_val_dice:.2f}%"
            )

            if mean_val_dice > best_val_dice + 1e-4:
                best_val_dice = mean_val_dice
                best_state = copy.deepcopy(model.state_dict())
                epochs_no_improve = 0
                if checkpoint_path:
                    torch.save(best_state, checkpoint_path)
            else:
                epochs_no_improve += 1
                if epochs_no_improve >= self.cfg.seg.early_stopping_patience:
                    print(f"  [{stage_tag}] Early stopping triggered at epoch {epoch} (best Val mDice={best_val_dice:.2f}%)")
                    break

        model.load_state_dict(best_state)
        return model, best_val_dice

    def _predict_3d_masks_and_evaluate(
        self,
        model,
        records_df: pd.DataFrame,
        use_feedback_prior: bool = False,
        spatial_priors: Optional[Dict[int, np.ndarray]] = None,
        default_global_prior: Optional[np.ndarray] = None,
    ) -> Tuple[Dict[int, np.ndarray], Dict[str, float]]:
        """Predict 3D segmentation masks on `records_df` and compute mean mDice / mIoU."""
        import torch
        from torch.utils.data import DataLoader

        device = torch.device("cuda" if (self.cfg.use_cuda and torch.cuda.is_available()) else "cpu")
        model = model.to(device)
        model.eval()

        DatasetCls = build_torch_3d_dataset_class()
        ds = DatasetCls(
            records_df,
            target_shape=self.cfg.seg.target_volume_shape,
            merge_tibial_cartilage=self.cfg.bn.merge_tibial_cartilage,
            spatial_priors=spatial_priors if use_feedback_prior else None,
            default_global_prior=default_global_prior if use_feedback_prior else None,
        )
        loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=0)

        predicted_masks: Dict[int, np.ndarray] = {}
        seg_metric_list: List[Dict[str, float]] = []

        with torch.no_grad():
            for idx, (images, masks, priors, meta) in enumerate(loader):
                subj_id = int(meta["ID"][0])
                row = records_df.iloc[idx]
                orig_mri = load_nifti(row["mri_path"], dtype=np.float32)

                images = images.to(device)
                prior_in = priors.to(device) if use_feedback_prior else None
                logits = model(images, attention_prior=prior_in)
                pred_grid = np.array(torch.argmax(logits, dim=1)[0].cpu().tolist(), dtype=np.int32)
                true_grid = np.array(masks[0].cpu().tolist(), dtype=np.int32)

                seg_metric_list.append(compute_segmentation_metrics(pred_grid, true_grid))
                # Resample predicted mask back to original MRI resolution for physical 3D feature extraction
                pred_orig = resample_volume_3d(pred_grid, orig_mri.data.shape, is_mask=True).astype(np.int32)
                predicted_masks[subj_id] = pred_orig

        agg_seg = {}
        if seg_metric_list:
            for k in seg_metric_list[0].keys():
                agg_seg[k] = float(np.mean([m[k] for m in seg_metric_list]))
        return predicted_masks, agg_seg

    # --------------------------------------------------------------------------
    # Stage 2 In-Fold BN + MRMR + Non-BN Baselines + Spatial Prior Generation
    # --------------------------------------------------------------------------
    def _fit_stage2_in_fold(
        self,
        X_train_640: np.ndarray,
        y_train: np.ndarray,
        descriptors: Sequence[FeatureDescriptor],
        fold_dir: str,
        fold_tag: str,
    ) -> Dict[str, object]:
        """
        Execute Stage 2 strictly inside the training fold:
          normalization -> MRMR feature selection -> PC (alpha=0.01) BN structure learning
          -> MLE CPT estimation -> IG(X_i; Y) extraction -> non-BN baselines (SVM, RF).
        """
        feat_names = [d.name for d in descriptors]
        mrmr = MRMRFeatureSelector(
            n_features_to_select=self.cfg.bn.mrmr_num_features,
            min_mi_threshold=self.cfg.bn.min_mi_threshold,
            mi_bins=self.cfg.bn.mrmr_mi_bins,
        )
        X_tr_sel = mrmr.fit_transform(X_train_640, y_train, feature_names=feat_names)
        sel_descs = [descriptors[i] for i in mrmr.selected_indices_]

        bn_model = BayesianDependencyStagingModel(
            n_bins=self.cfg.bn.bn_discretize_bins,
            discretize_strategy=self.cfg.bn.bn_discretize_strategy,
            pc_significance_level=self.cfg.bn.pc_significance_level,
            pc_ci_test=self.cfg.bn.pc_ci_test,
            pc_max_cond_vars=self.cfg.bn.pc_max_cond_vars,
            mle_laplace_eps=self.cfg.bn.mle_laplace_smoothing,
            num_classes=3,
        )
        bn_model.fit(X_tr_sel, y_train, feature_names=mrmr.selected_names_)
        ig_vec = bn_model.get_feature_ig_vector()

        struct_summary_df, rwce_class_weights = compute_structure_relevance_summary(sel_descs, ig_vec)
        struct_summary_df.to_csv(os.path.join(fold_dir, f"{fold_tag}_structure_relevance.csv"), index=False)
        if mrmr.selection_table_ is not None:
            mrmr.selection_table_.to_csv(os.path.join(fold_dir, f"{fold_tag}_mrmr_selected_features.csv"), index=False)

        export_dependency_contribution_graph(
            edges=bn_model.learned_edges_,
            selected_descriptors=sel_descs,
            ig_scores=bn_model.ig_scores_,
            output_dir=fold_dir,
            prefix=fold_tag,
        )

        # Training-fold PCA variance attribution across the 4 structures (Section IV.B)
        pca_attr_df = analyze_infold_pca_anatomical_attribution(
            X_train_640=X_train_640,
            y_train=y_train,
            all_descriptors=descriptors,
            n_components=self.cfg.bn.pca_n_components,
            random_seed=self.cfg.random_seed,
        )
        pca_attr_df.to_csv(os.path.join(fold_dir, f"{fold_tag}_pca_structure_attribution.csv"), index=False)

        # Non-BN baselines trained strictly on the exact same in-fold normalized features (Table II)
        svm_clf = SVC(C=10.0, kernel="rbf", probability=True, class_weight="balanced", random_state=self.cfg.random_seed)
        svm_clf.fit(X_tr_sel, y_train)

        rf_clf = RandomForestClassifier(
            n_estimators=200, max_depth=10, class_weight="balanced", random_state=self.cfg.random_seed
        )
        rf_clf.fit(X_tr_sel, y_train)

        return {
            "mrmr": mrmr,
            "bn": bn_model,
            "selected_descriptors": sel_descs,
            "ig_weights": ig_vec,
            "struct_summary": struct_summary_df,
            "rwce_class_weights": rwce_class_weights,
            "pca_attribution": pca_attr_df,
            "svm": svm_clf,
            "rf": rf_clf,
        }

    def _project_spatial_priors_for_records(
        self,
        records_df: pd.DataFrame,
        masks_by_id: Dict[int, np.ndarray],
        selected_descriptors: Sequence[FeatureDescriptor],
        ig_weights: np.ndarray,
        save_dir: Optional[str] = None,
        max_nifti_exports: int = 3,
    ) -> Dict[int, np.ndarray]:
        """
        Project frozen Stage-2 BN feature relevance IG(X_i; Y) back into 3D voxel space
        to construct normalized spatial importance priors A in [0, 1]^(D x H x W) (Eq. 2).
        """
        priors: Dict[int, np.ndarray] = {}
        exported = 0

        for idx, (_, row) in enumerate(records_df.iterrows()):
            subj_id = int(row["ID"]) if "ID" in row else idx
            mri_vol = load_nifti(row["mri_path"], dtype=np.float32)
            _, mri_unit, _ = preprocess_mri_and_mask(
                mri=mri_vol.data,
                mask=None,
                affine=mri_vol.affine,
                target_shape=self.cfg.seg.target_volume_shape,
            )

            if subj_id in masks_by_id:
                msk_grid = resample_volume_3d(masks_by_id[subj_id], self.cfg.seg.target_volume_shape, is_mask=True)
            else:
                msk_vol = load_nifti(row["mask_path"], dtype=np.int32)
                _, _, msk_grid = preprocess_mri_and_mask(
                    mri=mri_vol.data,
                    mask=msk_vol.data,
                    affine=mri_vol.affine,
                    target_shape=self.cfg.seg.target_volume_shape,
                    merge_tibial_cartilage=self.cfg.bn.merge_tibial_cartilage,
                )

            a_map = self.mapper.compute_spatial_importance_map(
                mask=msk_grid,
                selected_descriptors=selected_descriptors,
                ig_weights=ig_weights,
                mri_unit=mri_unit,
            )
            priors[subj_id] = a_map

            if save_dir is not None and exported < max_nifti_exports:
                os.makedirs(save_dir, exist_ok=True)
                save_nifti(
                    os.path.join(save_dir, f"subject_{subj_id:03d}_cdsa_importance_map.nii.gz"),
                    a_map,
                    spacing_mm=self.cfg.seg.target_spacing_mm,
                )
                exported += 1

        return priors

    # --------------------------------------------------------------------------
    # Mode 1: Complete End-to-End 3D Segmentation + BN + CDSA 5-Fold Pipeline
    # --------------------------------------------------------------------------
    def run_full_3d_three_stage_cv(
        self,
        max_subjects: Optional[int] = None,
        folds_to_run: Optional[Sequence[int]] = None,
    ) -> Dict[str, object]:
        """
        Execute the complete Three-Stage Delayed-Feedback pipeline (Stage 1 3D U-Net Warm-up ->
        Stage 2 In-fold 640-D Extraction + MRMR + PC/MLE/MAP BN -> Stage 3 CDSA Feedback Fine-Tuning
        -> Leakage-Free One-Shot Test Evaluation) across stratified 5-fold patient-level CV.
        """
        from ..models.task_aware_unet3d import TaskAware3DUNet

        df = prepare_metadata_dataframe(self.cfg.label_csv_path)
        if max_subjects is not None and max_subjects < len(df):
            # Stratified subset for quick smoke/dev verification
            df = (
                df.groupby("KOA_stage", group_keys=False)
                .apply(lambda g: g.head(max(3, int(round(max_subjects * len(g) / len(df))))))
                .reset_index(drop=True)
            )

        folds = build_patient_stratified_folds(df, n_splits=self.cfg.n_splits, random_seed=self.cfg.random_seed)

        oof_records = []
        fold_summaries = []

        for fold_idx, (train_idx, test_idx) in enumerate(folds, start=1):
            if folds_to_run is not None and fold_idx not in folds_to_run:
                continue

            print("=" * 78)
            print(f"[Three-Stage 3D Pipeline] Fold {fold_idx}/{self.cfg.n_splits} "
                  f"(Train={len(train_idx)}, Test={len(test_idx)})")
            print("=" * 78)

            fold_dir = os.path.join(self.cfg.output_dir, f"fold_{fold_idx}")
            os.makedirs(fold_dir, exist_ok=True)

            df_train_fold = df.iloc[train_idx].reset_index(drop=True)
            df_test_fold = df.iloc[test_idx].reset_index(drop=True)
            tr_sub_idx, val_sub_idx = split_train_val_patient_level(
                df_train_fold,
                val_fraction=self.cfg.seg.val_fraction_within_train_fold,
                random_seed=self.cfg.random_seed + fold_idx,
            )
            df_tr_sub = df_train_fold.iloc[tr_sub_idx].reset_index(drop=True)
            df_val_sub = df_train_fold.iloc[val_sub_idx].reset_index(drop=True)

            # ---- STAGE 1: Supervised Warm-up 3D U-Net (no CDSA feedback) ----
            unet = TaskAware3DUNet(
                in_channels=self.cfg.seg.in_channels,
                num_classes=self.cfg.seg.num_classes,
                base_channels=self.cfg.seg.base_channels,
                channel_multipliers=self.cfg.seg.channel_multipliers,
                attention_heads=self.cfg.seg.attention_heads,
                attention_max_tokens=self.cfg.seg.attention_max_tokens,
            )
            s1_ckpt = os.path.join(fold_dir, "stage1_warmup_best.pt")
            unet, _ = self._train_3d_unet_stage(
                model=unet,
                train_df=df_tr_sub,
                val_df=df_val_sub,
                max_epochs=self.cfg.seg.warmup_epochs,
                use_feedback_prior=False,
                checkpoint_path=s1_ckpt,
            )

            warmup_tr_sub_masks, _ = self._predict_3d_masks_and_evaluate(unet, df_tr_sub, use_feedback_prior=False)
            warmup_test_masks, warmup_test_seg = self._predict_3d_masks_and_evaluate(unet, df_test_fold, use_feedback_prior=False)

            # ---- STAGE 2: Strict Pure-Training-Subfold Feature Extraction, MRMR & BN Learning ----
            # Section IV.A: "No validation or test samples were used for normalization,
            # feature selection, BN learning, or relevance estimation."
            train_feat_df = self.extractor.extract_dataset_from_dataframe(
                df_tr_sub, predicted_masks=warmup_tr_sub_masks, verbose=True
            )
            X_tr_640 = train_feat_df.drop(columns=["ID"]).to_numpy(dtype=np.float64)
            y_tr = df_tr_sub["KOA_stage"].to_numpy(dtype=np.int32)

            stage2_bundle = self._fit_stage2_in_fold(
                X_train_640=X_tr_640,
                y_train=y_tr,
                descriptors=self.extractor.descriptors,
                fold_dir=fold_dir,
                fold_tag=f"fold{fold_idx}",
            )

            # Ablation 1 (3D U-Net Baseline without BN or feedback) & Ablation 2 (+BN without feedback)
            test_warmup_feat_df = self.extractor.extract_dataset_from_dataframe(
                df_test_fold, predicted_masks=warmup_test_masks, verbose=False
            )
            X_te_warmup_sel = stage2_bundle["mrmr"].transform(test_warmup_feat_df.drop(columns=["ID"]).to_numpy())
            y_te = df_test_fold["KOA_stage"].to_numpy(dtype=np.int32)
            ablation_baseline_preds = stage2_bundle["svm"].predict(X_te_warmup_sel)
            ablation_baseline_probs = stage2_bundle["svm"].predict_proba(X_te_warmup_sel)
            ablation_bn_only_preds = stage2_bundle["bn"].predict(X_te_warmup_sel)
            ablation_bn_only_probs = stage2_bundle["bn"].predict_proba(X_te_warmup_sel)

            # ---- STAGE 3: Frozen-BN Spatial Prior Projection & CDSA Feedback Fine-Tuning ----
            train_priors = self._project_spatial_priors_for_records(
                records_df=df_tr_sub,
                masks_by_id=warmup_tr_sub_masks,
                selected_descriptors=stage2_bundle["selected_descriptors"],
                ig_weights=stage2_bundle["ig_weights"],
                save_dir=os.path.join(fold_dir, "spatial_priors"),
            )
            # Compute consolidated training-fold spatial attention prior in [0, 1] so validation & test
            # apply training-fold attention priors directly in a SINGLE forward pass (Section III.B & IV.C)!
            stacked_priors = np.stack(list(train_priors.values()), axis=0)
            mean_train_prior = np.mean(stacked_priors, axis=0)
            p_min, p_max = float(mean_train_prior.min()), float(mean_train_prior.max())
            training_fold_direct_prior = (
                (mean_train_prior - p_min) / max(p_max - p_min, 1e-8)
                if p_max > p_min + 1e-8 else mean_train_prior
            ).astype(np.float32)

            unet.set_feedback_finetune_mode(freeze_early_encoder=False)
            s3_ckpt = os.path.join(fold_dir, "stage3_cdsa_finetuned_best.pt")
            unet, _ = self._train_3d_unet_stage(
                model=unet,
                train_df=df_tr_sub,
                val_df=df_val_sub,
                max_epochs=self.cfg.seg.finetune_epochs,
                use_feedback_prior=True,
                spatial_priors=train_priors,
                default_global_prior=training_fold_direct_prior,
                class_weights_np=stage2_bundle["rwce_class_weights"],
                checkpoint_path=s3_ckpt,
            )

            # ---- TEST INFERENCE (Single-Pass Fixed CDSA Gates + Feature Extraction + Frozen BN MAP) ----
            refined_test_masks, refined_test_seg = self._predict_3d_masks_and_evaluate(
                unet,
                df_test_fold,
                use_feedback_prior=True,
                spatial_priors=None,
                default_global_prior=training_fold_direct_prior,
            )
            test_refined_feat_df = self.extractor.extract_dataset_from_dataframe(
                df_test_fold, predicted_masks=refined_test_masks, verbose=False
            )
            X_te_sel = stage2_bundle["mrmr"].transform(test_refined_feat_df.drop(columns=["ID"]).to_numpy())

            bn_preds = stage2_bundle["bn"].predict(X_te_sel)
            bn_probs = stage2_bundle["bn"].predict_proba(X_te_sel)
            svm_preds = stage2_bundle["svm"].predict(X_te_sel)
            svm_probs = stage2_bundle["svm"].predict_proba(X_te_sel)
            rf_preds = stage2_bundle["rf"].predict(X_te_sel)
            rf_probs = stage2_bundle["rf"].predict_proba(X_te_sel)

            m_full = compute_staging_metrics(y_te, bn_preds, bn_probs)
            m_bn_only = compute_staging_metrics(y_te, ablation_bn_only_preds, ablation_bn_only_probs)
            m_base_only = compute_staging_metrics(y_te, ablation_baseline_preds, ablation_baseline_probs)
            m_svm = compute_staging_metrics(y_te, svm_preds, svm_probs)
            m_rf = compute_staging_metrics(y_te, rf_preds, rf_probs)

            fold_summaries.append({
                "fold": fold_idx,
                "warmup_test_mDice": warmup_test_seg.get("mDice", 0.0),
                "warmup_test_mIoU": warmup_test_seg.get("mIoU", 0.0),
                "refined_test_mDice": refined_test_seg.get("mDice", 0.0),
                "refined_test_mIoU": refined_test_seg.get("mIoU", 0.0),
                "ablation_1_unet_baseline_acc": m_base_only["accuracy"],
                "ablation_1_unet_baseline_f1": m_base_only["macro_f1"],
                "ablation_2_unet_plus_bn_acc": m_bn_only["accuracy"],
                "ablation_2_unet_plus_bn_f1": m_bn_only["macro_f1"],
                "full_acc": m_full["accuracy"],
                "full_f1": m_full["macro_f1"],
                "full_auc": m_full["auc"],
                "full_qwk": m_full["qwk"],
                "svm_acc": m_svm["accuracy"],
                "svm_f1": m_svm["macro_f1"],
                "rf_acc": m_rf["accuracy"],
                "rf_f1": m_rf["macro_f1"],
            })

            for i in range(len(y_te)):
                oof_records.append({
                    "fold": fold_idx,
                    "ID": int(df_test_fold.iloc[i]["ID"]),
                    "patient_id": int(df_test_fold.iloc[i]["patient_id"]),
                    "y_true": int(y_te[i]),
                    "bn_pred": int(bn_preds[i]),
                    "bn_p0": float(bn_probs[i, 0]),
                    "bn_p1": float(bn_probs[i, 1]),
                    "bn_p2": float(bn_probs[i, 2]),
                    "svm_pred": int(svm_preds[i]),
                    "rf_pred": int(rf_preds[i]),
                })

        return self._finalize_cv_report(fold_summaries, oof_records, mode_tag="full_3d_three_stage")

    # --------------------------------------------------------------------------
    # Mode 2: Leakage-Free 5-Fold Stage-2 BN + CDSA Prior Synthesis Pipeline
    # --------------------------------------------------------------------------
    def run_feature_and_bn_5fold_cv(
        self,
        precomputed_features_npy: Optional[str] = None,
        extract_from_nifti_limit: Optional[int] = None,
        export_sample_cdsa_maps: bool = True,
    ) -> Dict[str, object]:
        """
        Run strictly leakage-free stratified 5-fold patient-level CV for the feature selection,
        Bayesian dependency network (PC + MLE + MAP), non-BN baselines (SVM, RF), PCA anatomical
        variance attribution, CDSA 3D spatial importance map projection, Bootstrap 95% CIs, and
        paired Wilcoxon signed-rank test.
        """
        df = prepare_metadata_dataframe(self.cfg.label_csv_path)

        if precomputed_features_npy is not None and os.path.exists(precomputed_features_npy):
            raw_mat = np.load(precomputed_features_npy)
            if raw_mat.shape[0] != len(df) or raw_mat.shape[1] != 640:
                raise ValueError(
                    f"Precomputed feature matrix shape {raw_mat.shape} does not match "
                    f"({len(df)}, 640) from {self.cfg.label_csv_path}"
                )
            descriptors = build_legacy_640_metadata()
            X_all = raw_mat.astype(np.float64)
        else:
            if extract_from_nifti_limit is not None and extract_from_nifti_limit < len(df):
                df = (
                    df.groupby("KOA_stage", group_keys=False)
                    .apply(lambda g: g.head(max(5, int(round(extract_from_nifti_limit * len(g) / len(df))))))
                    .reset_index(drop=True)
                )
            feat_df = self.extractor.extract_dataset_from_dataframe(df, verbose=True)
            cache_csv = os.path.join(self.cfg.output_dir, "extracted_640_anatomical_features.csv")
            feat_df.to_csv(cache_csv, index=False)
            descriptors = self.extractor.descriptors
            X_all = feat_df.drop(columns=["ID"]).to_numpy(dtype=np.float64)

        y_all = df["KOA_stage"].to_numpy(dtype=np.int32)
        folds = build_patient_stratified_folds(df, n_splits=self.cfg.n_splits, random_seed=self.cfg.random_seed)

        oof_records = []
        fold_summaries = []

        for fold_idx, (train_idx, test_idx) in enumerate(folds, start=1):
            fold_dir = os.path.join(self.cfg.output_dir, f"fold_{fold_idx}")
            os.makedirs(fold_dir, exist_ok=True)

            X_tr, y_tr = X_all[train_idx], y_all[train_idx]
            X_te, y_te = X_all[test_idx], y_all[test_idx]
            df_test_fold = df.iloc[test_idx].reset_index(drop=True)

            bundle = self._fit_stage2_in_fold(
                X_train_640=X_tr,
                y_train=y_tr,
                descriptors=descriptors,
                fold_dir=fold_dir,
                fold_tag=f"fold{fold_idx}",
            )

            if export_sample_cdsa_maps and fold_idx == 1:
                self._project_spatial_priors_for_records(
                    records_df=df_test_fold.head(2),
                    masks_by_id={},
                    selected_descriptors=bundle["selected_descriptors"],
                    ig_weights=bundle["ig_weights"],
                    save_dir=os.path.join(fold_dir, "spatial_priors"),
                    max_nifti_exports=2,
                )

            X_te_sel = bundle["mrmr"].transform(X_te)
            bn_preds = bundle["bn"].predict(X_te_sel)
            bn_probs = bundle["bn"].predict_proba(X_te_sel)

            svm_preds = bundle["svm"].predict(X_te_sel)
            svm_probs = bundle["svm"].predict_proba(X_te_sel)
            rf_preds = bundle["rf"].predict(X_te_sel)
            rf_probs = bundle["rf"].predict_proba(X_te_sel)

            m_bn = compute_staging_metrics(y_te, bn_preds, bn_probs)
            m_svm = compute_staging_metrics(y_te, svm_preds, svm_probs)
            m_rf = compute_staging_metrics(y_te, rf_preds, rf_probs)

            print(
                f"[Fold {fold_idx}/{self.cfg.n_splits}] "
                f"BN Acc={m_bn['accuracy']:.3f} F1={m_bn['macro_f1']:.3f} AUC={m_bn['auc']:.3f} QWK={m_bn['qwk']:.3f} | "
                f"SVM F1={m_svm['macro_f1']:.3f} | RF F1={m_rf['macro_f1']:.3f}"
            )

            fold_summaries.append({
                "fold": fold_idx,
                "full_acc": m_bn["accuracy"],
                "full_f1": m_bn["macro_f1"],
                "full_auc": m_bn["auc"],
                "full_qwk": m_bn["qwk"],
                "svm_acc": m_svm["accuracy"],
                "svm_f1": m_svm["macro_f1"],
                "svm_auc": m_svm["auc"],
                "rf_acc": m_rf["accuracy"],
                "rf_f1": m_rf["macro_f1"],
                "rf_auc": m_rf["auc"],
            })

            for i in range(len(y_te)):
                oof_records.append({
                    "fold": fold_idx,
                    "ID": int(df_test_fold.iloc[i]["ID"]),
                    "patient_id": int(df_test_fold.iloc[i]["patient_id"]),
                    "y_true": int(y_te[i]),
                    "bn_pred": int(bn_preds[i]),
                    "bn_p0": float(bn_probs[i, 0]),
                    "bn_p1": float(bn_probs[i, 1]),
                    "bn_p2": float(bn_probs[i, 2]),
                    "svm_pred": int(svm_preds[i]),
                    "svm_p0": float(svm_probs[i, 0]),
                    "svm_p1": float(svm_probs[i, 1]),
                    "svm_p2": float(svm_probs[i, 2]),
                    "rf_pred": int(rf_preds[i]),
                    "rf_p0": float(rf_probs[i, 0]),
                    "rf_p1": float(rf_probs[i, 1]),
                    "rf_p2": float(rf_probs[i, 2]),
                })

        return self._finalize_cv_report(fold_summaries, oof_records, mode_tag="stage2_bn_5fold")

    def _finalize_cv_report(
        self,
        fold_summaries: List[Dict[str, float]],
        oof_records: List[Dict[str, object]],
        mode_tag: str,
    ) -> Dict[str, object]:
        fold_df = pd.DataFrame(fold_summaries)
        oof_df = pd.DataFrame(oof_records)

        fold_csv = os.path.join(self.cfg.output_dir, f"{mode_tag}_fold_metrics.csv")
        oof_csv = os.path.join(self.cfg.output_dir, f"{mode_tag}_oof_predictions.csv")
        fold_df.to_csv(fold_csv, index=False)
        oof_df.to_csv(oof_csv, index=False)

        y_true = oof_df["y_true"].to_numpy(dtype=np.int32)
        bn_pred = oof_df["bn_pred"].to_numpy(dtype=np.int32)
        bn_prob = oof_df[["bn_p0", "bn_p1", "bn_p2"]].to_numpy(dtype=np.float64)

        overall_bn = compute_staging_metrics(y_true, bn_pred, bn_prob)
        boot_ci = compute_bootstrap_ci(
            y_true, bn_pred, bn_prob,
            n_iterations=self.cfg.bootstrap_iterations,
            random_seed=self.cfg.random_seed,
        )

        # Paired Wilcoxon test against strongest non-BN baseline across folds
        mean_svm_f1 = float(fold_df["svm_f1"].mean()) if "svm_f1" in fold_df else 0.0
        mean_rf_f1 = float(fold_df["rf_f1"].mean()) if "rf_f1" in fold_df else 0.0
        strongest_baseline_name = "SVM" if mean_svm_f1 >= mean_rf_f1 else "RandomForest"
        base_col = "svm_f1" if strongest_baseline_name == "SVM" else "rf_f1"
        wilcoxon_res = paired_wilcoxon_test(fold_df["full_f1"].to_numpy(), fold_df[base_col].to_numpy())

        report = {
            "mode": mode_tag,
            "n_samples_evaluated": int(len(oof_df)),
            "n_folds_evaluated": int(len(fold_df)),
            "overall_bn_metrics": overall_bn,
            "bootstrap_95_ci": {k: [round(v[0], 4), round(v[1], 4)] for k, v in boot_ci.items()},
            "strongest_non_bn_baseline": strongest_baseline_name,
            "paired_wilcoxon_vs_strongest_non_bn": wilcoxon_res,
            "fold_csv": fold_csv,
            "oof_csv": oof_csv,
        }
        report_json = os.path.join(self.cfg.output_dir, f"{mode_tag}_summary_report.json")
        with open(report_json, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)

        print("\n" + "=" * 78)
        print(f"[{mode_tag}] 5-Fold Cross-Validation Summary:")
        print(f"  Accuracy : {overall_bn['accuracy'] * 100:.2f}% (95% CI: {boot_ci['accuracy'][0]*100:.2f}% - {boot_ci['accuracy'][1]*100:.2f}%)")
        print(f"  Macro-F1 : {overall_bn['macro_f1']:.4f} (95% CI: {boot_ci['macro_f1'][0]:.4f} - {boot_ci['macro_f1'][1]:.4f})")
        print(f"  AUC      : {overall_bn['auc']:.4f} (95% CI: {boot_ci['auc'][0]:.4f} - {boot_ci['auc'][1]:.4f})")
        print(f"  QWK      : {overall_bn['qwk']:.4f} (95% CI: {boot_ci['qwk'][0]:.4f} - {boot_ci['qwk'][1]:.4f})")
        print(f"  Stage F1 : early-to-mild={overall_bn['f1_early_to_mild']:.3f}, "
              f"moderate={overall_bn['f1_moderate']:.3f}, severe={overall_bn['f1_severe']:.3f}")
        print(f"  Wilcoxon vs {strongest_baseline_name}: stat={wilcoxon_res['statistic']}, p={wilcoxon_res['p_value']:.4f}")
        print(f"  Saved summary JSON -> {report_json}")
        print("=" * 78)
        return report
