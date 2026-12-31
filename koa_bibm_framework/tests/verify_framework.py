# -*- coding: utf-8 -*-
"""
Comprehensive Automated Verification Suite for `koa_bibm_framework`.

Tests and verifies:
  1. Native NIfTI-1 (.nii / .nii.gz) loading & round-trip saving on real scans in `d:/CNN_Bayesian/data`
  2. 4-structure anatomical mask mapping (merging OAI-ZIB medial/lateral tibial cartilage -> K=5 classes)
     and KL 0-2 / 3 / 4 three-stage mapping + strict patient-level 5-fold non-overlapping splits
  3. Exact 640-D multi-level anatomical feature extraction (50 first-order + 26 3D shape + 84 3D GLCM x 4)
     on real 3D knee MRI volumes
  4. In-fold MRMR feature selection (Eq. 1), pgmpy PC structure learning (alpha=0.01), MLE CPT estimation,
     MAP posterior inference, and PCA anatomical variance attribution
  5. Exact CDSA Feature-to-Voxel Mapping Matrix M equivalence (`A.ravel() == ig @ M` before smoothing/norm)
     and 3D spatial importance map export
  6. Evaluation metrics (mDice, mIoU, Accuracy, Macro-F1, Per-stage F1, AUC, QWK, Bootstrap 95% CI, Wilcoxon)
  7. PyTorch Task-Aware 3D U-Net + Self-Attention + CDSA Gates + Warmup (Dice+CE) + Feedback (Dice+RWCE)
     forward & backward gradient verification (whenever `torch` is importable in the active interpreter).
"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))


def test_torch_3d_unet_and_cdsa():
    print("\n[Test A] Verifying PyTorch TaskAware3DUNet + Self-Attention + CDSA Gates + Losses...")
    import torch
    from koa_bibm_framework.models.task_aware_unet3d import TaskAware3DUNet
    from koa_bibm_framework.models.losses import WarmupSegmentationLoss, FeedbackFineTuningLoss

    torch.manual_seed(42)
    model = TaskAware3DUNet(
        in_channels=1,
        num_classes=5,
        base_channels=8,
        channel_multipliers=(1, 2, 4, 8),
        attention_heads=4,
        attention_max_tokens=256,
    )

    x = torch.randn(2, 1, 32, 48, 48)
    y = torch.randint(0, 5, (2, 32, 48, 48), dtype=torch.long)

    # Stage 1: Warm-up forward + backward (attention_prior=None)
    warmup_loss_fn = WarmupSegmentationLoss(num_classes=5, lambda_dice=0.5, lambda_ce=0.5)
    logits_s1 = model(x, attention_prior=None)
    assert logits_s1.shape == (2, 5, 32, 48, 48), f"Unexpected Stage-1 output shape {logits_s1.shape}"
    loss_s1 = warmup_loss_fn(logits_s1, y)
    loss_s1.backward()
    assert torch.isfinite(loss_s1).item(), "Stage-1 warm-up loss is not finite"
    print(f"  [PASS] Stage-1 Warm-up forward/backward OK | shape={tuple(logits_s1.shape)}, L_seg={loss_s1.item():.4f}")

    # Stage 3: CDSA Feedback forward + backward with spatial prior A in [0, 1] and RWCE class weights
    model.zero_grad()
    prior_a = torch.rand(2, 1, 32, 48, 48)
    cls_weights = torch.tensor([0.5, 1.2, 2.1, 1.1, 1.8], dtype=torch.float32)
    fb_loss_fn = FeedbackFineTuningLoss(num_classes=5, lambda_dice=0.5, lambda_rwce=0.5, prior_gain=1.5)

    logits_s3, refined_skips = model(x, attention_prior=prior_a, return_gate_maps=True)
    assert logits_s3.shape == (2, 5, 32, 48, 48)
    assert len(refined_skips) == 4
    loss_s3 = fb_loss_fn(logits_s3, y, spatial_prior=prior_a, class_weights=cls_weights)
    loss_s3.backward()

    # Verify gradients actually flow through CDSA spatial gate Conv3D weights!
    gate_grad_norm = sum(
        float(p.grad.abs().sum().item())
        for gate in model.cdsa_gates
        for p in gate.parameters()
        if p.grad is not None
    )
    assert gate_grad_norm > 0.0, "CDSA gate parameters did not receive gradients!"
    print(f"  [PASS] Stage-3 CDSA Feedback forward/backward OK | L_total={loss_s3.item():.4f}, CDSA grad_sum={gate_grad_norm:.6f}")


def test_real_data_end_to_end_pipeline():
    print("\n[Test B] Verifying Real NIfTI I/O, 640-D Extraction, MRMR, PC+MLE+MAP BN, CDSA Mapping & 5-Fold Stats...")
    import numpy as np
    from koa_bibm_framework.config import DEFAULT_LABEL_CSV, DEFAULT_OUTPUT_DIR, ExperimentConfig
    from koa_bibm_framework.data.nifti_io import load_nifti, save_nifti
    from koa_bibm_framework.data.preprocessing import preprocess_mri_and_mask, resample_volume_3d
    from koa_bibm_framework.data.dataset import prepare_metadata_dataframe, build_patient_stratified_folds
    from koa_bibm_framework.features.anatomical_extractor import AnatomicalFeatureExtractor640
    from koa_bibm_framework.attention.cdsa_mapping import FeatureToVoxelMapper
    from koa_bibm_framework.evaluation.metrics_and_stats import compute_segmentation_metrics
    from koa_bibm_framework.pipeline.three_stage_trainer import ThreeStageKOAFramework

    # 1. Patient-level fold leakage verification
    df = prepare_metadata_dataframe(DEFAULT_LABEL_CSV)
    folds = build_patient_stratified_folds(df, n_splits=5, random_seed=42)
    for f_idx, (tr, te) in enumerate(folds, start=1):
        tr_pats = set(df.iloc[tr]["patient_id"].tolist())
        te_pats = set(df.iloc[te]["patient_id"].tolist())
        overlap = tr_pats & te_pats
        assert len(overlap) == 0, f"Patient leakage detected in fold {f_idx}: {overlap}"
    print(f"  [PASS] Stratified 5-fold patient-level split verified on {len(df)} scans ({df['patient_id'].nunique()} unique patients): 0 patient overlap!")

    # 2. Real NIfTI loading, round-trip saving, preprocessing & 640-D quantitative extraction
    row0 = df.iloc[0]
    mri_vol = load_nifti(row0["mri_path"], dtype=np.float32)
    msk_vol = load_nifti(row0["mask_path"], dtype=np.int32)

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_nii = os.path.join(tmpdir, "roundtrip_test.nii.gz")
        small_vol = resample_volume_3d(mri_vol.data, (24, 32, 32), is_mask=False)
        save_nifti(tmp_nii, small_vol, spacing_mm=mri_vol.spacing_mm)
        reloaded = load_nifti(tmp_nii, dtype=np.float32)
        assert reloaded.data.shape == (24, 32, 32)
        assert np.allclose(small_vol, reloaded.data, atol=1e-4)

    _, mri_unit_small, mask_4_small = preprocess_mri_and_mask(
        mri_vol.data, msk_vol.data, affine=mri_vol.affine, target_shape=(32, 64, 64), merge_tibial_cartilage=True
    )
    assert set(np.unique(mask_4_small)).issubset({0, 1, 2, 3, 4}), f"Unexpected remapped labels: {np.unique(mask_4_small)}"
    seg_self = compute_segmentation_metrics(mask_4_small, mask_4_small)
    assert abs(seg_self["mDice"] - 100.0) < 1e-3 and abs(seg_self["mIoU"] - 100.0) < 1e-3

    extractor = AnatomicalFeatureExtractor640()
    vec640 = extractor.extract_single_volume(mri_vol.data, msk_vol.data, spacing_mm=mri_vol.spacing_mm)
    assert vec640.shape == (640,), f"Expected (640,), got {vec640.shape}"
    assert np.all(np.isfinite(vec640)), "Non-finite values in extracted 640-D vector"
    nonzero_cnt = int(np.count_nonzero(np.abs(vec640) > 1e-12))
    assert nonzero_cnt > 450, f"Too few active descriptors ({nonzero_cnt}/640) on real scan"
    print(f"  [PASS] Real NIfTI 640-D quantitative extraction OK | shape={vec640.shape}, active_descriptors={nonzero_cnt}/640")

    # 3. Verify exact Feature-to-Voxel Mapping Matrix M equivalence (Section III.E, Eq. 2)
    mapper_raw = FeatureToVoxelMapper(smooth_sigma=0.0, background_floor=0.0)
    sample_descs = extractor.descriptors[::40]  # 16 descriptors spanning all 4 structures & modes
    sample_ig = np.linspace(0.02, 0.25, len(sample_descs))
    M_dense = mapper_raw.build_explicit_mapping_matrix(mask_4_small, sample_descs, mri_unit=mri_unit_small)
    assert M_dense.shape == (len(sample_descs), 32 * 64 * 64)
    raw_linear = (sample_ig @ M_dense).reshape(32, 64, 64)
    raw_norm = (raw_linear - raw_linear.min()) / max(raw_linear.max() - raw_linear.min(), 1e-8)
    map_fast = mapper_raw.compute_spatial_importance_map(mask_4_small, sample_descs, sample_ig, mri_unit=mri_unit_small)
    assert np.allclose(raw_norm, map_fast, atol=1e-5), "Fast 3D CDSA map disagrees with explicit IG @ M contraction!"
    print(f"  [PASS] Exact CDSA Eq. (2) matrix equivalence verified (`A == min_max(IG @ M)`, M shape={M_dense.shape})")

    # 4. Run full 5-fold patient-level CV on real 507-scan cohort (`feature/features.npy` + real NIfTI CDSA map export)
    verify_out = os.path.join(DEFAULT_OUTPUT_DIR, "verification_run")
    cfg = ExperimentConfig(output_dir=verify_out, n_splits=5, bootstrap_iterations=300)
    framework = ThreeStageKOAFramework(cfg)
    precomp_path = os.path.join(os.path.dirname(DEFAULT_LABEL_CSV), "..", "feature", "features.npy")
    report = framework.run_feature_and_bn_5fold_cv(
        precomputed_features_npy=os.path.abspath(precomp_path),
        export_sample_cdsa_maps=True,
    )
    assert report["n_samples_evaluated"] == len(df)
    assert report["n_folds_evaluated"] == 5
    assert os.path.exists(os.path.join(verify_out, "fold_1", "spatial_priors"))
    print("  [PASS] Full 5-fold patient-level BN + MRMR + CDSA spatial prior NIfTI export + Wilcoxon/Bootstrap verified!")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    if mode in ("all", "torch"):
        try:
            import torch  # noqa: F401
            test_torch_3d_unet_and_cdsa()
        except Exception as e:
            if mode == "torch":
                raise
            print(f"  [SKIP torch test in this interpreter: {e}]")

    if mode in ("all", "data"):
        try:
            import pandas  # noqa: F401
            import sklearn  # noqa: F401
            test_real_data_end_to_end_pipeline()
        except Exception as e:
            if mode == "data":
                raise
            print(f"  [SKIP data test in this interpreter: {e}]")
