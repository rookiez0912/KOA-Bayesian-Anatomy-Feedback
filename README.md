# KOA-Bayesian-Anatomy-Feedback

Official PyTorch & `pgmpy` implementation of the **IEEE BIBM 2026** paper:

> **Bayesian Dependency-Guided Anatomy Feedback Framework for Interpretable Knee Osteoarthritis Staging**  
> *2026 IEEE International Conference on Bioinformatics and Biomedicine (BIBM)*

---

## Overview

To address the limited interpretability of "black-box" deep models in 3D knee MRI staging, this repository implements a **Bayesian dependency-guided anatomy feedback framework** coupling three components via a **three-stage delayed-feedback strategy**:

1. **Task-Aware 3D Semantic Segmentation (`koa_bibm_framework/models/`)**:  
   A 3D U-Net enhanced with volumetric self-attention in the bottleneck and decoder stages to delineate four KOA-related anatomical structures (**femur, femoral cartilage, tibia, and tibial cartilage**; $K=5$ classes including background).
2. **Bayesian Dependency Quantification (`koa_bibm_framework/features/`, `koa_bibm_framework/bayesian/`)**:  
   Extracts **640** anatomically grouped quantitative descriptors ($4 \times 160$: first-order intensity statistics, 3D physical shape/thickness descriptors, and 3D multi-offset GLCM texture measures), applies in-fold **MRMR** dimensionality reduction, learns conditional dependency DAGs via the **Peter-Clark (PC)** algorithm ($\alpha=0.01$), estimates CPTs by **Maximum Likelihood Estimation (MLE)**, and performs **Maximum A Posteriori (MAP)** staging across three ordinal severity categories (`early-to-mild`: KL 0–2, `moderate`: KL 3, `severe`: KL 4).
3. **Dependency-Guided Structural Attention — CDSA (`koa_bibm_framework/attention/`)**:  
   Projects BN feature information gain $\mathrm{IG}(X_i; Y)$ back to 3D voxel space through a feature-to-region mapping matrix $\mathbf{M} \in \mathbb{R}^{d \times V}$ to synthesize volume-normalized spatial importance priors $\mathbf{A} \in [0, 1]^{D \times H \times W}$, modulating 3D U-Net skip connections via $\mathbf{F}'_l = \sigma(\mathrm{Conv3D}(\mathbf{A})) \odot \mathbf{F}_l$ with region-weighted cross-entropy ($\mathcal{L}_{\mathrm{Dice}} + \mathcal{L}_{\mathrm{RWCE}}$).

All normalization, MRMR feature selection, discretization, BN structure/parameter learning, and relevance estimation are strictly isolated inside the pure training sub-fold under **stratified five-fold patient-level cross-validation** (`StratifiedGroupKFold`).

---

## Repository Structure

```text
KOA-Bayesian-Anatomy-Feedback/
├── README.md
├── requirements.txt
├── .gitignore
└── koa_bibm_framework/
    ├── config.py                      # Hyperparameters, anatomical label mapping & KL staging rules
    ├── data/
    │   ├── nifti_io.py                # NIfTI-1 (.nii / .nii.gz) reader & writer (nibabel + stdlib fallback)
    │   ├── preprocessing.py           # Canonical orientation, 3D resampling & intensity standardization
    │   └── dataset.py                 # Patient-level 5-fold splitter & 3D MRI + CDSA prior Dataset
    ├── models/
    │   ├── attention.py               # 3D Volumetric Self-Attention & CDSA Spatial Attention Gate
    │   ├── task_aware_unet3d.py       # Task-Aware 3D U-Net backbone
    │   └── losses.py                  # Multi-class Soft Dice, L_seg (Dice+CE) & L_total (Dice+RWCE)
    ├── features/
    │   ├── anatomical_extractor.py    # 4 structures x 160 descriptors = 640-D quantitative extractor
    │   └── mrmr.py                    # In-fold low-MI filter & exact MRMR feature selector
    ├── bayesian/
    │   └── bn_staging.py              # pgmpy PC structure learning (alpha=0.01), MLE CPTs & MAP inference
    ├── attention/
    │   └── cdsa_mapping.py            # IG(X_i; Y) + Feature-to-Voxel Mapping Matrix M -> Spatial Map A
    ├── evaluation/
    │   ├── metrics_and_stats.py       # mDice, mIoU, Acc, Macro-F1, AUC, QWK, Bootstrap 95% CI, Wilcoxon
    │   └── interpretability.py        # BN dependency contribution graph & in-fold PCA structure attribution
    ├── pipeline/
    │   └── three_stage_trainer.py     # Three-Stage Delayed-Feedback 5-Fold CV orchestrator & ablations
    ├── run_extract_640_features.py    # CLI: batch 640-D anatomical feature extraction from 3D NIfTI
    ├── run_three_stage_pipeline.py    # CLI: full 3D 3-stage training & 5-fold BN evaluation
    └── tests/
        └── verify_framework.py        # Automated unit & mathematical equivalence verification suite
```

---

## Installation

```bash
pip install -r requirements.txt
```

---

## Data Preparation

Prepare a metadata CSV (default `csv/labels_with_id.csv`) with columns:

| Column | Description |
| :--- | :--- |
| `ID` | Unique scan identifier |
| `patient_id` | Patient identifier (used for patient-level stratified 5-fold splitting) |
| `mri_path` | Path to 3D knee MRI NIfTI volume (`.nii` or `.nii.gz`) |
| `mask_path` | Path to 3D anatomical segmentation mask (`1`: femur, `2`: femoral cartilage, `3`: tibia, `4/5`: tibial cartilage) |
| `KOA_grade` | Kellgren-Lawrence (KL) grade in `{0, 1, 2, 3, 4}` |

---

## Usage

### 1. Run Unit & Mathematical Verification
```bash
python koa_bibm_framework/tests/verify_framework.py torch
```

### 2. Batch Extract 640-D Quantitative Anatomical Descriptors
```bash
python koa_bibm_framework/run_extract_640_features.py \
    --label_csv csv/labels_with_id.csv \
    --output_dir output/features_640
```

### 3. Run Full Three-Stage 3D Segmentation + BN + CDSA Feedback 5-Fold Pipeline
```bash
python koa_bibm_framework/run_three_stage_pipeline.py \
    --mode full3d \
    --label_csv csv/labels_with_id.csv \
    --output_dir output/bibm_full3d \
    --warmup_epochs 120 \
    --finetune_epochs 80 \
    --patience 50 \
    --batch_size 2 \
    --lr 1e-4
```

### 4. Run 5-Fold BN Dependency Modeling, CDSA Spatial Map Synthesis & Statistical Evaluation
```bash
python koa_bibm_framework/run_three_stage_pipeline.py \
    --mode bn_cv \
    --label_csv csv/labels_with_id.csv \
    --output_dir output/bibm_bn_cv
```

---

## Citation

If you find this repository helpful in your research, please cite our IEEE BIBM 2026 paper:

```bibtex
@inproceedings{li2026bayesian,
  title     = {Bayesian Dependency-Guided Anatomy Feedback Framework for Interpretable Knee Osteoarthritis Staging},
  author    = {Li, Jiyun and Zhang, Junhao and Qian, Chen and Zhao, Jiabao and Fu, Kai and Zheng, Xianyou},
  booktitle = {2026 IEEE International Conference on Bioinformatics and Biomedicine (BIBM)},
  year      = {2026},
  organization = {IEEE}
}
```
