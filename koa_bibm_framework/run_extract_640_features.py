# -*- coding: utf-8 -*-
"""
Batch extract the 640-dimensional multi-level quantitative anatomical feature matrix
(4 structures x 160 first-order / 3D shape / 3D GLCM descriptors = 640 features)
from `d:\CNN_Bayesian\data\mri` and `d:\CNN_Bayesian\data\mask`, saving `.csv`, `.npy`,
and descriptor catalog metadata.
"""
import argparse
import os
import sys
import numpy as np
import pandas as pd

if __package__ is None or __package__ == "":
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from koa_bibm_framework.config import DEFAULT_LABEL_CSV, DEFAULT_OUTPUT_DIR
from koa_bibm_framework.data.dataset import prepare_metadata_dataframe
from koa_bibm_framework.features.anatomical_extractor import AnatomicalFeatureExtractor640


def main():
    parser = argparse.ArgumentParser(description="Extract 640-D multi-level anatomical descriptors from 3D Knee MRI")
    parser.add_argument("--label_csv", type=str, default=DEFAULT_LABEL_CSV)
    parser.add_argument("--output_dir", type=str, default=os.path.join(DEFAULT_OUTPUT_DIR, "features_640"))
    parser.add_argument("--limit", type=int, default=None, help="Optional max number of subjects to extract")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    df = prepare_metadata_dataframe(args.label_csv)
    if args.limit is not None and args.limit < len(df):
        df = df.head(args.limit).reset_index(drop=True)

    extractor = AnatomicalFeatureExtractor640()
    feat_df = extractor.extract_dataset_from_dataframe(df, verbose=True)

    csv_out = os.path.join(args.output_dir, "anatomical_features_640_with_id.csv")
    npy_out = os.path.join(args.output_dir, "anatomical_features_640.npy")
    meta_out = os.path.join(args.output_dir, "feature_catalog_640.csv")

    feat_df.to_csv(csv_out, index=False)
    np.save(npy_out, feat_df.drop(columns=["ID"]).to_numpy(dtype=np.float32))
    pd.DataFrame([d.__dict__ for d in extractor.descriptors]).to_csv(meta_out, index=False)

    print(f"Saved 640-D feature CSV  -> {csv_out} (shape: {feat_df.shape})")
    print(f"Saved 640-D feature NPY  -> {npy_out}")
    print(f"Saved descriptor catalog -> {meta_out}")


if __name__ == "__main__":
    main()
