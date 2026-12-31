# -*- coding: utf-8 -*-
"""
Interpretability & Dependency Contribution Graph Generation (Section III.D.3 & IV.B):
  1. Exports BN conditional dependency contribution graph (DAG plot + edge/IG CSVs)
  2. Performs strictly training-fold PCA variance attribution across the 4 anatomical
     structures (verifying Section IV.B's PC-to-structure variance attribution analysis).
"""
import os
from typing import Dict, List, Optional, Sequence, Tuple
import networkx as nx
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.feature_selection import mutual_info_classif
from sklearn.preprocessing import StandardScaler

from ..bayesian.bn_staging import TARGET_NODE
from ..config import ANATOMICAL_STRUCTURES
from ..features.anatomical_extractor import FeatureDescriptor


def export_dependency_contribution_graph(
    edges: Sequence[Tuple[str, str]],
    selected_descriptors: Sequence[FeatureDescriptor],
    ig_scores: Dict[str, float],
    output_dir: str,
    prefix: str = "fold1",
) -> Dict[str, str]:
    """
    Save the learned Bayesian dependency structure and feature contribution table,
    plus a clean publication-style DAG contribution plot if `matplotlib` is available.
    """
    os.makedirs(output_dir, exist_ok=True)
    desc_by_name = {d.name: d for d in selected_descriptors}

    # 1. Save feature contribution table
    rows = []
    g = nx.DiGraph(list(edges))
    g.add_node(TARGET_NODE)
    for d in selected_descriptors:
        g.add_node(d.name)

    parents_of_stage = set(g.predecessors(TARGET_NODE))
    children_of_stage = set(g.successors(TARGET_NODE))

    for d in selected_descriptors:
        rel = (
            "direct_parent" if d.name in parents_of_stage
            else ("direct_child" if d.name in children_of_stage else "indirect_or_auxiliary")
        )
        rows.append({
            "feature_name": d.name,
            "structure_id": d.structure_id,
            "structure_name": d.structure_name,
            "family": d.family,
            "spatial_mode": d.spatial_mode,
            "information_gain": float(ig_scores.get(d.name, 0.0)),
            "stage_relation": rel,
        })

    feat_df = pd.DataFrame(rows).sort_values("information_gain", ascending=False).reset_index(drop=True)
    feat_csv = os.path.join(output_dir, f"{prefix}_bn_feature_contributions.csv")
    feat_df.to_csv(feat_csv, index=False)

    edge_df = pd.DataFrame(list(edges), columns=["source", "target"])
    edge_csv = os.path.join(output_dir, f"{prefix}_bn_learned_edges.csv")
    edge_df.to_csv(edge_csv, index=False)

    paths = {"feature_csv": feat_csv, "edge_csv": edge_csv}

    # 2. Optional clean DAG plot
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(11, 7.5))
        other_nodes = [n for n in g.nodes() if n != TARGET_NODE]
        pos = nx.shell_layout(g, nlist=[[TARGET_NODE], other_nodes]) if other_nodes else {TARGET_NODE: (0.0, 0.0)}

        struct_palette = {
            "femur": "#E07A5F",
            "femoral_cartilage": "#2A9D8F",
            "tibia": "#457B9D",
            "tibial_cartilage": "#E9C46A",
        }
        node_colors = []
        node_sizes = []
        short_labels = {}

        for n in g.nodes():
            if n == TARGET_NODE:
                node_colors.append("#D62828")
                node_sizes.append(2800)
                short_labels[n] = "KOA\nStage"
            else:
                d = desc_by_name.get(n)
                sname = d.structure_name if d is not None else ""
                node_colors.append(struct_palette.get(sname, "#8ECAE6"))
                ig_val = ig_scores.get(n, 0.01)
                node_sizes.append(1200 + int(6000 * min(ig_val, 0.35)))
                parts = n.split("__")
                short_labels[n] = f"{parts[0][:7]}\n{parts[-1][:12]}"

        nx.draw_networkx_nodes(g, pos, node_color=node_colors, node_size=node_sizes, edgecolors="#1D3557", linewidths=1.5, ax=ax)
        nx.draw_networkx_labels(g, pos, labels=short_labels, font_size=8, font_weight="bold", font_color="#111111", ax=ax)
        nx.draw_networkx_edges(
            g, pos, arrows=True, arrowsize=18, width=1.6, edge_color="#4A5568",
            connectionstyle="arc3,rad=0.08", min_source_margin=22, min_target_margin=22, ax=ax
        )

        ax.set_title("Learned Bayesian Dependency Contribution Graph (PC Algorithm, alpha=0.01)", fontsize=12, fontweight="bold")
        ax.axis("off")
        fig_path = os.path.join(output_dir, f"{prefix}_bn_dependency_graph.png")
        plt.tight_layout()
        plt.savefig(fig_path, dpi=220, bbox_inches="tight")
        plt.close(fig)
        paths["graph_png"] = fig_path
    except Exception:
        pass

    return paths


def analyze_infold_pca_anatomical_attribution(
    X_train_640: np.ndarray,
    y_train: np.ndarray,
    all_descriptors: Sequence[FeatureDescriptor],
    n_components: int = 20,
    random_seed: int = 42,
) -> pd.DataFrame:
    """
    Training-fold PCA conditional dependency & anatomical structure variance attribution
    (reproducing Section IV.B's interpretability analysis on principal components such as PC7,
    computing exact squared-loading variance % attributable to each of the 4 KOA structures).
    """
    X_clean = np.nan_to_num(np.asarray(X_train_640, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    y_int = np.asarray(y_train, dtype=np.int32)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_clean)

    max_k = min(int(n_components), X_scaled.shape[0] - 1, X_scaled.shape[1])
    pca = PCA(n_components=max_k, random_state=random_seed)
    X_pcs = pca.fit_transform(X_scaled)

    mi_pcs = mutual_info_classif(X_pcs, y_int, random_state=random_seed)
    struct_ids = np.array([d.structure_id for d in all_descriptors], dtype=np.int32)

    rows = []
    for k_idx in range(max_k):
        loadings = pca.components_[k_idx]  # unit L2 norm vector across 640 features
        sq = loadings ** 2
        total_sq = max(float(np.sum(sq)), 1e-12)

        row: Dict[str, object] = {
            "pc_name": f"PC{k_idx + 1}",
            "explained_variance_ratio_pct": float(pca.explained_variance_ratio_[k_idx] * 100.0),
            "mi_with_koa_stage": float(mi_pcs[k_idx]),
        }
        best_struct = ""
        best_pct = -1.0
        for sid, sname in ANATOMICAL_STRUCTURES.items():
            pct = float(np.sum(sq[struct_ids == sid]) / total_sq * 100.0)
            row[f"attr_{sname}_pct"] = pct
            if pct > best_pct:
                best_pct = pct
                best_struct = sname
        row["dominant_structure"] = best_struct
        row["dominant_structure_pct"] = best_pct
        rows.append(row)

    return pd.DataFrame(rows)
