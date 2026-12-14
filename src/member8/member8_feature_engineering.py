"""
Member 8 - Feature Engineering for Link Prediction (Before-SNA vs. After-SNA)
=============================================================================
Computes leak-free baseline (Before-SNA) and graph-enriched (After-SNA) features
for the Wikipedia Talk Link Prediction task.

Zero-Leakage Guarantee:
- All node centralities, degrees, and pairwise topological similarity features
  are computed STRICTLY on G_feature (data/processed/member7/G_feature_edges.csv.gz).
- All community features use Member 6's G_feature-only Leiden partition
  (results/member6/node_communities_train.csv).
- Runtime assertions verify 0 edge overlap between G_feature and train_pos/test_pos.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import igraph as ig
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.metrics import roc_auc_score


ROOT = Path(__file__).resolve().parents[2]

BEFORE_SNA_FEATURES = [
    "id_u",
    "id_v",
    "id_diff",
    "id_sum",
    "id_ratio",
    "log_id_u",
    "log_id_v",
]

AFTER_SNA_ONLY_FEATURES = [
    # Degree centrality (computed strictly on G_feature)
    "deg_u",
    "deg_v",
    "deg_sum",
    "deg_diff",
    "deg_min",
    "deg_max",
    "log_deg_u",
    "log_deg_v",
    # Pairwise neighborhood / topological similarity
    "common_neighbors",
    "jaccard",
    "adamic_adar",
    "resource_allocation",
    "preferential_attachment",
    "log_pa",
    "cosine_similarity",
    # Community structure (Member 6 Leiden on G_feature)
    "same_community",
    "comm_size_u",
    "comm_size_v",
    "comm_size_min",
    "comm_size_max",
    # Global & local node centralities (computed strictly on G_feature)
    "pagerank_u",
    "pagerank_v",
    "pagerank_sum",
    "pagerank_diff",
    "pagerank_prod",
    "clustering_u",
    "clustering_v",
    "clustering_sum",
    "clustering_diff",
    "coreness_u",
    "coreness_v",
    "coreness_min",
    "coreness_sum",
    "coreness_diff",
]

AFTER_SNA_FEATURES = BEFORE_SNA_FEATURES + AFTER_SNA_ONLY_FEATURES


def pack_edge_keys(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Pack canonical undirected edge pairs (min(u,v), max(u,v)) into int64 keys."""
    a = np.minimum(u, v).astype(np.int64, copy=False)
    b = np.maximum(u, v).astype(np.int64, copy=False)
    return (a << np.int64(32)) | b


def verify_zero_leakage(
    edges_df: pd.DataFrame,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> dict[str, int]:
    """Verify G_feature has 0 overlap with train_pos and test_pos."""
    g_keys = pack_edge_keys(edges_df["source"].to_numpy(), edges_df["target"].to_numpy())
    g_keys.sort()

    train_pos = train_df[train_df["label"] == 1]
    test_pos = test_df[test_df["label"] == 1]

    train_pos_keys = pack_edge_keys(train_pos["source"].to_numpy(), train_pos["target"].to_numpy())
    test_pos_keys = pack_edge_keys(test_pos["source"].to_numpy(), test_pos["target"].to_numpy())

    overlap_train = int(np.isin(train_pos_keys, g_keys, assume_unique=False).sum())
    overlap_test = int(np.isin(test_pos_keys, g_keys, assume_unique=False).sum())

    if overlap_train != 0 or overlap_test != 0:
        raise ValueError(
            f"DATA LEAKAGE DETECTED! G_feature ∩ train_pos={overlap_train}, "
            f"G_feature ∩ test_pos={overlap_test}"
        )

    return {
        "G_feature_intersect_train_pos": overlap_train,
        "G_feature_intersect_test_pos": overlap_test,
    }


def build_feature_graph(edges_df: pd.DataFrame):
    """Build compact node index mapping, igraph.Graph, and symmetric SciPy CSR matrix."""
    src_raw = edges_df["source"].to_numpy(dtype=np.int64)
    dst_raw = edges_df["target"].to_numpy(dtype=np.int64)

    node_ids, inverse = np.unique(np.concatenate([src_raw, dst_raw]), return_inverse=True)
    n_nodes = len(node_ids)
    u_idx = inverse[: len(src_raw)].astype(np.int32)
    v_idx = inverse[len(src_raw) :].astype(np.int32)

    # Build igraph undirected graph
    g = ig.Graph(n=n_nodes, edges=np.column_stack((u_idx, v_idx)), directed=False)

    # Build symmetric binary CSR adjacency matrix
    rows = np.concatenate([u_idx, v_idx])
    cols = np.concatenate([v_idx, u_idx])
    data = np.ones(len(rows), dtype=np.float32)
    adj = csr_matrix((data, (rows, cols)), shape=(n_nodes, n_nodes), dtype=np.float32)
    adj.sum_duplicates()
    adj.data[:] = 1.0
    adj.sort_indices()

    return node_ids, g, adj


def compute_node_features(
    node_ids: np.ndarray,
    g: ig.Graph,
    community_path: Path,
) -> dict[str, np.ndarray]:
    """Compute node-level centralities on G_feature and align Member 6 communities."""
    n_nodes = len(node_ids)

    t0 = time.perf_counter()
    degree = np.asarray(g.degree(), dtype=np.int32)
    print(f"  [Node] Degree computed in {time.perf_counter() - t0:.2f}s (min={degree.min()}, max={degree.max()})")

    t0 = time.perf_counter()
    pagerank = np.asarray(g.pagerank(directed=False), dtype=np.float32)
    print(f"  [Node] PageRank computed in {time.perf_counter() - t0:.2f}s")

    t0 = time.perf_counter()
    clustering = np.asarray(g.transitivity_local_undirected(mode="zero"), dtype=np.float32)
    print(f"  [Node] Local clustering computed in {time.perf_counter() - t0:.2f}s")

    t0 = time.perf_counter()
    coreness = np.asarray(g.coreness(), dtype=np.int32)
    print(f"  [Node] k-Core (coreness) computed in {time.perf_counter() - t0:.2f}s (max={coreness.max()})")

    # Load Member 6 G_feature community assignments and align to node_ids
    t0 = time.perf_counter()
    comm_df = pd.read_csv(community_path)
    if not {"original_user_id", "community"}.issubset(comm_df.columns):
        raise ValueError(f"Unexpected columns in {community_path}: {list(comm_df.columns)}")

    comm_ids = comm_df["original_user_id"].to_numpy(dtype=np.int64)
    comm_vals = comm_df["community"].to_numpy(dtype=np.int32)

    # Map via searchsorted since node_ids is sorted
    pos = np.searchsorted(node_ids, comm_ids)
    valid = (pos < n_nodes) & (node_ids[np.minimum(pos, n_nodes - 1)] == comm_ids)
    community = np.full(n_nodes, -1, dtype=np.int32)
    community[pos[valid]] = comm_vals[valid]

    missing_comm = int((community == -1).sum())
    if missing_comm > 0:
        raise ValueError(f"{missing_comm} nodes in G_feature missing from {community_path}!")

    # Compute community sizes in G_feature
    unique_c, counts = np.unique(community, return_counts=True)
    size_lookup = np.zeros(int(unique_c.max()) + 1, dtype=np.int32)
    size_lookup[unique_c] = counts
    comm_size = size_lookup[community]
    print(
        f"  [Node] Communities aligned in {time.perf_counter() - t0:.2f}s "
        f"({len(unique_c)} communities, max_size={counts.max()})"
    )

    return {
        "degree": degree,
        "pagerank": pagerank,
        "clustering": clustering,
        "coreness": coreness,
        "community": community,
        "comm_size": comm_size,
    }


def compute_pairwise_topological_features(
    adj: csr_matrix,
    degree: np.ndarray,
    u_idx: np.ndarray,
    v_idx: np.ndarray,
    batch_size: int = 100_000,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute exact Common Neighbors, Adamic-Adar, and Resource Allocation
    using batched sparse row-wise elementwise products in C++.
    """
    n_pairs = len(u_idx)
    cn = np.empty(n_pairs, dtype=np.int32)
    aa = np.empty(n_pairs, dtype=np.float32)
    ra = np.empty(n_pairs, dtype=np.float32)

    # Precompute 1 / log(deg(w)) and 1 / deg(w) safely
    deg_f = degree.astype(np.float64)
    inv_log_deg = np.where(degree > 1, 1.0 / np.log(np.maximum(deg_f, 2.0)), 0.0).astype(np.float32)
    inv_deg = np.where(degree > 0, 1.0 / np.maximum(deg_f, 1.0), 0.0).astype(np.float32)

    for start in range(0, n_pairs, batch_size):
        end = min(start + batch_size, n_pairs)
        ub = u_idx[start:end]
        vb = v_idx[start:end]

        # Sparse elementwise product: nonzero entries in row i are common neighbors of (ub[i], vb[i])
        common = adj[ub].multiply(adj[vb])
        cn[start:end] = np.diff(common.indptr).astype(np.int32)
        aa[start:end] = np.asarray(common.dot(inv_log_deg), dtype=np.float32).ravel()
        ra[start:end] = np.asarray(common.dot(inv_deg), dtype=np.float32).ravel()

    return cn, aa, ra


def extract_features_for_split(
    split_name: str,
    samples_df: pd.DataFrame,
    node_ids: np.ndarray,
    adj: csr_matrix,
    node_feats: dict[str, np.ndarray],
    batch_size: int = 100_000,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Extract Before-SNA and After-SNA DataFrames for a given sample split."""
    t0 = time.perf_counter()
    src_raw = samples_df["source"].to_numpy(dtype=np.int64)
    dst_raw = samples_df["target"].to_numpy(dtype=np.int64)
    labels = samples_df["label"].to_numpy(dtype=np.int8)

    u_idx = np.searchsorted(node_ids, src_raw)
    v_idx = np.searchsorted(node_ids, dst_raw)
    if not (np.all(node_ids[u_idx] == src_raw) and np.all(node_ids[v_idx] == dst_raw)):
        raise ValueError(f"Some node IDs in {split_name} were not found in G_feature!")

    deg = node_feats["degree"]
    pr = node_feats["pagerank"]
    clust = node_feats["clustering"]
    core = node_feats["coreness"]
    comm = node_feats["community"]
    csize = node_feats["comm_size"]

    deg_u = deg[u_idx]
    deg_v = deg[v_idx]

    # --- Before-SNA baseline features (strictly non-graph raw ID / account-era features) ---
    src_f = src_raw.astype(np.float64)
    dst_f = dst_raw.astype(np.float64)
    before_dict = {
        "source": src_raw,
        "target": dst_raw,
        "label": labels,
        "id_u": src_raw,
        "id_v": dst_raw,
        "id_diff": np.abs(dst_raw - src_raw).astype(np.int64),
        "id_sum": (src_raw + dst_raw).astype(np.int64),
        "id_ratio": (src_f / (dst_f + 1.0)).astype(np.float32),
        "log_id_u": np.log1p(src_f).astype(np.float32),
        "log_id_v": np.log1p(dst_f).astype(np.float32),
    }
    before_df = pd.DataFrame(before_dict)

    # --- After-SNA features ---
    cn, aa, ra = compute_pairwise_topological_features(adj, deg, u_idx, v_idx, batch_size=batch_size)

    union_deg = (deg_u.astype(np.int64) + deg_v.astype(np.int64) - cn.astype(np.int64))
    jaccard = np.where(union_deg > 0, cn / union_deg, 0.0).astype(np.float32)

    pa = deg_u.astype(np.int64) * deg_v.astype(np.int64)
    log_pa = np.log1p(pa.astype(np.float64)).astype(np.float32)
    denom_cos = np.sqrt(pa.astype(np.float64))
    cosine_sim = np.where(denom_cos > 0, cn / denom_cos, 0.0).astype(np.float32)

    same_comm = (comm[u_idx] == comm[v_idx]).astype(np.int8)
    cs_u = csize[u_idx]
    cs_v = csize[v_idx]

    pr_u = pr[u_idx]
    pr_v = pr[v_idx]
    cl_u = clust[u_idx]
    cl_v = clust[v_idx]
    co_u = core[u_idx]
    co_v = core[v_idx]

    after_dict = dict(before_dict)
    after_dict.update({
        "deg_u": deg_u,
        "deg_v": deg_v,
        "deg_sum": (deg_u + deg_v).astype(np.int32),
        "deg_diff": np.abs(deg_u - deg_v).astype(np.int32),
        "deg_min": np.minimum(deg_u, deg_v).astype(np.int32),
        "deg_max": np.maximum(deg_u, deg_v).astype(np.int32),
        "log_deg_u": np.log1p(deg_u.astype(np.float32)),
        "log_deg_v": np.log1p(deg_v.astype(np.float32)),
        "common_neighbors": cn,
        "jaccard": jaccard,
        "adamic_adar": aa,
        "resource_allocation": ra,
        "preferential_attachment": pa,
        "log_pa": log_pa,
        "cosine_similarity": cosine_sim,
        "same_community": same_comm,
        "comm_size_u": cs_u,
        "comm_size_v": cs_v,
        "comm_size_min": np.minimum(cs_u, cs_v).astype(np.int32),
        "comm_size_max": np.maximum(cs_u, cs_v).astype(np.int32),
        "pagerank_u": pr_u,
        "pagerank_v": pr_v,
        "pagerank_sum": (pr_u + pr_v).astype(np.float32),
        "pagerank_diff": np.abs(pr_u - pr_v).astype(np.float32),
        "pagerank_prod": (pr_u * pr_v).astype(np.float32),
        "clustering_u": cl_u,
        "clustering_v": cl_v,
        "clustering_sum": (cl_u + cl_v).astype(np.float32),
        "clustering_diff": np.abs(cl_u - cl_v).astype(np.float32),
        "coreness_u": co_u,
        "coreness_v": co_v,
        "coreness_min": np.minimum(co_u, co_v).astype(np.int32),
        "coreness_sum": (co_u + co_v).astype(np.int32),
        "coreness_diff": np.abs(co_u - co_v).astype(np.int32),
    })
    after_df = pd.DataFrame(after_dict)

    # Sanity check: no NaNs or Infs
    num_cols = AFTER_SNA_FEATURES
    nan_count = int(after_df[num_cols].isna().sum().sum())
    inf_count = int(np.isinf(after_df[num_cols].to_numpy(dtype=np.float64)).sum())
    if nan_count > 0 or inf_count > 0:
        raise ValueError(f"{split_name} has invalid values: NaN={nan_count}, Inf={inf_count}")

    print(f"  [{split_name}] Extracted {len(AFTER_SNA_FEATURES)} features for {len(after_df):,} pairs in {time.perf_counter() - t0:.2f}s")
    return before_df, after_df


def compute_feature_statistics(
    train_after: pd.DataFrame,
    test_after: pd.DataFrame,
) -> pd.DataFrame:
    """Compute summary stats and univariate ROC-AUC on train and test for every feature."""
    y_train = train_after["label"].to_numpy()
    y_test = test_after["label"].to_numpy()

    rows = []
    for feat in AFTER_SNA_FEATURES:
        tr = train_after[feat].to_numpy(dtype=np.float64)
        te = test_after[feat].to_numpy(dtype=np.float64)

        pos_tr = tr[y_train == 1]
        neg_tr = tr[y_train == 0]

        auc_train = float(roc_auc_score(y_train, tr))
        auc_test = float(roc_auc_score(y_test, te))

        rows.append({
            "feature": feat,
            "feature_group": "Before-SNA" if feat in BEFORE_SNA_FEATURES else "After-SNA",
            "train_mean": float(np.mean(tr)),
            "train_std": float(np.std(tr)),
            "train_median": float(np.median(tr)),
            "pos_mean": float(np.mean(pos_tr)),
            "neg_mean": float(np.mean(neg_tr)),
            "pos_median": float(np.median(pos_tr)),
            "neg_median": float(np.median(neg_tr)),
            "univariate_auc_train": auc_train,
            "univariate_auc_test": auc_test,
            "univariate_auc_abs_test": max(auc_test, 1.0 - auc_test),
        })

    return pd.DataFrame(rows).sort_values("univariate_auc_abs_test", ascending=False).reset_index(drop=True)


def generate_plots(
    train_after: pd.DataFrame,
    stats_df: pd.DataFrame,
    results_dir: Path,
) -> None:
    """Generate diagnostic plots for Member 8 report."""
    plt.rcParams.update({"figure.dpi": 150, "font.size": 10})

    # 1. Feature distributions (Positive vs Negative) on key SNA features
    key_feats = [
        ("common_neighbors", "Common Neighbors (log1p)", True),
        ("adamic_adar", "Adamic-Adar Index (log1p)", True),
        ("jaccard", "Jaccard Coefficient (log1p)", True),
        ("log_pa", "Log Preferential Attachment", False),
        ("same_community", "Same Community (Leiden)", False),
        ("coreness_min", "Min k-Core (log1p)", True),
    ]
    pos = train_after[train_after["label"] == 1]
    neg = train_after[train_after["label"] == 0]

    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5))
    for ax, (col, title, use_log1p) in zip(axes.ravel(), key_feats):
        if col == "same_community":
            pos_rate = pos[col].mean() * 100
            neg_rate = neg[col].mean() * 100
            bars = ax.bar(
                ["Negative (Non-Edge)", "Positive (Edge)"],
                [neg_rate, pos_rate],
                color=["#4C72B0", "#DD8452"],
                width=0.55,
            )
            ax.set_ylabel("% Pairs in Same Community")
            ax.set_ylim(0, 100)
            for b, val in zip(bars, [neg_rate, pos_rate]):
                ax.text(b.get_x() + b.get_width() / 2, val + 2, f"{val:.1f}%", ha="center", fontweight="bold")
        else:
            p_vals = np.log1p(pos[col].to_numpy(dtype=np.float64)) if use_log1p else pos[col].to_numpy(dtype=np.float64)
            n_vals = np.log1p(neg[col].to_numpy(dtype=np.float64)) if use_log1p else neg[col].to_numpy(dtype=np.float64)
            hi = float(np.percentile(np.concatenate([p_vals, n_vals]), 99.5))
            lo = float(min(p_vals.min(), n_vals.min()))
            bins = np.linspace(lo, max(hi, lo + 1e-3), 40)
            ax.hist(n_vals, bins=bins, density=True, alpha=0.55, label="Negative (0)", color="#4C72B0")
            ax.hist(p_vals, bins=bins, density=True, alpha=0.55, label="Positive (1)", color="#DD8452")
            ax.set_ylabel("Density")
            ax.legend(frameon=False, fontsize=9)
        ax.set_title(title, fontweight="bold")
        ax.grid(axis="y", alpha=0.25)

    fig.suptitle("Member 8: Positive vs. Negative Class Separability (G_feature)", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(results_dir / "feature_distributions.png", bbox_inches="tight")
    plt.close(fig)

    # 2. Univariate ROC-AUC comparison (Before-SNA vs After-SNA)
    top_df = stats_df.sort_values("univariate_auc_abs_test", ascending=True)
    fig, ax = plt.subplots(figsize=(10, 9.5))
    colors = ["#4C72B0" if g == "Before-SNA" else "#DD8452" for g in top_df["feature_group"]]
    ax.barh(top_df["feature"], top_df["univariate_auc_abs_test"], color=colors)
    ax.axvline(0.5, color="gray", linestyle="--", linewidth=1, label="Random (0.50)")
    ax.set_xlim(0.45, 1.02)
    ax.set_xlabel("Univariate ROC-AUC on Test Set (Direction-Adjusted)")
    ax.set_title("Member 8: Single-Feature Predictive Power (Before-SNA vs. After-SNA)", fontweight="bold")

    from matplotlib.patches import Patch
    legend_handles = [
        Patch(facecolor="#4C72B0", label="Before-SNA Baseline"),
        Patch(facecolor="#DD8452", label="After-SNA Graph Feature"),
    ]
    ax.legend(handles=legend_handles, loc="lower right", frameon=True)
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(results_dir / "univariate_auc_comparison.png", bbox_inches="tight")
    plt.close(fig)

    # 3. Correlation heatmap (compact subset of key representative features + label)
    corr_cols = [
        "label",
        "id_diff",
        "id_ratio",
        "deg_sum",
        "deg_min",
        "common_neighbors",
        "jaccard",
        "adamic_adar",
        "resource_allocation",
        "log_pa",
        "cosine_similarity",
        "same_community",
        "comm_size_min",
        "pagerank_sum",
        "clustering_sum",
        "coreness_min",
    ]
    corr = train_after[corr_cols].corr(method="spearman")
    fig, ax = plt.subplots(figsize=(11, 9.5))
    im = ax.imshow(corr.to_numpy(), cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr_cols)))
    ax.set_yticks(range(len(corr_cols)))
    ax.set_xticklabels(corr_cols, rotation=45, ha="right", fontsize=9)
    ax.set_yticklabels(corr_cols, fontsize=9)
    for i in range(len(corr_cols)):
        for j in range(len(corr_cols)):
            val = corr.iloc[i, j]
            ax.text(
                j, i, f"{val:.2f}",
                ha="center", va="center", fontsize=7.5,
                color="white" if abs(val) > 0.55 else "black",
            )
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Spearman Correlation")
    ax.set_title("Member 8: Spearman Correlation Matrix (Key Features & Target)", fontweight="bold")
    fig.tight_layout()
    fig.savefig(results_dir / "feature_correlation_heatmap.png", bbox_inches="tight")
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Member 8: Link Prediction Feature Engineering")
    parser.add_argument(
        "--member7-dir",
        type=Path,
        default=ROOT / "data" / "processed" / "member7",
        help="Directory containing G_feature_edges.csv.gz, train_samples.csv.gz, test_samples.csv.gz",
    )
    parser.add_argument(
        "--community-file",
        type=Path,
        default=ROOT / "results" / "member6" / "node_communities_train.csv",
        help="Member 6 community assignment CSV computed strictly on G_feature",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "data" / "processed" / "member8",
        help="Output directory for Before-SNA and After-SNA feature datasets",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=ROOT / "results" / "member8",
        help="Output directory for feature summary JSON, statistics CSV, and plots",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=100_000,
        help="Pair batch size for sparse common-neighbor computation",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    total_t0 = time.perf_counter()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.results_dir.mkdir(parents=True, exist_ok=True)

    print("=== Member 8: Feature Engineering (Before-SNA vs. After-SNA) ===")
    print(f"Loading inputs from: {args.member7_dir}")
    edges_df = pd.read_csv(args.member7_dir / "G_feature_edges.csv.gz")
    train_df = pd.read_csv(args.member7_dir / "train_samples.csv.gz")
    test_df = pd.read_csv(args.member7_dir / "test_samples.csv.gz")
    print(
        f"Loaded G_feature ({len(edges_df):,} edges), "
        f"train ({len(train_df):,} pairs), test ({len(test_df):,} pairs)"
    )

    print("\n[1/5] Verifying zero data leakage...")
    leakage_checks = verify_zero_leakage(edges_df, train_df, test_df)
    print(f"  Leakage audit passed: {leakage_checks}")

    print("\n[2/5] Building G_feature graph & CSR adjacency matrix...")
    t0 = time.perf_counter()
    node_ids, g, adj = build_feature_graph(edges_df)
    n_components = len(g.connected_components())
    print(
        f"  Graph built in {time.perf_counter() - t0:.2f}s "
        f"(nodes={g.vcount():,}, edges={g.ecount():,}, components={n_components})"
    )

    print("\n[3/5] Computing node-level features strictly on G_feature...")
    node_feats = compute_node_features(node_ids, g, args.community_file)

    print("\n[4/5] Extracting Before-SNA & After-SNA features for train and test splits...")
    train_before, train_after = extract_features_for_split(
        "train", train_df, node_ids, adj, node_feats, batch_size=args.batch_size
    )
    test_before, test_after = extract_features_for_split(
        "test", test_df, node_ids, adj, node_feats, batch_size=args.batch_size
    )

    print("\n[5/5] Saving feature datasets, statistics, and diagnostic plots...")
    t_save = time.perf_counter()
    train_before.to_csv(args.output_dir / "train_before_sna.csv.gz", index=False, compression="gzip", float_format="%.6g")
    test_before.to_csv(args.output_dir / "test_before_sna.csv.gz", index=False, compression="gzip", float_format="%.6g")
    train_after.to_csv(args.output_dir / "train_after_sna.csv.gz", index=False, compression="gzip", float_format="%.6g")
    test_after.to_csv(args.output_dir / "test_after_sna.csv.gz", index=False, compression="gzip", float_format="%.6g")
    print(f"  Saved 4 .csv.gz datasets to {args.output_dir} in {time.perf_counter() - t_save:.2f}s")

    stats_df = compute_feature_statistics(train_after, test_after)
    stats_df.to_csv(args.results_dir / "feature_statistics.csv", index=False)

    generate_plots(train_after, stats_df, args.results_dir)
    print(f"  Saved statistics CSV and 3 diagnostic plots to {args.results_dir}")

    total_time = time.perf_counter() - total_t0
    summary = {
        "graph_nodes": int(g.vcount()),
        "graph_edges": int(g.ecount()),
        "graph_components": int(n_components),
        "train_rows": int(len(train_after)),
        "test_rows": int(len(test_after)),
        "before_sna_feature_count": len(BEFORE_SNA_FEATURES),
        "after_sna_feature_count": len(AFTER_SNA_FEATURES),
        "before_sna_features": BEFORE_SNA_FEATURES,
        "after_sna_only_features": AFTER_SNA_ONLY_FEATURES,
        "after_sna_features": AFTER_SNA_FEATURES,
        "leakage_checks": leakage_checks,
        "community_source": str(args.community_file.relative_to(ROOT)),
        "top_5_features_by_test_auc": stats_df.head(5)[
            ["feature", "feature_group", "univariate_auc_test", "univariate_auc_abs_test"]
        ].to_dict(orient="records"),
        "runtime_seconds": round(total_time, 2),
    }
    with open(args.results_dir / "feature_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"\n=== Member 8 completed successfully in {total_time:.2f}s ===")
    print("Top 8 features by univariate Test ROC-AUC:")
    print(
        stats_df.head(8)[
            ["feature", "feature_group", "pos_mean", "neg_mean", "univariate_auc_test"]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
