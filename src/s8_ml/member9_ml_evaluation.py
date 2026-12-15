"""
Member 9 - Machine Learning & Evaluation (Before-SNA vs. After-SNA Link Prediction)
===================================================================================
Trains and evaluates Logistic Regression, Random Forest, and Gradient Boosting
(HistGradientBoostingClassifier) on Member 8's leak-free Wikipedia Talk Link
Prediction feature tables.

Fair Comparison Design:
- Evaluates identical train/test splits (931,336 train / 931,336 test pairs)
  across four feature sets:
    1. Before-SNA (7 non-graph user-ID metadata features)
    2. Graph-Only (Symmetric) (22 permutation-invariant graph features, no _u/_v)
    3. Graph-Only (34 graph-derived SNA features from G_feature)
    4. After-SNA (Combined) (41 total features: Before-SNA + Graph-Only)
- Strictly excludes identifier columns ['source', 'target', 'label'] from training.
- Reports Accuracy, Precision, Recall, F1, ROC-AUC, PR-AUC, Log-Loss, and
  confusion matrices, plus ROC/PR curves and multi-method feature importance
  (Permutation Importance, RF Gini, and LR Standardized Coefficients).
- Exports compact test predictions and serialized best model for Member 10.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[2]
ID_COLS = ["source", "target", "label"]

FEATURE_FAMILY_COLORS = {
    "Before-SNA (ID)": "#7f8c8d",
    "Degree Centrality": "#2980b9",
    "Pairwise Similarity": "#e67e22",
    "Community Structure": "#27ae60",
    "Global/Local Centrality": "#8e44ad",
}


def get_feature_family(feat: str) -> str:
    if feat.startswith("id_") or feat.startswith("log_id_"):
        return "Before-SNA (ID)"
    if feat.startswith("deg_") or feat.startswith("log_deg_"):
        return "Degree Centrality"
    if feat in {
        "common_neighbors",
        "jaccard",
        "adamic_adar",
        "resource_allocation",
        "preferential_attachment",
        "log_pa",
        "cosine_similarity",
    }:
        return "Pairwise Similarity"
    if feat == "same_community" or feat.startswith("comm_size_"):
        return "Community Structure"
    return "Global/Local Centrality"


def build_models(seed: int) -> dict[str, object]:
    """Return the three ML model families with reproducible hyperparameters."""
    return {
        "Logistic Regression": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        max_iter=1000,
                        solver="lbfgs",
                        random_state=seed,
                    ),
                ),
            ]
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=150,
            max_depth=20,
            min_samples_leaf=5,
            max_features="sqrt",
            n_jobs=-1,
            random_state=seed,
        ),
        "Gradient Boosting": HistGradientBoostingClassifier(
            max_iter=200,
            learning_rate=0.1,
            max_leaf_nodes=63,
            min_samples_leaf=50,
            l2_regularization=1.0,
            random_state=seed,
        ),
    }


def load_and_validate_data(
    member8_dir: Path, member8_summary_path: Path
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, list[str]], dict]:
    """Load Member 8 feature tables and run strict leakage & integrity assertions."""
    with open(member8_summary_path, "r", encoding="utf-8") as f:
        m8_summary = json.load(f)

    before_feats = m8_summary["before_sna_features"]
    graph_only_feats = m8_summary["after_sna_only_features"]
    after_feats = m8_summary["after_sna_features"]
    symmetric_graph_feats = [
        c for c in graph_only_feats if not (c.endswith("_u") or c.endswith("_v"))
    ]

    feature_sets = {
        "Before-SNA": before_feats,
        "Graph-Only (Symmetric)": symmetric_graph_feats,
        "Graph-Only": graph_only_feats,
        "After-SNA (Combined)": after_feats,
    }

    dtype_map = {"source": "int64", "target": "int64", "label": "int8"}
    for col in after_feats:
        dtype_map[col] = "float32"

    print("Loading Member 8 train and test feature tables...")
    t0 = time.perf_counter()
    train_df = pd.read_csv(member8_dir / "train_after_sna.csv.gz", dtype=dtype_map)
    test_df = pd.read_csv(member8_dir / "test_after_sna.csv.gz", dtype=dtype_map)
    print(
        f"Loaded train={train_df.shape}, test={test_df.shape} in {time.perf_counter() - t0:.2f}s"
    )

    # Sanity-check consistency with train_before_sna.csv.gz (header + row count + sample)
    before_sample = pd.read_csv(member8_dir / "train_before_sna.csv.gz", nrows=1000)
    assert list(before_sample.columns) == ID_COLS + before_feats, (
        "train_before_sna.csv.gz schema mismatch!"
    )
    assert (before_sample["source"].values == train_df["source"].values[:1000]).all()
    assert (before_sample["target"].values == train_df["target"].values[:1000]).all()
    assert (before_sample["label"].values == train_df["label"].values[:1000]).all()

    # Check zero NaN / Inf across all feature columns
    train_vals = train_df[after_feats].to_numpy(dtype=np.float32, copy=False)
    test_vals = test_df[after_feats].to_numpy(dtype=np.float32, copy=False)
    assert np.isfinite(train_vals).all(), "Non-finite values detected in train features!"
    assert np.isfinite(test_vals).all(), "Non-finite values detected in test features!"

    # Check zero (source, target) pair overlap between train and test
    train_pairs = (
        train_df["source"].to_numpy(dtype=np.int64) * 10_000_000
        + train_df["target"].to_numpy(dtype=np.int64)
    )
    test_pairs = (
        test_df["source"].to_numpy(dtype=np.int64) * 10_000_000
        + test_df["target"].to_numpy(dtype=np.int64)
    )
    overlap = int(np.intersect1d(train_pairs, test_pairs).size)
    assert overlap == 0, f"Data leakage detected: {overlap} overlapping pairs!"

    # Confirm identifier columns are excluded from every feature set
    for fs_name, cols in feature_sets.items():
        assert not set(ID_COLS).intersection(cols), f"ID col leaked into {fs_name}!"

    audit = {
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "train_pos_rate": float(train_df["label"].mean()),
        "test_pos_rate": float(test_df["label"].mean()),
        "train_test_pair_overlap": overlap,
        "non_finite_values": 0,
        "id_columns_excluded": ID_COLS,
        "feature_set_sizes": {k: len(v) for k, v in feature_sets.items()},
    }
    print(f"Pre-flight audit PASSED: {json.dumps(audit)}")
    return train_df, test_df, feature_sets, audit


def evaluate_predictions(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> dict:
    """Compute all required classification and ranking metrics."""
    y_pred = (y_prob >= threshold).astype(np.int8)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    y_prob_clipped = np.clip(y_prob, 1e-7, 1.0 - 1e-7)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "log_loss": float(log_loss(y_true, y_prob_clipped)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "fpr": float(fp / (fp + tn)),
        "fnr": float(fn / (fn + tp)),
    }


def plot_before_vs_after(metrics_df: pd.DataFrame, out_path: Path) -> None:
    """Grouped bar chart comparing all 4 feature sets across all 3 models."""
    fig, axes = plt.subplots(2, 2, figsize=(15, 10), dpi=200)
    metric_specs = [
        ("roc_auc", "ROC-AUC", (0.94, 1.014), [0.94, 0.95, 0.96, 0.97, 0.98, 0.99, 1.00]),
        ("pr_auc", "PR-AUC (Average Precision)", (0.94, 1.014), [0.94, 0.95, 0.96, 0.97, 0.98, 0.99, 1.00]),
        ("f1", "F1-Score", (0.90, 1.022), [0.90, 0.92, 0.94, 0.96, 0.98, 1.00]),
        ("accuracy", "Accuracy", (0.90, 1.022), [0.90, 0.92, 0.94, 0.96, 0.98, 1.00]),
    ]
    models = ["Logistic Regression", "Random Forest", "Gradient Boosting"]
    fsets = [
        ("Before-SNA", "#95a5a6"),
        ("Graph-Only (Symmetric)", "#3498db"),
        ("Graph-Only", "#2ecc71"),
        ("After-SNA (Combined)", "#1f618d"),
    ]
    x = np.arange(len(models))
    width = 0.19

    for ax, (col, title, ylim, yticks) in zip(axes.flat, metric_specs):
        for i, (fs_name, color) in enumerate(fsets):
            sub = metrics_df[metrics_df["feature_set"] == fs_name].set_index("model")
            vals = [sub.loc[m, col] for m in models]
            bars = ax.bar(
                x + (i - 1.5) * width,
                vals,
                width=width,
                label=fs_name,
                color=color,
                edgecolor="white",
                linewidth=0.6,
            )
            for bar, val in zip(bars, vals):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    val + (ylim[1] - ylim[0]) * 0.015,
                    f"{val:.4f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.3,
                    rotation=90,
                )
        ax.set_title(title, fontsize=12, fontweight="bold", pad=10)
        ax.set_xticks(x)
        ax.set_xticklabels(models, fontsize=10)
        ax.set_ylim(*ylim)
        ax.set_yticks(yticks)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=4,
        frameon=True,
        fontsize=10,
        bbox_to_anchor=(0.5, 0.98),
    )
    fig.suptitle(
        "Member 9: Before-SNA vs. After-SNA Model Performance Comparison (Test Set, n = 931,336)",
        fontsize=14,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_roc_curves(roc_store: dict, out_path: Path) -> None:
    """Two-panel ROC curve plot: full view + zoomed top-left corner."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6.2), dpi=200)
    styles = {
        ("Before-SNA", "Logistic Regression"): ("#7f8c8d", "--", 1.8),
        ("Before-SNA", "Random Forest"): ("#95a5a6", "-.", 1.8),
        ("Before-SNA", "Gradient Boosting"): ("#34495e", ":", 2.0),
        ("Graph-Only", "Gradient Boosting"): ("#27ae60", "-.", 2.1),
        ("After-SNA (Combined)", "Logistic Regression"): ("#2980b9", "-", 2.0),
        ("After-SNA (Combined)", "Random Forest"): ("#e67e22", "-", 2.2),
        ("After-SNA (Combined)", "Gradient Boosting"): ("#c0392b", "-", 2.6),
    }

    for key, (color, ls, lw) in styles.items():
        if key not in roc_store:
            continue
        fpr, tpr, auc_val = roc_store[key]
        label = f"{key[0]} | {key[1]} (AUC={auc_val:.5f})"
        ax1.plot(fpr, tpr, color=color, linestyle=ls, linewidth=lw, label=label)
        ax2.plot(fpr, tpr, color=color, linestyle=ls, linewidth=lw, label=label)

    ax1.plot([0, 1], [0, 1], "k--", alpha=0.35, linewidth=1.0, label="Random Classifier (0.50)")
    ax1.set_title("Full ROC Curves (Test Set)", fontsize=12, fontweight="bold")
    ax1.set_xlabel("False Positive Rate (FPR)", fontsize=10)
    ax1.set_ylabel("True Positive Rate (TPR)", fontsize=10)
    ax1.set_xlim(-0.01, 1.01)
    ax1.set_ylim(-0.01, 1.01)
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(loc="lower right", fontsize=8.3, frameon=True)

    ax2.set_title("Zoomed Top-Left Region (FPR ≤ 0.05, TPR ≥ 0.94)", fontsize=12, fontweight="bold")
    ax2.set_xlabel("False Positive Rate (FPR)", fontsize=10)
    ax2.set_ylabel("True Positive Rate (TPR)", fontsize=10)
    ax2.set_xlim(-0.001, 0.05)
    ax2.set_ylim(0.94, 1.001)
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(loc="lower right", fontsize=8.3, frameon=True)

    fig.suptitle(
        "Member 9: ROC Curves — Before-SNA vs. After-SNA Link Prediction",
        fontsize=14,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_pr_curves(pr_store: dict, out_path: Path) -> None:
    """Two-panel Precision-Recall curve plot: full view + zoomed top-right corner."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6.2), dpi=200)
    styles = {
        ("Before-SNA", "Logistic Regression"): ("#7f8c8d", "--", 1.8),
        ("Before-SNA", "Random Forest"): ("#95a5a6", "-.", 1.8),
        ("Before-SNA", "Gradient Boosting"): ("#34495e", ":", 2.0),
        ("Graph-Only", "Gradient Boosting"): ("#27ae60", "-.", 2.1),
        ("After-SNA (Combined)", "Logistic Regression"): ("#2980b9", "-", 2.0),
        ("After-SNA (Combined)", "Random Forest"): ("#e67e22", "-", 2.2),
        ("After-SNA (Combined)", "Gradient Boosting"): ("#c0392b", "-", 2.6),
    }

    for key, (color, ls, lw) in styles.items():
        if key not in pr_store:
            continue
        prec, rec, ap_val = pr_store[key]
        label = f"{key[0]} | {key[1]} (AP={ap_val:.5f})"
        ax1.plot(rec, prec, color=color, linestyle=ls, linewidth=lw, label=label)
        ax2.plot(rec, prec, color=color, linestyle=ls, linewidth=lw, label=label)

    ax1.axhline(0.5, color="k", linestyle="--", alpha=0.35, linewidth=1.0, label="Baseline (0.50)")
    ax1.set_title("Full Precision-Recall Curves (Test Set)", fontsize=12, fontweight="bold")
    ax1.set_xlabel("Recall", fontsize=10)
    ax1.set_ylabel("Precision", fontsize=10)
    ax1.set_xlim(-0.01, 1.01)
    ax1.set_ylim(0.45, 1.01)
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(loc="lower left", fontsize=8.3, frameon=True)

    ax2.set_title("Zoomed High-Performance Region (Recall ≥ 0.94, Precision ≥ 0.95)", fontsize=12, fontweight="bold")
    ax2.set_xlabel("Recall", fontsize=10)
    ax2.set_ylabel("Precision", fontsize=10)
    ax2.set_xlim(0.94, 1.001)
    ax2.set_ylim(0.95, 1.001)
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(loc="lower left", fontsize=8.3, frameon=True)

    fig.suptitle(
        "Member 9: Precision-Recall Curves — Before-SNA vs. After-SNA Link Prediction",
        fontsize=14,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrices(metrics_df: pd.DataFrame, out_path: Path) -> None:
    """2x3 grid of confusion matrices: Top = Before-SNA, Bottom = After-SNA (Combined)."""
    fig, axes = plt.subplots(2, 3, figsize=(16, 9.5), dpi=200)
    rows = [("Before-SNA", "Blues"), ("After-SNA (Combined)", "Greens")]
    models = ["Logistic Regression", "Random Forest", "Gradient Boosting"]

    for r_idx, (fs_name, cmap) in enumerate(rows):
        for c_idx, m_name in enumerate(models):
            ax = axes[r_idx, c_idx]
            row = metrics_df[
                (metrics_df["feature_set"] == fs_name) & (metrics_df["model"] == m_name)
            ].iloc[0]
            cm = np.array([[row["tn"], row["fp"]], [row["fn"], row["tp"]]], dtype=np.int64)
            cm_pct = cm / cm.sum() * 100.0
            im = ax.imshow(cm_pct, interpolation="nearest", cmap=cmap, vmin=0, vmax=52)

            labels = [["TN", "FP"], ["FN", "TP"]]
            for i in range(2):
                for j in range(2):
                    txt_color = "white" if cm_pct[i, j] > 28 else "black"
                    ax.text(
                        j,
                        i,
                        f"{labels[i][j]}\n{cm[i, j]:,}\n({cm_pct[i, j]:.2f}%)",
                        ha="center",
                        va="center",
                        color=txt_color,
                        fontsize=10,
                        fontweight="bold",
                    )

            ax.set_xticks([0, 1])
            ax.set_yticks([0, 1])
            ax.set_xticklabels(["Pred: No Link (0)", "Pred: Link (1)"], fontsize=9)
            ax.set_yticklabels(["True: No Link (0)", "True: Link (1)"], fontsize=9)
            ax.set_title(
                f"{fs_name} — {m_name}\nAcc={row['accuracy']:.4f} | F1={row['f1']:.4f} | AUC={row['roc_auc']:.5f}",
                fontsize=10.2,
                fontweight="bold",
            )

    fig.suptitle(
        "Member 9: Confusion Matrices (Test Set, n = 931,336: 465,668 Positive / 465,668 Negative)",
        fontsize=14,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_feature_importance(
    perm_df: pd.DataFrame,
    rf_gini_df: pd.DataFrame,
    lr_coef_df: pd.DataFrame,
    best_model_name: str,
    out_path: Path,
) -> None:
    """Three-panel feature importance plot across all three model families."""
    fig, axes = plt.subplots(1, 3, figsize=(19, 7.5), dpi=200)

    # Panel 1: Permutation Importance (Best Model on After-SNA)
    p1 = (
        perm_df[perm_df["model"] == best_model_name]
        .sort_values("importance_mean", ascending=False)
        .head(15)
        .iloc[::-1]
    )
    c1 = [FEATURE_FAMILY_COLORS[get_feature_family(f)] for f in p1["feature"]]
    axes[0].barh(
        p1["feature"],
        np.maximum(p1["importance_mean"], 1e-6),
        color=c1,
        edgecolor="white",
    )
    axes[0].set_xscale("log")
    for idx, val in enumerate(p1["importance_mean"]):
        axes[0].text(
            max(val, 1e-6) * 1.15,
            idx,
            f"{val:.5f}",
            va="center",
            fontsize=7.5,
        )
    axes[0].set_xlim(1e-5, p1["importance_mean"].max() * 4.5)
    axes[0].set_title(
        f"{best_model_name}\nPermutation Importance (ROC-AUC Drop, Log Scale)",
        fontsize=11.0,
        fontweight="bold",
    )
    axes[0].set_xlabel("Mean ROC-AUC Drop (log scale, 5 repeats)", fontsize=9.5)
    axes[0].grid(axis="x", linestyle="--", alpha=0.35)

    # Panel 2: Random Forest Gini Importance (Top 15)
    p2 = (
        rf_gini_df[rf_gini_df["feature_set"] == "After-SNA (Combined)"]
        .sort_values("gini_importance", ascending=False)
        .head(15)
        .iloc[::-1]
    )
    c2 = [FEATURE_FAMILY_COLORS[get_feature_family(f)] for f in p2["feature"]]
    axes[1].barh(p2["feature"], p2["gini_importance"], color=c2, edgecolor="white")
    axes[1].set_title(
        "Random Forest\nMean Decrease in Impurity (Gini)",
        fontsize=11.5,
        fontweight="bold",
    )
    axes[1].set_xlabel("Gini Importance", fontsize=9.5)
    axes[1].grid(axis="x", linestyle="--", alpha=0.35)

    # Panel 3: Logistic Regression |Standardized Coef| (Top 15)
    p3 = (
        lr_coef_df[lr_coef_df["feature_set"] == "After-SNA (Combined)"]
        .sort_values("abs_coef", ascending=False)
        .head(15)
        .iloc[::-1]
    )
    c3 = [FEATURE_FAMILY_COLORS[get_feature_family(f)] for f in p3["feature"]]
    axes[2].barh(p3["feature"], p3["abs_coef"], color=c3, edgecolor="white")
    axes[2].set_title(
        "Logistic Regression\n|Standardized Coefficient|",
        fontsize=11.5,
        fontweight="bold",
    )
    axes[2].set_xlabel("|Standardized Weight|", fontsize=9.5)
    axes[2].grid(axis="x", linestyle="--", alpha=0.35)

    for ax in axes:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(axis="y", labelsize=9)

    legend_handles = [
        plt.Rectangle((0, 0), 1, 1, color=col, label=fam)
        for fam, col in FEATURE_FAMILY_COLORS.items()
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        ncol=5,
        frameon=True,
        fontsize=9.5,
        bbox_to_anchor=(0.5, 0.99),
    )
    fig.suptitle(
        "Member 9: Top-15 Feature Importance Across Model Families (After-SNA Combined, 41 Features)",
        fontsize=14,
        fontweight="bold",
        y=1.04,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def run_pipeline(
    member8_dir: Path,
    member8_summary_path: Path,
    results_dir: Path,
    output_dir: Path,
    seed: int = 42,
    perm_sample_size: int = 50_000,
    skip_plots: bool = False,
) -> dict:
    t_start = time.perf_counter()
    results_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    train_df, test_df, feature_sets, audit = load_and_validate_data(
        member8_dir, member8_summary_path
    )
    y_train = train_df["label"].to_numpy(dtype=np.int8)
    y_test = test_df["label"].to_numpy(dtype=np.int8)

    records = []
    roc_store = {}
    pr_store = {}
    rf_gini_rows = []
    lr_coef_rows = []
    trained_after_models = {}
    saved_probs = {}

    for fs_name, feat_cols in feature_sets.items():
        print(f"\n{'=' * 70}\nFeature Set: {fs_name} ({len(feat_cols)} features)\n{'=' * 70}")
        X_train = train_df[feat_cols].to_numpy(dtype=np.float32, copy=False)
        X_test = test_df[feat_cols].to_numpy(dtype=np.float32, copy=False)

        models = build_models(seed=seed)
        for model_name, model in models.items():
            t0 = time.perf_counter()
            model.fit(X_train, y_train)
            train_time = time.perf_counter() - t0

            t1 = time.perf_counter()
            y_prob_test = model.predict_proba(X_test)[:, 1]
            pred_time = time.perf_counter() - t1

            y_prob_train = model.predict_proba(X_train)[:, 1]
            test_metrics = evaluate_predictions(y_test, y_prob_test)
            train_auc = float(roc_auc_score(y_train, y_prob_train))
            train_f1 = float(f1_score(y_train, (y_prob_train >= 0.5).astype(np.int8)))

            rec = {
                "feature_set": fs_name,
                "num_features": len(feat_cols),
                "model": model_name,
                **test_metrics,
                "train_roc_auc": train_auc,
                "train_f1": train_f1,
                "overfit_gap_auc": float(train_auc - test_metrics["roc_auc"]),
                "train_time_sec": round(train_time, 2),
                "predict_time_sec": round(pred_time, 2),
            }
            records.append(rec)
            print(
                f"  [{model_name:19s}] Acc={rec['accuracy']:.5f} | F1={rec['f1']:.5f} | "
                f"ROC-AUC={rec['roc_auc']:.5f} | PR-AUC={rec['pr_auc']:.5f} | "
                f"Gap={rec['overfit_gap_auc']:+.5f} | Time={train_time:.1f}s"
            )

            # Store curve points (downsampled cleanly to <= 2000 points for crisp fast plotting)
            if fs_name in {"Before-SNA", "After-SNA (Combined)"} or (
                fs_name == "Graph-Only" and model_name == "Gradient Boosting"
            ):
                fpr, tpr, _ = roc_curve(y_test, y_prob_test)
                step = max(1, len(fpr) // 2000)
                roc_store[(fs_name, model_name)] = (
                    fpr[::step],
                    tpr[::step],
                    test_metrics["roc_auc"],
                )
                prec, rec_curve, _ = precision_recall_curve(y_test, y_prob_test)
                step_pr = max(1, len(prec) // 2000)
                pr_store[(fs_name, model_name)] = (
                    prec[::step_pr],
                    rec_curve[::step_pr],
                    test_metrics["pr_auc"],
                )

            # Extract native feature importances for After-SNA & Graph-Only
            if fs_name in {"After-SNA (Combined)", "Graph-Only"}:
                if model_name == "Random Forest":
                    for fname, imp in zip(feat_cols, model.feature_importances_):
                        rf_gini_rows.append(
                            {
                                "feature_set": fs_name,
                                "feature": fname,
                                "feature_family": get_feature_family(fname),
                                "gini_importance": float(imp),
                            }
                        )
                elif model_name == "Logistic Regression":
                    coefs = model.named_steps["clf"].coef_[0]
                    for fname, cval in zip(feat_cols, coefs):
                        lr_coef_rows.append(
                            {
                                "feature_set": fs_name,
                                "feature": fname,
                                "feature_family": get_feature_family(fname),
                                "standardized_coef": float(cval),
                                "abs_coef": float(abs(cval)),
                            }
                        )

            if fs_name == "After-SNA (Combined)":
                trained_after_models[model_name] = model
            if model_name == "Gradient Boosting" and fs_name in {
                "Before-SNA",
                "Graph-Only",
                "After-SNA (Combined)",
            }:
                saved_probs[(fs_name, model_name)] = y_prob_test.astype(np.float32)

            # Keep best Before-SNA and After-SNA model objects if needed
            if fs_name == "Before-SNA" and model_name == "Gradient Boosting":
                best_before_model = model

    metrics_df = pd.DataFrame(records)
    metrics_df.to_csv(results_dir / "model_comparison.csv", index=False)

    # Compute Before-SNA vs. After-SNA (Combined) and Graph-Only deltas
    delta_rows = []
    for m_name in ["Logistic Regression", "Random Forest", "Gradient Boosting"]:
        b = metrics_df[
            (metrics_df["feature_set"] == "Before-SNA") & (metrics_df["model"] == m_name)
        ].iloc[0]
        g = metrics_df[
            (metrics_df["feature_set"] == "Graph-Only") & (metrics_df["model"] == m_name)
        ].iloc[0]
        a = metrics_df[
            (metrics_df["feature_set"] == "After-SNA (Combined)") & (metrics_df["model"] == m_name)
        ].iloc[0]
        delta_rows.append(
            {
                "model": m_name,
                "before_accuracy": b["accuracy"],
                "after_accuracy": a["accuracy"],
                "delta_accuracy": a["accuracy"] - b["accuracy"],
                "before_f1": b["f1"],
                "after_f1": a["f1"],
                "delta_f1": a["f1"] - b["f1"],
                "before_roc_auc": b["roc_auc"],
                "graph_only_roc_auc": g["roc_auc"],
                "after_roc_auc": a["roc_auc"],
                "delta_roc_auc": a["roc_auc"] - b["roc_auc"],
                "before_pr_auc": b["pr_auc"],
                "after_pr_auc": a["pr_auc"],
                "delta_pr_auc": a["pr_auc"] - b["pr_auc"],
                "before_errors": int(b["fp"] + b["fn"]),
                "after_errors": int(a["fp"] + a["fn"]),
                "error_reduction_pct": float(
                    (1.0 - (a["fp"] + a["fn"]) / (b["fp"] + b["fn"])) * 100.0
                ),
            }
        )
    deltas_df = pd.DataFrame(delta_rows)
    deltas_df.to_csv(results_dir / "before_after_deltas.csv", index=False)

    # Select best overall model on After-SNA (Combined) by ROC-AUC, tie-break PR-AUC, F1
    after_df = metrics_df[metrics_df["feature_set"] == "After-SNA (Combined)"].sort_values(
        by=["roc_auc", "pr_auc", "f1"], ascending=False
    )
    best_row = after_df.iloc[0]
    best_model_name = str(best_row["model"])
    print(
        f"\nSelected Best Model: {best_model_name} on After-SNA (Combined) "
        f"(ROC-AUC={best_row['roc_auc']:.5f}, PR-AUC={best_row['pr_auc']:.5f}, F1={best_row['f1']:.5f})"
    )

    # Permutation Importance on stratified test sample for all 3 After-SNA models
    print(
        f"\nComputing Permutation Importance (n_sample={perm_sample_size:,}, n_repeats=5) "
        "across all 3 After-SNA models..."
    )
    rng = np.random.default_rng(seed)
    pos_idx = np.where(y_test == 1)[0]
    neg_idx = np.where(y_test == 0)[0]
    half = min(perm_sample_size // 2, len(pos_idx), len(neg_idx))
    sample_idx = np.concatenate(
        [
            rng.choice(pos_idx, size=half, replace=False),
            rng.choice(neg_idx, size=half, replace=False),
        ]
    )
    after_feats = feature_sets["After-SNA (Combined)"]
    X_test_perm = test_df.iloc[sample_idx][after_feats].to_numpy(dtype=np.float32)
    y_test_perm = y_test[sample_idx]

    perm_rows = []
    for m_name, model in trained_after_models.items():
        t_p = time.perf_counter()
        perm = permutation_importance(
            model,
            X_test_perm,
            y_test_perm,
            scoring="roc_auc",
            n_repeats=5,
            n_jobs=-1,
            random_state=seed,
        )
        print(f"  Permutation importance for {m_name} done in {time.perf_counter() - t_p:.1f}s")
        for fname, mean_imp, std_imp in zip(
            after_feats, perm.importances_mean, perm.importances_std
        ):
            perm_rows.append(
                {
                    "model": m_name,
                    "feature": fname,
                    "feature_family": get_feature_family(fname),
                    "importance_mean": float(mean_imp),
                    "importance_std": float(std_imp),
                }
            )

    perm_df = pd.DataFrame(perm_rows)
    rf_gini_df = pd.DataFrame(rf_gini_rows)
    lr_coef_df = pd.DataFrame(lr_coef_rows)

    perm_df.to_csv(results_dir / "feature_importance_permutation.csv", index=False)
    rf_gini_df.to_csv(results_dir / "feature_importance_rf_gini.csv", index=False)
    lr_coef_df.to_csv(results_dir / "feature_importance_lr_coef.csv", index=False)

    # Export test predictions & serialized best model for Member 10
    best_model = trained_after_models[best_model_name]
    y_prob_best = best_model.predict_proba(
        test_df[after_feats].to_numpy(dtype=np.float32, copy=False)
    )[:, 1].astype(np.float32)
    y_pred_best = (y_prob_best >= 0.5).astype(np.int8)

    error_type = np.where(
        (y_test == 1) & (y_pred_best == 1),
        "TP",
        np.where(
            (y_test == 0) & (y_pred_best == 0),
            "TN",
            np.where((y_test == 0) & (y_pred_best == 1), "FP", "FN"),
        ),
    )

    pred_out = pd.DataFrame(
        {
            "source": test_df["source"].to_numpy(dtype=np.int64),
            "target": test_df["target"].to_numpy(dtype=np.int64),
            "label": y_test,
            "y_prob_before_gb": saved_probs[("Before-SNA", "Gradient Boosting")],
            "y_pred_before_gb": (
                saved_probs[("Before-SNA", "Gradient Boosting")] >= 0.5
            ).astype(np.int8),
            "y_prob_graph_only_gb": saved_probs[("Graph-Only", "Gradient Boosting")],
            "y_pred_graph_only_gb": (
                saved_probs[("Graph-Only", "Gradient Boosting")] >= 0.5
            ).astype(np.int8),
            "y_prob_after_best": y_prob_best,
            "y_pred_after_best": y_pred_best,
            "error_type": error_type,
        }
    )
    pred_path = output_dir / "test_predictions_member9.csv.gz"
    pred_out.to_csv(pred_path, index=False, compression="gzip")

    joblib.dump(best_model, output_dir / "best_model_after_sna.joblib", compress=3)
    joblib.dump(best_before_model, output_dir / "best_model_before_sna.joblib", compress=3)
    print(f"Saved Member 10 handoff predictions to {pred_path}")

    # Generate diagnostic plots
    if not skip_plots:
        print("\nGenerating diagnostic plots...")
        plot_before_vs_after(metrics_df, results_dir / "before_vs_after_comparison.png")
        plot_roc_curves(roc_store, results_dir / "roc_curves.png")
        plot_pr_curves(pr_store, results_dir / "pr_curves.png")
        plot_confusion_matrices(metrics_df, results_dir / "confusion_matrices.png")
        plot_feature_importance(
            perm_df,
            rf_gini_df,
            lr_coef_df,
            best_model_name,
            results_dir / "feature_importance.png",
        )
        print("All 5 plots saved to", results_dir)

    top_perm = (
        perm_df[perm_df["model"] == best_model_name]
        .sort_values("importance_mean", ascending=False)
        .head(10)
        .to_dict(orient="records")
    )

    summary = {
        "seed": seed,
        "audit": audit,
        "selected_best_model": {
            "model": best_model_name,
            "feature_set": "After-SNA (Combined)",
            "accuracy": float(best_row["accuracy"]),
            "precision": float(best_row["precision"]),
            "recall": float(best_row["recall"]),
            "f1": float(best_row["f1"]),
            "roc_auc": float(best_row["roc_auc"]),
            "pr_auc": float(best_row["pr_auc"]),
            "log_loss": float(best_row["log_loss"]),
            "tn": int(best_row["tn"]),
            "fp": int(best_row["fp"]),
            "fn": int(best_row["fn"]),
            "tp": int(best_row["tp"]),
        },
        "before_vs_after_deltas": delta_rows,
        "all_model_metrics": records,
        "top_10_permutation_features_best_model": top_perm,
        "runtime_seconds": round(time.perf_counter() - t_start, 2),
    }

    with open(results_dir / "ml_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"\nMember 9 pipeline completed in {summary['runtime_seconds']:.2f}s!")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Member 9 - Machine Learning & Evaluation for Link Prediction"
    )
    parser.add_argument(
        "--member8-dir",
        type=Path,
        default=ROOT / "data" / "processed" / "member8",
    )
    parser.add_argument(
        "--member8-summary",
        type=Path,
        default=ROOT / "results" / "member8" / "feature_summary.json",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=ROOT / "results" / "member9",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "data" / "processed" / "member9",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--perm-sample-size", type=int, default=50_000)
    parser.add_argument("--skip-plots", action="store_true")
    args = parser.parse_args()

    run_pipeline(
        member8_dir=args.member8_dir,
        member8_summary_path=args.member8_summary,
        results_dir=args.results_dir,
        output_dir=args.output_dir,
        seed=args.seed,
        perm_sample_size=args.perm_sample_size,
        skip_plots=args.skip_plots,
    )


if __name__ == "__main__":
    main()
