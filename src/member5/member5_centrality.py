"""
Member 5 - Centrality Analysis
Input : data/processed/member3/subgraph_4000_directed_edges.csv  (header: source,target; original user IDs)
Graphs: directed graph   -> in-degree, out-degree, PageRank
        undirected graph -> betweenness, closeness, clustering coefficient
Output: src/member5/output/  (CSV tables + PNG plots)
Run   : python src/member5/member5_centrality.py        (from the project root)
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import networkx as nx
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ------------------------------------------------------------------ settings
ROOT = Path(__file__).resolve().parents[2]            # project root (script is in src/member5/)
EDGE_FILE = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data/processed/member3/subgraph_4000_directed_edges.csv"
OUT_DIR = Path(__file__).resolve().parent / "output"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
BETWEENNESS_K = None        # betweenness is APPROXIMATED from k=1000 sampled source nodes (seed=42). Set None for exact.
MIN_DEGREE_CLUSTERING = 10  # clustering top-10 ignores tiny nodes (clustering=1.0 is trivial for degree 2-3)


def load_graphs(path):
    """Read the edge list; return (directed graph, undirected projection), original IDs kept."""
    edges = pd.read_csv(path)
    n_raw = len(edges)
    edges = edges.drop_duplicates()
    edges = edges[edges["source"] != edges["target"]]
    print(f"Edges read: {n_raw} | after removing duplicates/self-loops: {len(edges)}")
    D = nx.from_pandas_edgelist(edges, "source", "target", create_using=nx.DiGraph())
    U = D.to_undirected()                              # a pair connected in either direction = one edge
    return D, U


def compute_centrality(D, U, betweenness_k=BETWEENNESS_K):
    """One row per node (original ID). Reusable by Member 8: pass the TRAIN graphs (test edges removed)."""
    k = None if betweenness_k is None or betweenness_k >= U.number_of_nodes() else betweenness_k
    df = pd.DataFrame({"node": list(D.nodes())})
    df["in_degree"] = df["node"].map(dict(D.in_degree()))
    df["out_degree"] = df["node"].map(dict(D.out_degree()))
    df["total_degree"] = df["in_degree"] + df["out_degree"]
    df["pagerank"] = df["node"].map(nx.pagerank(D, alpha=0.85))                       # directed
    df["betweenness"] = df["node"].map(nx.betweenness_centrality(U, k=k, seed=SEED))  # undirected
    df["closeness"] = df["node"].map(nx.closeness_centrality(U))                      # undirected
    df["clustering"] = df["node"].map(nx.clustering(U))                               # undirected
    df["undirected_degree"] = df["node"].map(dict(U.degree()))   # used only to filter the clustering top-10
    return df


if __name__ == "__main__":
    # ---------------------------------------------------------- 1. load + connectivity check
    D, U = load_graphs(EDGE_FILE)
    n = U.number_of_nodes()
    wcc = nx.number_weakly_connected_components(D)
    scc = nx.number_strongly_connected_components(D)
    print(f"Nodes: {n} | Directed edges: {D.number_of_edges()} | Undirected edges: {U.number_of_edges()}")
    print(f"Weakly connected components: {wcc} | Strongly connected components: {scc}")
    if not nx.is_connected(U):
        # Safe handling: betweenness/clustering are fine on disconnected graphs; NetworkX closeness
        # uses the Wasserman-Faust correction. All nodes are kept, so we only warn.
        print("WARNING: undirected projection is NOT connected; closeness uses the Wasserman-Faust correction.")
    if BETWEENNESS_K is not None and BETWEENNESS_K < n:
        print(f"NOTE: betweenness is approximated (k={BETWEENNESS_K} sampled nodes, seed={SEED}).")

    # ---------------------------------------------------------- 2. centralities
    df = compute_centrality(D, U)
    df.to_csv(OUT_DIR / "centrality_all_nodes.csv", index=False)

    measures = ["in_degree", "out_degree", "betweenness", "closeness", "pagerank", "clustering"]

    # ---------------------------------------------------------- 3. summary statistics
    summary = df[["total_degree"] + measures].describe().T[["mean", "std", "min", "50%", "max"]]
    summary.to_csv(OUT_DIR / "summary_statistics.csv")
    print("\n=== Summary statistics ===\n", summary.round(5))

    # ---------------------------------------------------------- 4. top-10 tables
    for m in measures:
        pool = df[df["undirected_degree"] >= MIN_DEGREE_CLUSTERING] if m == "clustering" else df
        top = pool.nlargest(10, m)[["node", m]]
        top.to_csv(OUT_DIR / f"top10_{m}.csv", index=False)
        print(f"\n-- Top 10 by {m}" + (f" (nodes with degree >= {MIN_DEGREE_CLUSTERING})" if m == "clustering" else "")
              + " --\n", top.to_string(index=False))

    # Optional combined ranking: average rank over 4 measures. NOT a separate centrality measure.
    rank_cols = ["total_degree", "betweenness", "closeness", "pagerank"]
    df["combined_avg_rank"] = df[rank_cols].rank(ascending=False).mean(axis=1)
    combined = df.nsmallest(10, "combined_avg_rank")[["node", "combined_avg_rank"] + rank_cols]
    combined.to_csv(OUT_DIR / "top10_combined_ranking.csv", index=False)
    print("\n=== Top 10 by combined average rank (not a centrality measure) ===\n", combined.to_string(index=False))

    # ---------------------------------------------------------- 5. distribution plots
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for ax, m in zip(axes.flat, measures):
        ax.hist(df[m], bins=50, color="#4C72B0", edgecolor="white")
        ax.set_title(f"{m} distribution")
        ax.set_xlabel(m)
        ax.set_ylabel("Number of nodes")
        if m != "clustering":
            ax.set_yscale("log")                       # heavy-tailed measures
    plt.tight_layout()
    plt.savefig(OUT_DIR / "centrality_distributions.png", dpi=200)
    plt.close()

    # ---------------------------------------------------------- 6. correlation heatmap (Spearman)
    corr = df[measures].corr(method="spearman")
    corr.to_csv(OUT_DIR / "correlation_matrix.csv")
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(corr.values, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(measures)))
    ax.set_yticks(range(len(measures)))
    ax.set_xticklabels(measures, rotation=45, ha="right")
    ax.set_yticklabels(measures)
    for i in range(len(measures)):
        for j in range(len(measures)):
            v = corr.values[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", color="white" if abs(v) > .6 else "black")
    fig.colorbar(im, label="Spearman correlation")
    ax.set_title("Correlation between centrality measures")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "correlation_heatmap.png", dpi=200)
    plt.close()

    # ---------------------------------------------------------- 7. numbers for the interpretation
    print("\n=== Key numbers ===")
    print(f"Average in/out degree : {df['in_degree'].mean():.2f}")
    print(f"Max in-degree / out-degree : {df['in_degree'].max()} / {df['out_degree'].max()}")
    print(f"Average clustering    : {df['clustering'].mean():.4f} | Transitivity: {nx.transitivity(U):.4f}")
    share = df.nlargest(max(1, n // 100), "betweenness")["betweenness"].sum() / df["betweenness"].sum()
    print(f"Betweenness share of top 1% nodes: {100 * share:.1f}%")
    print(f"\nAll outputs saved in: {OUT_DIR}")