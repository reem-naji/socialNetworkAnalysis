"""
Member 5 - Centrality Analysis on the FULL Wikipedia Talk network (python-igraph)
Input : Member 1's directed edge list (read with Graph.Read_Ncol, original user IDs kept as vertex names)
Graphs: directed graph   -> in-degree, out-degree, PageRank
        undirected graph -> betweenness, closeness, clustering coefficient
        (the undirected graph is derived from the directed one, so both share the SAME vertex order;
         Member 1's undirected file is only used as a consistency check)
Scale : exact for degree, PageRank, clustering. Betweenness and closeness are ESTIMATED by pivot sampling
        (exact versions are infeasible on ~2.4M nodes); fixed seed.
Output: src/member5/output_full/
Run   : python src/member5/member5_centrality_full.py [directed_file] [undirected_file]
"""
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
import igraph as ig
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ------------------------------------------------------------------ settings
ROOT = Path(__file__).resolve().parents[2]
# >>> Copy the two path definitions from Member 1's script (03_graph_representations.py) if these defaults are wrong
DIRECTED_FILE = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data/processed/member1/wikitalk_directed_edges.txt"
UNDIRECTED_FILE = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "data/processed/member1/wikitalk_undirected_edges.txt"
OUT_DIR = Path(__file__).resolve().parent / "output_full"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
BETWEENNESS_K = 1000        # randomly sampled source nodes for betweenness (estimate = sum over sources * n/k)
CLOSENESS_K = 500           # randomly sampled pivots (largest component) for closeness
MIN_DEGREE_CLUSTERING = 10  # clustering top-10 ignores nodes with undirected degree below this
rng = np.random.default_rng(SEED)
T0 = time.time()


def log(msg):
    print(f"[{time.time() - T0:7.0f}s] {msg}", flush=True)


def load_graphs():
    """Read Member 1's directed graph; derive the undirected graph from it (same vertex order)."""
    if not DIRECTED_FILE.exists():
        raise FileNotFoundError(DIRECTED_FILE)
    D = ig.Graph.Read_Ncol(str(DIRECTED_FILE), directed=True)
    n_raw = D.ecount()
    D.simplify(multiple=True, loops=True)              # no-op if Member 1 already removed duplicates/self-loops
    print(f"Directed edges read: {n_raw:,} | after removing duplicates/self-loops: {D.ecount():,}")
    U = D.as_undirected(mode="collapse")               # an edge in either direction = one undirected edge
    node_ids = np.array(D.vs["name"], dtype=np.int64)  # ORIGINAL user IDs
    if UNDIRECTED_FILE.exists():                       # consistency check against Member 1's undirected file
        U1 = ig.Graph.Read_Ncol(str(UNDIRECTED_FILE), directed=False)
        ok = (U1.vcount() == U.vcount()) and (U1.ecount() == U.ecount())
        print(f"Check vs Member 1 undirected file: nodes {U1.vcount():,}, edges {U1.ecount():,} -> {'MATCH' if ok else 'MISMATCH'}")
        if not ok:
            print("WARNING: counts differ from Member 1's undirected file; check how it was built.")
    return D, U, node_ids


def estimate_betweenness(U, k):
    """Pivot sampling: betweenness restricted to k random sources, scaled by n/k, normalized like NetworkX."""
    n = U.vcount()
    sources = rng.choice(n, size=min(k, n), replace=False).tolist()
    raw = np.array(U.betweenness(directed=False, sources=sources)) * n / len(sources)
    return raw * 2.0 / ((n - 1) * (n - 2))


def estimate_closeness(U, giant_members, k, chunk=5):
    """Pivot sampling in the largest component: closeness(v) ~ (Nc-1) / (Nc/k * sum_pivots d(pivot, v))."""
    n = U.vcount()
    nc = len(giant_members)
    pivots = rng.choice(giant_members, size=min(k, nc), replace=False)
    total = np.zeros(n)
    for i in range(0, len(pivots), chunk):
        total += np.array(U.distances(source=pivots[i:i + chunk].tolist()), dtype=np.float64).sum(axis=0)
        if (i // chunk) % 10 == 0:
            log(f"closeness pivots done: {min(i + chunk, len(pivots))}/{len(pivots)}")
    close = np.full(n, np.nan)
    ok = np.zeros(n, dtype=bool)
    ok[giant_members] = True
    ok &= np.isfinite(total) & (total > 0)
    close[ok] = (nc - 1) / (nc / len(pivots) * total[ok])
    return close                                        # NaN outside the largest component


if __name__ == "__main__":
    # ---------------------------------------------------------- 1. load + connectivity
    D, U, node_ids = load_graphs()
    n = U.vcount()
    log(f"graph ready: {n:,} nodes, {D.ecount():,} directed edges, {U.ecount():,} undirected edges")
    wcc = D.connected_components(mode="weak")
    scc = D.connected_components(mode="strong")
    giant_members = np.where(np.array(wcc.membership) == int(np.argmax(wcc.sizes())))[0]
    print(f"Weakly connected components: {len(wcc):,} | Strongly connected components: {len(scc):,}")
    print(f"Largest weak component: {len(giant_members):,} nodes ({100 * len(giant_members) / n:.2f}% of the network)")
    print(f"NOTE: betweenness is ESTIMATED from {BETWEENNESS_K} sampled sources and closeness from {CLOSENESS_K} sampled pivots "
          f"(seed={SEED}); closeness is NaN outside the largest component.")

    # ---------------------------------------------------------- 2. centralities
    df = pd.DataFrame({"node": node_ids})
    df["in_degree"] = D.indegree()
    df["out_degree"] = D.outdegree()
    df["total_degree"] = df["in_degree"] + df["out_degree"]
    df["undirected_degree"] = U.degree()
    log("computing PageRank (directed, exact)")
    df["pagerank"] = D.pagerank(directed=True, damping=0.85)
    log("computing local clustering coefficient (undirected, exact)")
    df["clustering"] = U.transitivity_local_undirected(mode="zero")
    log("estimating betweenness")
    df["betweenness"] = estimate_betweenness(U, BETWEENNESS_K)
    log("estimating closeness")
    df["closeness"] = estimate_closeness(U, giant_members, CLOSENESS_K)
    log("saving centrality table")
    df.to_csv(OUT_DIR / "centrality_all_nodes.csv.gz", index=False, compression="gzip")

    measures = ["in_degree", "out_degree", "betweenness", "closeness", "pagerank", "clustering"]

    # ---------------------------------------------------------- 3. summary statistics
    summary = df[["total_degree"] + measures].describe().T[["mean", "std", "min", "50%", "max"]]
    summary.to_csv(OUT_DIR / "summary_statistics.csv")
    pd.set_option("display.width", 200)
    print("\n=== Summary statistics ===\n", summary.to_string(float_format=lambda v: f"{v:.6g}"))

    # ---------------------------------------------------------- 4. top-10 tables
    for m in measures:
        if m == "clustering":
            pool = df[df["undirected_degree"] >= MIN_DEGREE_CLUSTERING].sort_values(["clustering", "undirected_degree"], ascending=False)
            top = pool.head(10)[["node", "clustering", "undirected_degree"]]
        else:
            top = df.nlargest(10, m)[["node", m]]
        top.to_csv(OUT_DIR / f"top10_{m}.csv", index=False)
        print(f"\n-- Top 10 by {m}" + (f" (nodes with degree >= {MIN_DEGREE_CLUSTERING})" if m == "clustering" else "")
              + " --\n", top.to_string(index=False))

    # Optional combined ranking: average rank over 4 measures. NOT a separate centrality measure.
    rank_cols = ["total_degree", "betweenness", "closeness", "pagerank"]
    df["combined_avg_rank"] = df[rank_cols].rank(ascending=False, na_option="bottom").mean(axis=1)
    combined = df.nsmallest(10, "combined_avg_rank")[["node", "combined_avg_rank"] + rank_cols]
    combined.to_csv(OUT_DIR / "top10_combined_ranking.csv", index=False)
    print("\n=== Top 10 by combined average rank (not a centrality measure) ===\n", combined.to_string(index=False))

    # ---------------------------------------------------------- 5. distribution plots
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for ax, m in zip(axes.flat, measures):
        ax.hist(df[m].dropna(), bins=50, color="#4C72B0", edgecolor="white")
        ax.set_title(f"{m} distribution")
        ax.set_xlabel(m)
        ax.set_ylabel("Number of nodes")
        ax.set_yscale("log")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "centrality_distributions.png", dpi=200)
    plt.close()

    # ---------------------------------------------------------- 6. correlation heatmap (Spearman)
    log("computing Spearman correlations")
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
    share = df.nlargest(max(1, n // 100), "betweenness")["betweenness"].sum() / df["betweenness"].sum()
    print("\n=== Key numbers ===")
    print(f"Nodes: {n:,} | Directed edges: {D.ecount():,} | Undirected edges: {U.ecount():,}")
    print(f"Average in/out degree : {df['in_degree'].mean():.2f}")
    print(f"Max in-degree / out-degree : {df['in_degree'].max()} / {df['out_degree'].max()}")
    print(f"Average clustering    : {df['clustering'].mean():.4f} | Transitivity: {U.transitivity_undirected():.4f}")
    print(f"Betweenness share of top 1% nodes (estimated): {100 * share:.1f}%")
    print(f"\nAll outputs saved in: {OUT_DIR}")