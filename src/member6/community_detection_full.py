import random
from pathlib import Path

import igraph as ig
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

N_RUNS = 3   
TOP_K = 20  

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results" / "member6" 
FIGURES = ROOT / "results" / "member6" 
RESULTS.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)

# 1. Load undirected graph 
g = ig.Graph.Read_Ncol(
    str(ROOT / "data" / "processed" / "member1" / "undirected_edges.ncol"),
    directed=False
)
g.simplify(multiple=True, loops=True)
print("Nodes:", g.vcount(), "| Edges:", g.ecount())

# 2. Community detection 
ig.set_random_number_generator(random)

algorithms = {
    "Louvain": lambda: g.community_multilevel(),
    "Leiden": lambda: g.community_leiden(
        objective_function="modularity", n_iterations=-1
    ),
}

results, rows = {}, []

for name, run in algorithms.items():
    runs = []
    for seed in range(N_RUNS):
        random.seed(seed)
        runs.append(run())
        print(f"{name}: run {seed + 1}/{N_RUNS} done")

    scores = [g.modularity(r.membership) for r in runs]
    best = runs[int(np.argmax(scores))]
    results[name] = best

    rows.append({
        "Algorithm": name,
        "Modularity": max(scores),
        "Mean Modularity": np.mean(scores),
        "Communities": len(best.sizes()),
        "Largest Community": max(best.sizes()),
        "Smallest Community": min(best.sizes()),
    })

comparison = pd.DataFrame(rows)
print("\n", comparison.to_string(index=False))
comparison.to_csv(RESULTS / "algorithm_comparison.csv", index=False)

nmi = ig.compare_communities(
    results["Louvain"].membership, results["Leiden"].membership, method="nmi"
)
print("NMI:", round(nmi, 4))

# 3. Select best algorithm and save node communities
best_name = comparison.loc[comparison["Modularity"].idxmax(), "Algorithm"]
membership = np.array(results[best_name].membership)
sizes = np.bincount(membership)
Q = g.modularity(membership.tolist())
print(f"\nBest: {best_name} | Q = {Q:.4f} | Communities = {len(sizes):,}")

names = np.array(g.vs["name"])
pd.DataFrame({"original_user_id": names, "community": membership}) \
    .to_csv(RESULTS / "node_communities.csv", index=False)

# 4. Analyze all communities 
k = len(sizes)
degrees = np.array(g.degree())
edges = np.array(g.get_edgelist())
a, b = membership[edges[:, 0]], membership[edges[:, 1]]

internal = np.bincount(a[a == b], minlength=k)
external = np.bincount(membership, weights=degrees, minlength=k) - 2 * internal

# Edges between different communities
cross = a != b
pairs = pd.DataFrame({
    "a": np.minimum(a[cross], b[cross]),
    "b": np.maximum(a[cross], b[cross]),
}).value_counts().reset_index(name="weight")

community_links = (
    np.bincount(pairs["a"], minlength=k) + np.bincount(pairs["b"], minlength=k)
)

density = internal / np.maximum(sizes * (sizes - 1) / 2, 1)

nodes = pd.DataFrame({"c": membership, "degree": degrees, "name": names})
top_node = nodes.loc[nodes.groupby("c")["degree"].idxmax()] \
    .set_index("c")["name"].sort_index()

analysis = pd.DataFrame({
    "Community": np.arange(k),
    "Size": sizes,
    "Internal Edges": internal,
    "External Edges": external.astype(int),
    "community_links": community_links,
    "Density": density,
    "Top Node": top_node.values,
}).sort_values("Size", ascending=False)

print("\nTop 20 Communities:")
print(analysis.head(20).to_string(index=False))
analysis.to_csv(RESULTS / "community_analysis.csv", index=False)

# 5. Visualization
top_ids = analysis["Community"].head(TOP_K).to_numpy()
index_of = {int(c): i for i, c in enumerate(top_ids)}

top_pairs = pairs[pairs["a"].isin(top_ids) & pairs["b"].isin(top_ids)]
width = np.log1p(top_pairs["weight"].to_numpy())

cg = ig.Graph(
    n=TOP_K,
    edges=[(index_of[x], index_of[y]) for x, y in zip(top_pairs["a"], top_pairs["b"])],
)
random.seed(0)
pos = np.array(cg.layout("fr", weights=width.tolist()).coords)
top_sizes = sizes[top_ids]

fig, ax = plt.subplots(figsize=(12, 12))

for (i, j), w in zip(cg.get_edgelist(), width):
    ax.plot(pos[[i, j], 0], pos[[i, j], 1], color="gray", alpha=0.4,
            linewidth=0.5 + 6 * w / width.max(), zorder=1)

ax.scatter(pos[:, 0], pos[:, 1], c=plt.cm.tab20.colors[:TOP_K],
           s=700 + 4000 * np.sqrt(top_sizes / top_sizes.max()),
           edgecolors="black", linewidths=0.6, zorder=2)

for p, c, n in zip(pos, top_ids, top_sizes):
    ax.annotate(f"#{c}\n{n:,}", p, ha="center", va="center",
                fontsize=9, fontweight="bold", zorder=3)

ax.set_title(f"{TOP_K} Largest Communities\n{best_name} | Q = {Q:.3f}",
             fontsize=14, fontweight="bold")
ax.axis("off")
plt.savefig(FIGURES / "network_communities.png", dpi=200, bbox_inches="tight")
plt.close()
