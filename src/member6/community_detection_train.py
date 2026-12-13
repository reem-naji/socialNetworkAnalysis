import random
from pathlib import Path

import igraph as ig
import numpy as np
import pandas as pd

N_RUNS = 3

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results" / "member6" 
RESULTS.mkdir(parents=True, exist_ok=True)

# 1. Load the training graph 
df = pd.read_csv(ROOT / "data" / "processed" / "member7" / "G_feature_edges.csv.gz")
ids, inverse = np.unique(df[["source", "target"]].to_numpy().ravel(), return_inverse=True)
g = ig.Graph(n=len(ids), edges=inverse.reshape(-1, 2).tolist())
print("Nodes:", g.vcount(), "| Edges:", g.ecount())

# 2. Community detection 
ig.set_random_number_generator(random)

algorithms = {
    "Louvain": lambda: g.community_multilevel(),
    "Leiden": lambda: g.community_leiden(objective_function="modularity", n_iterations=-1),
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
comparison.to_csv(RESULTS / "algorithm_comparison_train.csv", index=False)

# 3. Save the community id of every node 
best_name = comparison.loc[comparison["Modularity"].idxmax(), "Algorithm"]
print("\nBest algorithm:", best_name)

pd.DataFrame({
    "original_user_id": ids,
    "community": results[best_name].membership,
}).to_csv(RESULTS / "node_communities_train.csv", index=False)