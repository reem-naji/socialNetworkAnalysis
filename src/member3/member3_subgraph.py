import csv
import json
import random
import gc
from pathlib import Path

import igraph as ig

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "processed" / "member1"
OUT = ROOT / "data" / "processed" / "member3"
RESULTS = ROOT / "results" / "member3"

OUT.mkdir(parents=True, exist_ok=True)
RESULTS.mkdir(parents=True, exist_ok=True)

DIRECTED_FILE = DATA / "clean_edges.ncol"
UNDIRECTED_FILE = DATA / "undirected_edges.ncol"

print("=" * 60)
print("MEMBER 3 - 2 CORE, LCC AND SEEDED BFS")
print("=" * 60)

# 1. Load undirected graph
print("\n[1/6] Loading undirected graph...")
if not UNDIRECTED_FILE.exists():
    raise FileNotFoundError(UNDIRECTED_FILE)

graph = ig.Graph.Read_Ncol(str(UNDIRECTED_FILE), directed=False)
print(f"Nodes: {graph.vcount():,}")
print(f"Edges: {graph.ecount():,}")

# 2. Extract 2-core
print("\n[2/6] Extracting 2-core...")
core = graph.k_core(2)
print(f"2-core nodes: {core.vcount():,}")
print(f"2-core edges: {core.ecount():,}")
core_node_count = core.vcount()

core.write_ncol(str(OUT / "2core_edges.ncol"), names="name", weights=None)

del graph
gc.collect()

# 3. Largest connected component
print("\n[3/6] Finding largest connected component...")
components = core.connected_components()
lcc = components.giant()
del components, core
gc.collect()

print(f"LCC nodes: {lcc.vcount():,}")
print(f"LCC edges: {lcc.ecount():,}")

lcc.write_ncol(
    str(OUT / "2core_largest_component.ncol"),
    names="name",
    weights=None
)

# 4. Compare five deterministic BFS seeds
print("\n[4/6] Comparing five moderately connected BFS seeds...")

rng = random.Random(42)

degrees = lcc.degree()

# Select candidate nodes with degree 3 or 4
candidate_indices = [
    i for i, degree in enumerate(degrees)
    if 3 <= degree <= 4
]

if len(candidate_indices) < 5:
    raise ValueError("Not enough candidate seeds with degree 3 or 4.")

seed_indices = rng.sample(candidate_indices, 5)

print(f"Eligible seed candidates: {len(candidate_indices):,}")

comparison = []
bfs_results = []

for number, seed_index in enumerate(seed_indices, start=1):
    seed_id = lcc.vs[seed_index]["name"]
    print(f"  Seed {number}/5: original ID {seed_id}")

    order = lcc.bfs(seed_index, mode="all")[0]

    if len(order) < 4000:
        raise ValueError(f"BFS from seed {seed_id} reached fewer than 4000 nodes.")

    selected_indices = order[:4000]
    subgraph = lcc.induced_subgraph(selected_indices)

    n = subgraph.vcount()
    m = subgraph.ecount()
    density = (2 * m / (n * (n - 1))) if n > 1 else 0
    avg_degree = (2 * m / n) if n else 0

    comparison.append({
        "seed_original_id": str(seed_id),
        "nodes": n,
        "undirected_edges": m,
        "density": density,
        "average_degree": avg_degree,
        "connected_components": len(subgraph.connected_components())
    })

    bfs_results.append((seed_id, selected_indices))
    del subgraph

with open(RESULTS / "seed_comparison.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=list(comparison[0].keys()))
    writer.writeheader()
    writer.writerows(comparison)

# 5. Select first moderately connected seed as final subgraph
print("\n[5/6] Exporting final 4,000-node subgraph...")
final_seed, final_indices = bfs_results[0]
final_names = [lcc.vs[i]["name"] for i in final_indices]
final_name_set = set(final_names)

with open(OUT / "subgraph_4000_node_ids.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["original_user_id"])
    writer.writerows([[node_id] for node_id in final_names])

# Load original directed graph and retain only selected nodes/edges
print("Loading directed graph for edge export...")
directed = ig.Graph.Read_Ncol(str(DIRECTED_FILE), directed=True)
selected_vertices = directed.vs.select(name_in=list(final_name_set))
directed_subgraph = directed.subgraph(selected_vertices)

with open(OUT / "subgraph_4000_directed_edges.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["source", "target"])
    for edge in directed_subgraph.es:
        writer.writerow([
            directed_subgraph.vs[edge.source]["name"],
            directed_subgraph.vs[edge.target]["name"]
        ])

# 6. Validation and report
actual_nodes = len(final_names)
actual_unique = len(set(final_names))
edge_count = directed_subgraph.ecount()

if actual_nodes != 4000 or actual_unique != 4000:
    raise ValueError("Final node list validation failed.")

if directed_subgraph.vcount() != 4000:
    raise ValueError(
        f"Directed induced graph has {directed_subgraph.vcount()} vertices, expected 4000."
    )

report = {
    "method": "2-core -> largest connected component -> seeded BFS",
    "random_seed_for_seed_selection": 42,
    "final_bfs_seed_original_id": str(final_seed),
    "original_graph_nodes": 2394385,
    "original_undirected_edges": 4659565,
    "two_core_edges_file": "data/processed/member3/2core_edges.ncol",
    "two_core_node_count": core_node_count,
    "largest_component_node_count": lcc.vcount(),
    "largest_component_edge_count": lcc.ecount(),
    "final_subgraph_nodes": actual_nodes,
    "unique_original_node_ids": actual_unique,
    "final_directed_edge_count": edge_count,
    "seed_selection_criterion": "LCC nodes with undirected degree 3 or 4",
    "final_seed_degree": int(lcc.degree(lcc.vs.find(name=str(final_seed)).index)),
    "seed_comparison": comparison,
    "outputs": [
        "data/processed/member3/2core_edges.ncol",
        "data/processed/member3/2core_largest_component.ncol",
        "data/processed/member3/subgraph_4000_node_ids.csv",
        "data/processed/member3/subgraph_4000_directed_edges.csv",
        "results/member3/seed_comparison.csv"
    ]
}

with open(RESULTS / "member3_report.json", "w", encoding="utf-8") as f:
    json.dump(report, f, indent=2)

print("\n" + "=" * 60)
print("MEMBER 3 COMPLETED")
print(f"2-core nodes: {core_node_count:,}")
print(f"LCC nodes: {lcc.vcount():,}")
print(f"Final nodes: {actual_nodes:,}")
print(f"Final directed edges: {edge_count:,}")
print(f"Final BFS seed: {final_seed}")
print(f"Files saved in: {OUT}")
print(f"Report saved in: {RESULTS}")
print("=" * 60)
