
import json
from pathlib import Path

import igraph as ig
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.sparse import coo_matrix, save_npz


# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    PROJECT_ROOT / "data" / "processed" /
    "member1" / "clean_edges.ncol"
)

OUTPUT_DIR = PROJECT_ROOT / "data" / "processed" / "member1"
RESULTS_DIR = PROJECT_ROOT / "results" / "member1"
FIGURES_DIR = PROJECT_ROOT / "figures" / "member1"

SAMPLE_SIZE = 4000

for folder in [OUTPUT_DIR, RESULTS_DIR, FIGURES_DIR]:
    folder.mkdir(parents=True, exist_ok=True)

if not INPUT_FILE.exists():
    raise FileNotFoundError(f"File not found: {INPUT_FILE}")


# --------------------------------------------------
# 2. Load the directed graph
# --------------------------------------------------

print("Step 1: Loading directed graph...")

graph = ig.Graph.Read_Ncol(
    str(INPUT_FILE),
    names=True,
    weights=False,
    directed=True
)

print(f"Nodes: {graph.vcount():,}")
print(f"Directed edges: {graph.ecount():,}")


# --------------------------------------------------
# 3. Create undirected view for BFS
# --------------------------------------------------

print("\nStep 2: Preparing graph for BFS...")

undirected_graph = graph.as_undirected(
    mode="collapse"
)

degrees = undirected_graph.degree()

start_node = int(np.argmax(degrees))

print(f"Starting node: {graph.vs[start_node]['name']}")
print(f"Starting node degree: {degrees[start_node]}")


# --------------------------------------------------
# 4. BFS traversal
# --------------------------------------------------

print("\nStep 3: Running BFS...")

bfs_order, layers, parents = undirected_graph.bfs(
    start_node,
    mode="all"
)

if len(bfs_order) < SAMPLE_SIZE:
    raise ValueError(
        f"The starting component contains only {len(bfs_order)} "
        f"nodes, fewer than the required {SAMPLE_SIZE}."
    )

selected_vertices = bfs_order[:SAMPLE_SIZE]

print(f"Selected nodes: {len(selected_vertices):,}")


# --------------------------------------------------
# 5. Extract induced directed subgraph
# --------------------------------------------------

print("\nStep 4: Extracting induced subgraph...")

subgraph = graph.induced_subgraph(selected_vertices)

original_ids = [
    graph.vs[index]["name"]
    for index in selected_vertices
]

node_to_index = {
    original_id: index
    for index, original_id in enumerate(original_ids)
}

edges = subgraph.get_edgelist()

sources = [source for source, target in edges]
targets = [target for source, target in edges]

print(f"Internal directed edges: {len(edges):,}")


# --------------------------------------------------
# 6. Build adjacency matrices
# --------------------------------------------------

print("\nStep 5: Building adjacency matrices...")

matrix_shape = (SAMPLE_SIZE, SAMPLE_SIZE)

directed_matrix = coo_matrix(
    (
        np.ones(len(sources), dtype=np.uint8),
        (sources, targets)
    ),
    shape=matrix_shape
).tocsr()

directed_matrix.data[:] = 1

undirected_matrix = directed_matrix.maximum(
    directed_matrix.transpose()
).tocsr()

save_npz(
    OUTPUT_DIR / "sample_4000_directed_matrix.npz",
    directed_matrix
)

save_npz(
    OUTPUT_DIR / "sample_4000_undirected_matrix.npz",
    undirected_matrix
)


# --------------------------------------------------
# 7. Save node IDs and edge list
# --------------------------------------------------

print("\nStep 6: Saving sample data...")

pd.DataFrame({
    "index": range(SAMPLE_SIZE),
    "original_node_id": original_ids
}).to_csv(
    OUTPUT_DIR / "sample_4000_node_ids.csv",
    index=False
)

original_edges = [
    (original_ids[source], original_ids[target])
    for source, target in edges
]

pd.DataFrame(
    original_edges,
    columns=["source", "target"]
).to_csv(
    OUTPUT_DIR / "sample_4000_edges.csv",
    index=False
)


# --------------------------------------------------
# 8. Generate heatmap
# --------------------------------------------------

print("\nStep 7: Generating heatmap...")

dense_matrix = directed_matrix.toarray()

plt.figure(figsize=(12, 10))

plt.imshow(
    dense_matrix,
    cmap="viridis",
    interpolation="nearest",
    aspect="auto"
)

plt.title(
    "Directed Adjacency Matrix - BFS 4,000 Node Subgraph"
)

plt.xlabel("Target Node Index")
plt.ylabel("Source Node Index")

plt.colorbar(
    label="Edge (1 = Connected, 0 = Not Connected)"
)

plt.tight_layout()

plt.savefig(
    FIGURES_DIR / "sample_4000_adjacency_heatmap.png",
    dpi=300
)

plt.close()

del dense_matrix


# --------------------------------------------------
# 9. Calculate memory usage
# --------------------------------------------------

def csr_memory_mb(matrix):
    total_bytes = (
        matrix.data.nbytes
        + matrix.indices.nbytes
        + matrix.indptr.nbytes
    )
    return total_bytes / (1024 ** 2)


directed_memory = csr_memory_mb(directed_matrix)
undirected_memory = csr_memory_mb(undirected_matrix)

dense_uint8_memory = (
    SAMPLE_SIZE * SAMPLE_SIZE
) / (1024 ** 2)


# --------------------------------------------------
# 10. Generate report
# --------------------------------------------------

report = {
    "sampling_method": "Breadth-First Search (BFS)",
    "starting_node": graph.vs[start_node]["name"],
    "starting_node_degree": int(degrees[start_node]),
    "sample_size": SAMPLE_SIZE,
    "original_graph_nodes": graph.vcount(),
    "original_graph_directed_edges": graph.ecount(),
    "subgraph_directed_edges": directed_matrix.nnz,
    "subgraph_undirected_edges": int(
        undirected_matrix.nnz // 2
    ),
    "directed_matrix_shape": list(directed_matrix.shape),
    "undirected_matrix_shape": list(undirected_matrix.shape),
    "directed_density": float(
        directed_matrix.nnz / (SAMPLE_SIZE ** 2)
    ),
    "undirected_density": float(
        undirected_matrix.nnz / (SAMPLE_SIZE ** 2)
    ),
    "directed_csr_memory_mb": directed_memory,
    "undirected_csr_memory_mb": undirected_memory,
    "dense_uint8_memory_mb": dense_uint8_memory
}

with open(
    RESULTS_DIR / "sample_4000_report.json",
    "w"
) as file:
    json.dump(report, file, indent=4)

print("\n========== FINAL REPORT ==========")

for key, value in report.items():
    print(f"{key}: {value}")

print("\nBFS subgraph generated successfully!")
