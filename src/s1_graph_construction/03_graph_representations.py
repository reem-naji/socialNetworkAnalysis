
import csv
import gzip
import json
from pathlib import Path

import igraph as ig
import numpy as np
from scipy.sparse import save_npz


# =========================================================
# 1. PROJECT PATHS
# =========================================================

ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data" / "processed" / "member1"
RESULTS_DIR = ROOT / "results" / "member1"
FIGURES_DIR = ROOT / "figures" / "member1"

DIRECTED_FILE = DATA_DIR / "clean_edges.ncol"
UNDIRECTED_FILE = DATA_DIR / "undirected_edges.ncol"

MATRIX_DIR = DATA_DIR / "matrices"

for directory in [RESULTS_DIR, FIGURES_DIR, MATRIX_DIR]:
    directory.mkdir(parents=True, exist_ok=True)


# =========================================================
# 2. LOAD GRAPHS
# =========================================================

def load_graphs():

    print("Loading directed and undirected graphs...")

    if not DIRECTED_FILE.exists():
        raise FileNotFoundError(DIRECTED_FILE)

    if not UNDIRECTED_FILE.exists():
        raise FileNotFoundError(UNDIRECTED_FILE)

    directed = ig.Graph.Read_Ncol(
        str(DIRECTED_FILE),
        directed=True
    )

    undirected = ig.Graph.Read_Ncol(
        str(UNDIRECTED_FILE),
        directed=False
    )

    if directed.vcount() != undirected.vcount():
        raise ValueError("Graph vertex counts do not match.")

    print(f"Nodes: {directed.vcount():,}")
    print(f"Directed edges: {directed.ecount():,}")
    print(f"Undirected edges: {undirected.ecount():,}")

    return directed, undirected


# =========================================================
# 3. NODE INDEX MAPPING
# =========================================================

def save_node_mapping(graph, filename):

    print(f"\nSaving node mapping: {filename}")

    mapping_path = DATA_DIR / filename
    names = graph.vs["name"]

    # Matrix row/column index -> original Wikipedia user ID
    with gzip.open(
        mapping_path,
        "wt",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "matrix_index",
            "original_user_id"
        ])

        for index, node_id in enumerate(names):
            writer.writerow([index, node_id])

    print(f"Mapping saved: {mapping_path}")

    return mapping_path


# =========================================================
# 4. SPARSE ADJACENCY MATRIX
# =========================================================

def save_sparse_matrix(graph, matrix_filename, mapping_filename):

    print(f"\nGenerating {matrix_filename}...")

    matrix = graph.get_adjacency_sparse().tocsr()
    matrix.sort_indices()

    matrix_path = MATRIX_DIR / matrix_filename

    save_npz(matrix_path, matrix, compressed=True)

    # Actual CSR memory consumption
    sparse_memory = (
        matrix.data.nbytes
        + matrix.indices.nbytes
        + matrix.indptr.nbytes
    )

    n = graph.vcount()

    # Theoretical dense matrix memory
    dense_uint8 = n * n * np.dtype(np.uint8).itemsize
    dense_float64 = n * n * np.dtype(np.float64).itemsize

    mapping_path = save_node_mapping(
        graph,
        mapping_filename
    )

    report = {
        "shape": list(matrix.shape),
        "nonzero_entries": int(matrix.nnz),
        "density": float(matrix.nnz / (n * n)),
        "sparse_memory_bytes": int(sparse_memory),
        "dense_uint8_memory_bytes": int(dense_uint8),
        "dense_float64_memory_bytes": int(dense_float64),
        "sparse_matrix_file": str(matrix_path.relative_to(ROOT)),
        "node_mapping_file": str(mapping_path.relative_to(ROOT))
    }

    print(f"Matrix dimensions: {matrix.shape}")
    print(f"Non-zero entries: {matrix.nnz:,}")
    print(f"Sparse memory: {sparse_memory / 1e6:.2f} MB")
    print(f"Dense uint8 memory: {dense_uint8 / 1e12:.2f} TB")
    print(f"Dense float64 memory: {dense_float64 / 1e12:.2f} TB")

    del matrix

    return report


# =========================================================
# 5. FULL DIRECTED ADJACENCY LIST
# =========================================================

def save_adjacency_list(graph):

    print("\nGenerating full directed adjacency list...")

    matrix = graph.get_adjacency_sparse().tocsr()
    names = graph.vs["name"]

    output_path = DATA_DIR / "directed_adjacency_list.txt.gz"

    # CSR stores the outgoing neighbors of each vertex
    with gzip.open(
        output_path,
        "wt",
        encoding="utf-8"
    ) as file:

        file.write("# source_user_id -> outgoing_neighbor_ids\n")

        for i in range(graph.vcount()):

            start = matrix.indptr[i]
            end = matrix.indptr[i + 1]

            neighbors = matrix.indices[start:end]

            neighbor_ids = ",".join(
                names[int(j)] for j in neighbors
            )

            file.write(
                f"{names[i]}\t{neighbor_ids}\n"
            )

    print(f"Full adjacency list saved: {output_path}")

    del matrix

    return output_path


# =========================================================
# 6. SMALL ADJACENCY LIST SAMPLE
# =========================================================

def save_adjacency_sample(graph):

    matrix = graph.get_adjacency_sparse().tocsr()
    names = graph.vs["name"]

    # Find the 20 users with the highest outgoing degree
    out_degree = np.diff(matrix.indptr)

    top_indices = np.argpartition(
        out_degree, -20
    )[-20:]

    top_indices = top_indices[
        np.argsort(out_degree[top_indices])[::-1]
    ]

    sample_path = RESULTS_DIR / "adjacency_list_sample.txt"

    with sample_path.open("w", encoding="utf-8") as file:

        for index in top_indices:

            start = matrix.indptr[index]
            end = matrix.indptr[index + 1]

            neighbors = matrix.indices[start:end]

            neighbor_ids = [
                names[int(j)] for j in neighbors
            ]

            file.write(
                f"{names[index]} -> {', '.join(neighbor_ids)}\n"
            )

    print(f"Adjacency sample saved: {sample_path}")

    del matrix, out_degree


# =========================================================
# 7. MAIN
# =========================================================

def main():

    print("=" * 60)
    print("GRAPH REPRESENTATIONS")
    print("=" * 60)

    directed, undirected = load_graphs()

    save_adjacency_list(directed)

    save_adjacency_sample(directed)

    directed_report = save_sparse_matrix(
        directed,
        "directed_adjacency_matrix.npz",
        "directed_node_mapping.csv.gz"
    )

    undirected_report = save_sparse_matrix(
        undirected,
        "undirected_adjacency_matrix.npz",
        "undirected_node_mapping.csv.gz"
    )

    report = {
        "directed_graph": directed_report,
        "undirected_graph": undirected_report
    }

    report_path = RESULTS_DIR / "representation_report.json"

    report_path.write_text(
        json.dumps(report, indent=4),
        encoding="utf-8"
    )

    print("\n" + "=" * 60)
    print("GRAPH REPRESENTATIONS COMPLETED")
    print("=" * 60)

    print(f"Report saved: {report_path}")


if __name__ == "__main__":
    main()
