
import json
from pathlib import Path

import igraph as ig


# =====================================================
# 1. PATHS
# =====================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

PROCESSED_DIR = (
    PROJECT_ROOT / "data" / "processed" / "member1"
)

RESULTS_DIR = PROJECT_ROOT / "results" / "member1"

CLEANED_FILE = PROCESSED_DIR / "clean_edges.ncol"

UNDIRECTED_FILE = PROCESSED_DIR / "undirected_edges.ncol"

REPORT_FILE = RESULTS_DIR / "graph_preparation_report.json"


# =====================================================
# 2. LOAD DIRECTED GRAPH
# =====================================================

def load_directed_graph():

    if not CLEANED_FILE.exists():
        raise FileNotFoundError(
            f"Cleaned dataset not found: {CLEANED_FILE}"
        )

    print("Loading cleaned directed graph...")

    graph = ig.Graph.Read_Ncol(
        str(CLEANED_FILE),
        directed=True
    )

    if "name" not in graph.vs.attributes():
        raise RuntimeError("Original node IDs were not preserved.")

    print(f"Directed nodes: {graph.vcount():,}")
    print(f"Directed edges: {graph.ecount():,}")

    return graph


# =====================================================
# 3. CREATE UNDIRECTED GRAPH
# =====================================================

def create_undirected_graph(directed_graph):

    print("\nCreating undirected graph...")

    # Collapse A -> B and B -> A into one edge
    undirected_graph = directed_graph.as_undirected(
        mode="collapse"
    )

    # Ensure no multiple edges or loops
    undirected_graph.simplify(
        multiple=True,
        loops=True
    )

    print(f"Undirected nodes: {undirected_graph.vcount():,}")
    print(f"Undirected edges: {undirected_graph.ecount():,}")

    return undirected_graph


# =====================================================
# 4. VALIDATE BOTH GRAPHS
# =====================================================

def validate_graphs(directed, undirected):

    assert directed.is_directed()
    assert not undirected.is_directed()

    assert directed.vcount() == undirected.vcount()

    assert "name" in directed.vs.attributes()
    assert "name" in undirected.vs.attributes()

    assert not undirected.has_multiple()
    assert not any(undirected.is_loop())

    print("\nGraph validation passed!")


# =====================================================
# 5. SAVE UNDIRECTED GRAPH
# =====================================================

def save_undirected_graph(graph):

    PROCESSED_DIR.mkdir(
        parents=True, exist_ok=True
    )

    graph.write_ncol(
        str(UNDIRECTED_FILE),
        names="name",
        weights=None
    )

    print(f"\nUndirected graph saved: {UNDIRECTED_FILE}")


# =====================================================
# 6. GENERATE REPORT
# =====================================================

def generate_report(directed, undirected):

    report = {
        "directed_graph": {
            "nodes": directed.vcount(),
            "edges": directed.ecount(),
            "is_directed": directed.is_directed()
        },

        "undirected_graph": {
            "nodes": undirected.vcount(),
            "edges": undirected.ecount(),
            "is_directed": undirected.is_directed()
        },

        "conversion": "collapse",

        "original_node_ids_preserved": True
    }

    RESULTS_DIR.mkdir(
        parents=True, exist_ok=True
    )

    REPORT_FILE.write_text(
        json.dumps(report, indent=4),
        encoding="utf-8"
    )

    print(f"Report saved: {REPORT_FILE}")


# =====================================================
# 7. MAIN
# =====================================================

def main():

    print("=" * 55)
    print("DIRECTED & UNDIRECTED GRAPH PREPARATION")
    print("=" * 55)

    directed_graph = load_directed_graph()

    undirected_graph = create_undirected_graph(
        directed_graph
    )

    validate_graphs(
        directed_graph,
        undirected_graph
    )

    save_undirected_graph(undirected_graph)

    generate_report(
        directed_graph,
        undirected_graph
    )

    print("\nGRAPH PREPARATION COMPLETED SUCCESSFULLY!")


if __name__ == "__main__":
    main()
