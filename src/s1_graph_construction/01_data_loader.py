
import gzip
import json
from pathlib import Path

import igraph as ig


# =========================================================
# 1. PROJECT PATHS
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATASET_CANDIDATES = [
    PROJECT_ROOT / "data" / "wiki-Talk.txt.gz",
    PROJECT_ROOT / "dataset" / "wiki-Talk.txt.gz",
    PROJECT_ROOT / "wiki-Talk.txt.gz",
]

DATASET_PATH = next(
    (path for path in DATASET_CANDIDATES if path.exists()),
    None
)

OUTPUT_DIR = PROJECT_ROOT / "data" / "processed" / "member1"
RESULTS_DIR = PROJECT_ROOT / "results" / "member1"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# =========================================================
# 2. DATASET VALIDATION
# =========================================================

def validate_dataset(dataset_path: Path):

    valid_records = 0
    invalid_records = 0

    temporary_file = OUTPUT_DIR / "validated_edges.tmp"

    print("Reading and validating dataset...")

    opener = gzip.open if dataset_path.suffix == ".gz" else open

    with opener(dataset_path, "rt", encoding="utf-8") as source:
        with temporary_file.open("w", encoding="utf-8") as output:

            for line_number, line in enumerate(source, start=1):

                line = line.strip()

                # Skip empty lines and dataset comments
                if not line or line.startswith("#"):
                    continue

                parts = line.split()

                if len(parts) != 2:
                    invalid_records += 1
                    continue

                try:
                    source_id = int(parts[0])
                    target_id = int(parts[1])

                    if source_id < 0 or target_id < 0:
                        raise ValueError("Negative node ID")

                except ValueError:
                    invalid_records += 1
                    continue

                output.write(f"{source_id} {target_id}\n")
                valid_records += 1

    print(f"Valid records: {valid_records:,}")
    print(f"Invalid records: {invalid_records:,}")

    return temporary_file, valid_records, invalid_records


# =========================================================
# 3. DIRECTED GRAPH CONSTRUCTION
# =========================================================

def build_directed_graph(edge_file: Path):

    print("\nBuilding directed graph...")

    graph = ig.Graph.Read_Ncol(
        str(edge_file),
        directed=True
    )

    if "name" not in graph.vs.attributes():
        raise RuntimeError("Original node IDs were not preserved.")

    print(f"Nodes before cleaning: {graph.vcount():,}")
    print(f"Edges before cleaning: {graph.ecount():,}")

    return graph


# =========================================================
# 4. DUPLICATE EDGES AND SELF-LOOPS
# =========================================================

def clean_graph(graph: ig.Graph):

    edges_before = graph.ecount()

    self_loops = sum(graph.is_loop())

    print(f"\nSelf-loops detected: {self_loops:,}")

    # Remove self-loops and duplicate directed edges
    graph.simplify(
        multiple=True,
        loops=True
    )

    edges_after = graph.ecount()

    duplicates_removed = (
        edges_before - self_loops - edges_after
    )

    print(f"Duplicate edges removed: {duplicates_removed:,}")
    print(f"Edges after cleaning: {edges_after:,}")

    return graph, self_loops, duplicates_removed


# =========================================================
# 5. SAVE CLEANED DATA AND VALIDATION REPORT
# =========================================================

def save_results(
    graph,
    valid_records,
    invalid_records,
    self_loops,
    duplicates_removed
):

    cleaned_file = OUTPUT_DIR / "clean_edges.ncol"

    # Preserve original Wikipedia node IDs as vertex names
    graph.write_ncol(
    str(cleaned_file),
    names="name",
    weights=None
)

    report = {
        "dataset": DATASET_PATH.name,
        "valid_records": valid_records,
        "invalid_records": invalid_records,
        "nodes_after_cleaning": graph.vcount(),
        "edges_before_cleaning": valid_records,
        "self_loops_removed": self_loops,
        "duplicate_edges_removed": duplicates_removed,
        "edges_after_cleaning": graph.ecount(),
        "graph_type": "directed"
    }

    report_file = RESULTS_DIR / "validation_report.json"

    report_file.write_text(
        json.dumps(report, indent=4),
        encoding="utf-8"
    )

    print("\nResults saved successfully.")
    print(f"Cleaned edge list: {cleaned_file}")
    print(f"Validation report: {report_file}")


# =========================================================
# 6. MAIN
# =========================================================

def main():

    if DATASET_PATH is None:
        raise FileNotFoundError(
            "wiki-Talk.txt.gz was not found. "
            "Place it inside dataset/ or the repository root."
        )

    print("=" * 55)
    print("WIKIPEDIA TALK NETWORK - DATA LOADER")
    print("=" * 55)

    temporary_file, valid, invalid = validate_dataset(
        DATASET_PATH
    )

    try:
        graph = build_directed_graph(temporary_file)

        graph, loops, duplicates = clean_graph(graph)

        save_results(
            graph,
            valid,
            invalid,
            loops,
            duplicates
        )

    finally:
        temporary_file.unlink(missing_ok=True)

    print("\n" + "=" * 55)
    print("DATA LOADING AND VALIDATION COMPLETED")
    print("=" * 55)


if __name__ == "__main__":
    main()
