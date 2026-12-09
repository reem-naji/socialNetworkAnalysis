
import csv
from pathlib import Path
import igraph as ig

ROOT = Path(__file__).resolve().parents[2]

UNDIRECTED_FILE = ROOT / "data/processed/member1/undirected_edges.ncol"
NODE_FILE = ROOT / "data/processed/member3/subgraph_4000_node_ids.csv"
OUTPUT_FILE = ROOT / "data/wikitalk_subgraph_4000.csv"

print("Loading selected node IDs...")

with open(NODE_FILE, newline="", encoding="utf-8") as f:
    selected_ids = {
        row["original_user_id"]
        for row in csv.DictReader(f)
    }

if len(selected_ids) != 4000:
    raise ValueError(f"Expected 4000 unique IDs, found {len(selected_ids)}")

print("Loading undirected graph...")

graph = ig.Graph.Read_Ncol(
    str(UNDIRECTED_FILE),
    directed=False
)

print("Selecting induced subgraph...")

selected_vertices = graph.vs.select(name_in=list(selected_ids))
subgraph = graph.subgraph(selected_vertices)

if subgraph.vcount() != 4000:
    raise ValueError(
        f"Expected 4000 nodes, found {subgraph.vcount()}"
    )

subgraph.simplify(multiple=True, loops=True)

OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

with open(OUTPUT_FILE, "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["source", "target"])

    for edge in subgraph.es:
        writer.writerow([
            subgraph.vs[edge.source]["name"],
            subgraph.vs[edge.target]["name"]
        ])

print("\nShared subgraph exported successfully.")
print(f"Nodes: {subgraph.vcount():,}")
print(f"Undirected edges: {subgraph.ecount():,}")
print(f"Connected components: {len(subgraph.connected_components())}")
print(f"Output: {OUTPUT_FILE}")

