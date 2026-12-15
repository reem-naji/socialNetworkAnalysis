
import json
import csv
from pathlib import Path

import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[2]

REPORT = ROOT / "results/member1/representation_report.json"
RESULTS = ROOT / "results/member1"
FIGURES = ROOT / "figures/member1"

FIGURES.mkdir(parents=True, exist_ok=True)


def format_memory(value):

    if value >= 1e12:
        return f"{value / 1e12:.2f} TB"

    if value >= 1e6:
        return f"{value / 1e6:.2f} MB"

    return f"{value / 1e3:.2f} KB"


def main():

    with REPORT.open(encoding="utf-8") as file:
        report = json.load(file)

    rows = []

    for graph_name in ["directed_graph", "undirected_graph"]:

        data = report[graph_name]

        sparse = data["sparse_memory_bytes"]
        dense_uint8 = data["dense_uint8_memory_bytes"]
        dense_float64 = data["dense_float64_memory_bytes"]

        rows.append({
            "graph": graph_name.replace("_graph", ""),
            "sparse_csr_MB": sparse / 1e6,
            "dense_uint8_TB": dense_uint8 / 1e12,
            "dense_float64_TB": dense_float64 / 1e12,
            "sparse_saving_vs_uint8_percent":
                (1 - sparse / dense_uint8) * 100,
            "uint8_memory_factor": dense_uint8 / sparse
        })

    # Save comparison table
    csv_path = RESULTS / "memory_comparison.csv"

    with csv_path.open(
        "w", newline="", encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=rows[0].keys()
        )

        writer.writeheader()
        writer.writerows(rows)

    # Prepare chart
    labels = [
        "Directed CSR",
        "Directed Dense uint8",
        "Directed Dense float64",
        "Undirected CSR",
        "Undirected Dense uint8",
        "Undirected Dense float64"
    ]

    values = [
        rows[0]["sparse_csr_MB"] * 1e6,
        rows[0]["dense_uint8_TB"] * 1e12,
        rows[0]["dense_float64_TB"] * 1e12,
        rows[1]["sparse_csr_MB"] * 1e6,
        rows[1]["dense_uint8_TB"] * 1e12,
        rows[1]["dense_float64_TB"] * 1e12
    ]

    fig, ax = plt.subplots(figsize=(12, 6))

    bars = ax.bar(labels, values)

    ax.set_yscale("log")
    ax.set_ylabel("Memory consumption (bytes, logarithmic scale)")
    ax.set_title(
        "Sparse vs Dense Adjacency Matrix Memory Comparison"
    )

    ax.tick_params(axis="x", rotation=20)

    for bar, value in zip(bars, values):

        ax.annotate(
            format_memory(value),
            (bar.get_x() + bar.get_width() / 2, value),
            xytext=(0, 5),
            textcoords="offset points",
            ha="center",
            fontsize=8
        )

    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()

    output = FIGURES / "memory_comparison.png"

    fig.savefig(output, dpi=300)
    plt.close(fig)

    print("Memory comparison completed!")
    print(f"CSV: {csv_path}")
    print(f"Figure: {output}")

    for row in rows:
        print(
            f"\n{row['graph'].upper()}: "
            f"{row['uint8_memory_factor']:,.0f}x "
            "memory difference"
        )


if __name__ == "__main__":
    main()
