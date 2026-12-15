# Wikipedia Talk Social Network Analysis & Link Prediction

End-to-end Social Network Analysis (SNA) and supervised Link Prediction study on the **SNAP Wikipedia Talk (`wiki-Talk`)** communication network (~2.4M users, ~5.0M directed interactions), structured as a 10-member collaborative pipeline.

The project covers graph representation and memory profiling, full-network structural analysis, subgraph extraction and synthetic-graph comparison (Erdős–Rényi & Barabási–Albert), full-graph centrality analysis, community detection, leakage-free spanning-tree link prediction splitting, Before/After SNA feature engineering, machine learning evaluation, and final validation.

---

## Dataset

- **Source:** [SNAP `wiki-Talk`](https://snap.stanford.edu/data/wiki-Talk.html) (`data/wiki-Talk.txt.gz`)
- **Semantics:** A directed edge `(u, v)` means Wikipedia user `u` edited user `v`'s talk page at least once.
- **Scale:**
  - **Raw directed graph:** `2,394,385` nodes, `5,021,410` directed edges (`0` self-loops).
  - **Undirected simple graph:** `2,394,385` nodes, `4,659,565` undirected edges across `2,555` connected components.
  - **Undirected Largest Connected Component (LCC):** `2,388,953` nodes (`99.77%` of all nodes), `4,656,682` undirected edges (`99.94%` of all edges).

---

## Pipeline Architecture & Data Handoffs

This repository uses **two complementary graph scales** depending on the computational requirements of each stage:

1. **Full-Graph Pipeline (Members 1, 2, 5, 6–10):** Runs directly on the full ~2.4M-node `wiki-Talk` graph (and Member 7's leak-free `G_feature` subgraph) using `python-igraph` and vectorized `NumPy`/`SciPy` operations.
2. **4,000-Node Subgraph Track (Members 3–4):** Extracts a connected 4,000-node subgraph (`2-core -> LCC -> seeded BFS`) to enable exact shortest-path/diameter calculations and direct structural comparisons against matched Erdős–Rényi and Barabási–Albert random graphs.

### Critical Downstream Order (Zero Data Leakage)

For the Link Prediction pipeline (**Members 6–10**), all graph-derived features and community labels **must** be computed strictly on `G_feature_edges.csv.gz` (the 80% feature graph), **never** on the full graph:

```text
wiki-Talk.txt.gz
  └──► Member 7 (80/10/10 Spanning-Tree Split)
         ├──► data/processed/member7/G_feature_edges.csv.gz   (80% edges, 1 connected component)
         │      ├──► Member 6 (Community Detection on G_feature)
         │      └──► Member 8 (Feature Engineering using G_feature + Member 6 communities)
         ├──► data/processed/member7/train_samples.csv.gz     (10% pos + 1:1 neg)
         └──► data/processed/member7/test_samples.csv.gz      (10% pos + 1:1 neg)
                └──► Member 8 ──► Member 9 (ML Models) ──► Member 10 (Validation & Insights)
```

### Stage-by-Stage Data Handoff Table

| Stage | Graph Scale | Primary Inputs | Key Outputs | Downstream Consumers |
| :--- | :--- | :--- | :--- | :--- |
| **Member 1** | Full (~2.4M) | `data/wiki-Talk.txt.gz` | Validated directed/undirected graphs, edge/adj lists, sparse matrix & memory comparison | Members 2, 3, 5, 7 |
| **Member 2** | Full (~2.4M) | `data/wiki-Talk.txt.gz` | Full-graph density, reciprocity, degree distributions, WCC/SCC analysis | Final report |
| **Member 3** | 4,000-node subgraph | `data/wiki-Talk.txt.gz` | `data/wikitalk_subgraph_4000.csv`, `data/processed/member3/*`, `results/member3/member3_report.json` | Member 4 |
| **Member 4** | 4,000-node subgraph | `data/wikitalk_subgraph_4000.csv` | `results/member4/comparison_table.csv`, plots, `reports/member4/Member4_Graph_Properties_Report.pdf` | Final report |
| **Member 5** | Full (~2.4M) | `data/wiki-Talk.txt.gz` | `results/member5/centrality_all_nodes.csv.gz`, top-10 tables, correlation heatmap & plots | Final report (reference) |
| **Member 6** | `G_feature` (~2.39M) | `data/processed/member7/G_feature_edges.csv.gz` | Node-to-community mapping (`community_id`), modularity & community size analysis | Member 8 |
| **Member 7** | Full LCC (~2.39M) | `data/wiki-Talk.txt.gz` | `data/processed/member7/{G_feature_edges,train_samples,test_samples}.csv.gz`, `results/member7/*`, `reports/member7/Member7_Link_Prediction_Split_Report.md` | Members 6, 8, 9, 10 |
| **Member 8** | `G_feature` (~2.39M) | Member 7 outputs + Member 6 community IDs | Before-SNA baseline & After-SNA feature datasets (CN, Jaccard, Adamic-Adar, PA, Same Community, node centralities) | Members 9, 10 |
| **Member 9** | Train/Test splits | Member 8 feature tables | Logistic Regression, Random Forest, Gradient Boosting metrics (ROC-AUC, PR-AUC, F1, confusion matrices, feature importance) | Member 10 |
| **Member 10** | Full pipeline | Members 7–9 outputs | Independent leakage audit, seed sensitivity, FP/FN error analysis, integrated report | Final submission |

---

## Team Roles & Progress

| Member | Role | Main Deliverables | Entry Point | Status |
| :---: | :--- | :--- | :--- | :---: |
| **1** | Data Engineering & Graph Representation | Dataset cleaning, directed/undirected graphs, edge/adj lists, sparse matrix & memory comparison | `src/member1/01_data_loader.py` – `04_memory_comparison.py` | Done |
| **2** | Full Graph Analysis | Node/edge counts, density, reciprocity, degree distributions, WCC/SCC analysis | `src/member2/Full_Graph_igraph.ipynb` | Done |
| **3** | Subgraph Extraction & Validation | 2-core → LCC → seeded BFS 4,000-node subgraph & multi-seed validation | `src/member3/member3_subgraph.py` | Done |
| **4** | Graph Properties & Special Graphs | Avg degree, diameter, shortest path, Erdős–Rényi & Barabási–Albert comparisons | `src/member4/member4_graph_properties.ipynb` | Done |
| **5** | Centrality Analysis | Degree, betweenness, closeness, PageRank, clustering, top-10 nodes, correlation heatmap | `src/member5/member5_centrality_full.py` | Done |
| **6** | Community Detection | Louvain / Leiden on `G_feature`, modularity, community sizes, visualization | `src/member6/` *(planned)* | Pending |
| **7** | Link Prediction & Data Splitting | 80/10/10 spanning-tree split, 1:1 negative sampling, 6-check leakage verification | `src/member7/member7_link_prediction_split.ipynb` | Done |
| **8** | Feature Engineering | Before-SNA baseline & After-SNA structural/community/centrality feature tables | `src/member8/member8_feature_engineering.ipynb` | Done |
| **9** | Machine Learning & Evaluation | Logistic Regression, Random Forest, Gradient Boosting & Before/After SNA comparison | `src/member9/member9_ml_evaluation.ipynb` | Done |
| **10** | Results Validation & Integration | Leakage audit, seed reproducibility, FP/FN error analysis, final report integration | `src/member10/` *(planned)* | Pending |

---

## Key Results Snapshot

Verified headline metrics from completed stages:

| Stage | Scope | Key Verified Metrics | Details |
| :--- | :--- | :--- | :--- |
| **Member 3** | Subgraph Extraction | 2-core LCC: `622,986` nodes / `2,890,715` edges → Final BFS subgraph (seed `257499`): `4,000` nodes, `97,944` undirected edges (`133,942` directed), density `0.01225`, avg degree `48.97` | [member3_report.json](results/member3/member3_report.json) |
| **Member 4** | Graph Properties vs. Null Models | Real 4,000-node subgraph vs. ER / BA: avg clustering **`0.3858`** (vs. `0.0122` ER / `0.0403` BA), max degree **`2,455`** (vs. `75` ER / `539` BA), avg shortest path **`2.398`**, diameter **`4`**, Louvain modularity **`0.2014`** (`6` communities) | [comparison_table.csv](results/member4/comparison_table.csv) · [Report (PDF)](reports/member4/Member4_Graph_Properties_Report.pdf) |
| **Member 5** | Full-Graph Centrality | Full `2.39M`-node stats: mean total degree `4.19` (max `100,032`), max out-degree `100,022`, max in-degree `3,311`, mean closeness `0.2575`, mean clustering `0.0526` | [summary_statistics.csv](results/member5/summary_statistics.csv) · [Correlation Heatmap](results/member5/correlation_heatmap.png) |
| **Member 7** | Link Prediction Split | Undirected LCC (`2,388,953` nodes, `4,656,682` edges) split **80/10/10**: `G_feature` = `3,725,346` edges (`1` connected component via `2,388,952` spanning-tree edges); Train = `931,336` pairs (`465,668` pos / `465,668` neg); Test = `931,336` pairs (`465,668` pos / `465,668` neg); **6/6 leakage checks passed** | [split_summary.json](results/member7/split_summary.json) · [Member 7 Report](reports/member7/Member7_Link_Prediction_Split_Report.md) |
| **Member 8** | Feature Engineering (`G_feature`) | **Before-SNA (`7` non-graph features)** vs. **After-SNA (`41` total features)** on `931,336` train & `931,336` test pairs (`0` leakage, `0` NaNs): top univariate Test ROC-AUC **`0.9985`** (`log_pa`/`PA`), **`0.9983`** (`pagerank_prod`), **`0.9977`** (`deg_sum`); `same_community` **10.3×** enriched (`22.5%` pos vs. `2.2%` neg); avg CN **`4.25`** pos vs. **`0.0031`** neg | [feature_summary.json](results/member8/feature_summary.json) · [Member 8 Report](reports/member8/Member8_Feature_Engineering_Report.md) |
| **Member 9** | Machine Learning & Evaluation | Selected **Gradient Boosting (`HistGradientBoostingClassifier`)** on **After-SNA (`41` features)**: Accuracy **`0.99046`**, F1 **`0.99048`**, ROC-AUC **`0.99921`**, PR-AUC **`0.99919`**, Log-Loss **`0.02974`** (overfit gap `+0.00037`); cuts errors by **`-74.64%`** vs. Before-SNA (`35,027 → 8,883`); strictly symmetric Graph-Only (`22` features) confirms **`0.99892`** ROC-AUC | [ml_summary.json](results/member9/ml_summary.json) · [Member 9 Report](reports/member9/Member9_ML_Evaluation_Report.md) |

---

## Repository Structure

```text
socialNetworkAnalysis/
├── data/
│   ├── wiki-Talk.txt.gz                         # Raw SNAP Wikipedia Talk dataset
│   ├── wikitalk_subgraph_4000.csv               # Shared 4,000-node subgraph (Member 3)
│   └── processed/
│       ├── member3/                             # 2-core, LCC, and 4,000-node subgraph files
│       ├── member7/                             # G_feature_edges, train_samples, test_samples (.csv.gz)
│       ├── member8/                             # train/test Before-SNA & After-SNA feature tables (.csv.gz)
│       └── member9/                             # Test predictions (.csv.gz) & serialized best models (.joblib)
├── src/
│   ├── member1/                                 # 01_data_loader.py .. 04_memory_comparison.py
│   ├── member2/                                 # Full_Graph_igraph.ipynb
│   ├── member3/                                 # member3_subgraph.py, export_shared_subgraph.py
│   ├── member4/                                 # member4_graph_properties.ipynb
│   ├── member5/                                 # member5_centrality_full.py
│   ├── member6/                                 # community_detection_full.py, community_detection_train.py
│   ├── member7/                                 # member7_link_prediction_split.ipynb
│   ├── member8/                                 # member8_feature_engineering.ipynb & .py
│   └── member9/                                 # member9_ml_evaluation.ipynb & .py
├── results/
│   ├── member3/                                 # Subgraph JSON report & seed comparison CSV
│   ├── member4/                                 # ER/BA comparison tables & plots
│   ├── member5/                                 # Full-graph centrality tables, top-10s & plots
│   ├── member6/                                 # Community comparison CSVs, node assignments & plot
│   ├── member7/                                 # Split summary JSON & diagnostic plots
│   ├── member8/                                 # Feature summary JSON, statistics CSV & diagnostic plots
│   └── member9/                                 # Model comparison CSVs, feature importance, ROC/PR/CM plots
├── reports/
│   ├── member4/                                 # Member4_Graph_Properties_Report.pdf
│   ├── member7/                                 # Member7_Link_Prediction_Split_Report.md
│   ├── member8/                                 # Member8_Feature_Engineering_Report.md
│   └── member9/                                 # Member9_ML_Evaluation_Report.md
├── requirements.txt                             # Pinned Python dependencies
└── README.md
```

---

## Getting Started

### 1. Environment Setup

Requires **Python 3.10+** (tested on Python 3.13).

```bash
git clone https://github.com/reem-naji/socialNetworkAnalysis.git
cd socialNetworkAnalysis

python -m venv .venv
# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Verify Dataset Location

Ensure `data/wiki-Talk.txt.gz` is present in `data/` (already tracked in this repository).

### 3. Running Completed Stages

- **Member 1 (Graph representations & memory comparison):**
  ```bash
  python src/member1/01_data_loader.py
  python src/member1/02_graph_preparation.py
  python src/member1/03_graph_representations.py
  python src/member1/04_memory_comparison.py
  ```
- **Member 2 (Full-graph analysis):** Open and run `src/member2/Full_Graph_igraph.ipynb` in Jupyter / VS Code.
- **Member 3 (4,000-node subgraph extraction):**
  ```bash
  python src/member3/member3_subgraph.py
  python src/member3/export_shared_subgraph.py
  ```
- **Member 4 (Graph properties & ER/BA comparison):** Open and run `src/member4/member4_graph_properties.ipynb`.
- **Member 5 (Full-graph centrality analysis):**
  ```bash
  python src/member5/member5_centrality_full.py
  ```
- **Member 7 (80/10/10 spanning-tree link prediction split):** Open and run `src/member7/member7_link_prediction_split.ipynb` (self-contained, deterministic with `seed=42`, ~30–45s runtime).
- **Member 8 (Before-SNA & After-SNA feature engineering):** Open and run `src/member8/member8_feature_engineering.ipynb` (narrative walkthrough with inline plots) or run the CLI mirror:
  ```bash
  python src/member8/member8_feature_engineering.py
  ```
- **Member 9 (Machine learning & evaluation):** Open and run `src/member9/member9_ml_evaluation.ipynb` (walkthrough with tables & inline plots) or run the reproducible CLI pipeline (supports `--seed` for Member 10 sensitivity checks):
  ```bash
  python src/member9/member9_ml_evaluation.py --seed 42
  ```

---

## Contribution Guidelines

- Place code under `src/member<N>/`, generated data under `data/processed/member<N>/`, plots/tables under `results/member<N>/`, and final write-ups under `reports/member<N>/`.
- Use fixed random seeds (`seed=42`) for reproducibility.
- For **Members 6–10**, never compute communities or graph features on `data/wiki-Talk.txt.gz` directly—always load `data/processed/member7/G_feature_edges.csv.gz` to guarantee zero data leakage into train/test labels.
