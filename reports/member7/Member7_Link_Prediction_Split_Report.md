# Member 7 – Link Prediction & Data Splitting Report

## 1. Problem Definition (Part B1)
- **Task:** Binary **Link Prediction** on the full Wikipedia Talk communication network (`data/wiki-Talk.txt.gz`).
- **Graph Formulation:** **Undirected**, simple graph (directed edges collapsed into unique undirected pairs `u < v`, self-loops removed) restricted to the **Largest Connected Component (LCC)** (`2,388,953` nodes, `4,656,682` edges).
- **Inputs:** Candidate node pairs `(u, v)` with `u < v` and the feature-extraction graph `G_feature`.
- **Output:** Binary label `y ∈ {0, 1}` (`1` = edge exists, `0` = non-edge).

### Preprocessing Funnel (`wiki-Talk.txt.gz` → Undirected Simple LCC)
| Stage | Nodes | Edges | Notes |
| :--- | :---: | :---: | :--- |
| **Raw Directed Edge List** | — | `5,021,410` | `data/wiki-Talk.txt.gz` |
| **Self-Loops Removed** | — | `0` removed | `u != v` filter |
| **Undirected Canonicalization** | `2,394,385` | `4,659,565` | `361,845` duplicate/reciprocal edges collapsed (`u < v`) |
| **Largest Connected Component (LCC)** | `2,388,953` (`99.77%`) | `4,656,682` (`99.94%`) | Extracted from `2,555` connected components |

---

## 2. Methodology & Leakage-Free 3-Way Split (80 / 10 / 10)
To guarantee **zero data leakage** for both training and testing (satisfying Part B4):
1. **LCC Extraction:** Restricted the undirected simple graph to its Largest Connected Component (`2,388,953` nodes, `4,656,682` edges).
2. **Spanning-Tree Preservation:** Extracted a random spanning tree (`2,388,952` edges, `seed = 42`) and locked it inside `G_feature` so `G_feature` remains **100% connected (1 component)**.
3. **3-Way Edge Split:** Sampled **10% of all LCC edges** (`465,668` edges) as `test_pos` and **10% of all LCC edges** (`465,668` edges) as `train_pos`, both drawn exclusively from the non-tree edge pool (`2,267,730` edges). The remaining **80% of all LCC edges** (`3,725,346` edges = `2,388,952` spanning-tree edges + `1,336,394` non-tree edges) form `G_feature`. Neither `train_pos` nor `test_pos` appears in `G_feature`.
4. **1:1 Negative Sampling:** Sampled `465,668` `train_neg` pairs and `465,668` `test_neg` pairs uniformly at random from non-edges of `G_full` (`u < v`, `(u, v) ∉ E_full`), with zero overlap between `train_neg` and `test_neg`.

### 2.1 Why a 3-Way Split Prevents Target Leakage
A naive 2-way split (e.g., 80% train / 20% test) computes graph features on the training graph and then evaluates training positive edges that are **already present** in that same graph. This leaks the target into topological features—inflating node degrees, common-neighbor counts, and shortening shortest-path distances to `1` for positive training pairs—causing models to overfit on training data and degrade on unseen test edges. By separating the feature graph (`G_feature`) from both `train_pos` and `test_pos`, every positive and negative pair in both splits is scored strictly from `G_feature` under identical structural conditions.

### 2.2 Why 80/10/10 + Spanning-Tree Preservation
Wikipedia Talk is a very sparse graph (mean degree `3.90`). Because a spanning tree alone requires `N - 1 = 2,388,952` edges (`51.30%` of the LCC), removing too many edges degrades local neighborhood structure (triangles, common neighbors, Adamic-Adar, and community structure). Choosing an **80/10/10** split retains `1,336,394` non-tree edges inside `G_feature` while still providing `931,336` balanced samples for both training and testing. Locking the random spanning tree into `G_feature` guarantees `1` connected component and `min_degree ≥ 1`, preventing isolated nodes or undefined shortest-path/centrality features in Member 8's pipeline.

### 2.3 Negative Sampling Trade-Offs
Uniform random negative sampling from `E_full^c` is unbiased and standard for large-scale link prediction, but in a sparse graph (`density ≈ 1.6 × 10^-6`), most uniformly sampled non-edges connect distant nodes with zero common neighbors ("easy negatives"). While this keeps the dataset unbiased and computationally tractable at 2.39M nodes, downstream evaluation (Members 9–10) should interpret high ROC-AUC alongside PR-AUC and optionally evaluate sensitivity across random seeds.

---

## 3. Verification & Data-Leakage Audit Results

| Metric | Value |
| :--- | :--- |
| **LCC Nodes** | `2,388,953` |
| **LCC Undirected Edges** | `4,656,682` |
| **Spanning Tree Edges (in `G_feature`)** | `2,388,952` |
| **`G_feature` Edges (80%)** | `3,725,346` |
| **`G_feature` Connected Components** | `1` (min degree = `1`, max degree = `87,451`, mean = `3.12`) |
| **`train_samples` (10% pos + 1:1 neg)** | `465,668` pos + `465,668` neg = **`931,336` rows** |
| **`test_samples` (10% pos + 1:1 neg)** | `465,668` pos + `465,668` neg = **`931,336` rows** |
| **Execution Runtime** | `30.25s` |

### Leakage & Disjointness Checks
| Check | Overlap Count | Status |
| :--- | :---: | :---: |
| `G_feature ∩ train_pos` | `0` | Pass |
| `G_feature ∩ test_pos` | `0` | Pass |
| `train_pos ∩ test_pos` | `0` | Pass |
| `train_neg ∩ test_neg` | `0` | Pass |
| `G_full ∩ train_neg` | `0` | Pass |
| `G_full ∩ test_neg` | `0` | Pass |

---

## 4. Visual Verification & Graph Descriptions

### 4.1 Edge Split & Class Balance
![Edge Split and Class Balance](../../results/member7/edge_split_and_balance.png)

- **Left (Spanning-Tree 3-Way Edge Split — 80 / 10 / 10):** Shows the `4,656,682` undirected LCC edges partitioned into `3,725,346` edges in `G_feature` (80%, preserving the `2,388,952`-edge spanning tree plus `1,336,394` extra edges), `465,668` held-out `train_pos` edges (10%), and `465,668` held-out `test_pos` edges (10%).
- **Right (Link Prediction Class Balance):** Confirms exact 1:1 class balance in both evaluation splits — `465,668` positive (`label = 1`) and `465,668` negative (`label = 0`) pairs in `train_samples` (`931,336` total) and the same in `test_samples` (`931,336` total).

### 4.2 Degree Distribution Comparison (`G_full` vs. `G_feature`)
![Degree Distribution Comparison](../../results/member7/degree_distribution_comparison.png)

- **Log-Log Degree Distribution:** Compares the full LCC (`G_full`, mean degree `3.90`, max degree `100,029`) against the 80% feature-extraction graph (`G_feature`, mean degree `3.12`, max degree `87,451`, min degree `1`).
- **Key Takeaway:** `G_feature` preserves the heavy-tailed power-law degree structure of `G_full` while keeping every node connected (`min_degree = 1`, 1 connected component), ensuring Member 8's centrality, community, and topological similarity features remain representative without leaking `train_pos` or `test_pos` edges.

---

## 5. Downstream Handoff, Schema & Reproducibility

### 5.1 Dataset Schema (for Members 8, 9 & 10)
All datasets use original Wikipedia user IDs, are gzip-compressed CSVs, and strictly enforce the canonical undirected invariant **`source < target`**.

| File (`data/processed/member7/`) | Rows | Columns & Dtypes | Purpose |
| :--- | :---: | :--- | :--- |
| `G_feature_edges.csv.gz` | `3,725,346` | `source: int64`, `target: int64` | Connected feature-extraction graph for Member 8 |
| `train_samples.csv.gz` | `931,336` | `source: int64`, `target: int64`, `label: int8` (`0`/`1`) | Shuffled 1:1 balanced training pairs for Members 8 & 9 |
| `test_samples.csv.gz` | `931,336` | `source: int64`, `target: int64`, `label: int8` (`0`/`1`) | Shuffled 1:1 balanced test pairs for Members 8, 9 & 10 |

### 5.2 Libraries & Reproducibility
- **Libraries:** `python-igraph` (LCC, random spanning tree, connectivity), `numpy` (packed `int64` edge keys, uniform rejection sampling), `pandas` (`.csv.gz` export), `matplotlib` (plots).
- **Scripts & Outputs:**
  - Notebook: `src/member7/member7_link_prediction_split.ipynb`
  - CLI (`--seed` configurable for Member 10): `src/member7/member7_link_prediction_split.py`
  - Summary JSON: `results/member7/split_summary.json`
- **Re-running with a different seed (Member 10 sensitivity checks):**
  ```bash
  python src/member7/member7_link_prediction_split.py --seed 123 --train-ratio 0.10 --test-ratio 0.10
  ```
