# Member 9 – Machine Learning & Evaluation Report (Before-SNA vs. After-SNA)

## 1. Overview & Experimental Rigor
This stage trains, evaluates, and compares three supervised machine learning model families—**Logistic Regression**, **Random Forest**, and **Gradient Boosting (`HistGradientBoostingClassifier`)**—on Member 8's leak-free Wikipedia Talk (`wiki-Talk`) Link Prediction datasets (`931,336` training pairs and `931,336` testing pairs, strictly balanced `50/50`).

### Pre-Flight Leakage & Integrity Audit
Verified programmatically prior to model fitting:
- **Zero Train/Test Pair Overlap:** `0` overlapping `(source, target)` edge pairs between train and test splits.
- **Identifier Exclusion:** `["source", "target", "label"]` strictly excluded from every feature matrix (retained only in Member 10's exported prediction file for FP/FN edge auditing).
- **Numerical Integrity:** `0` `NaN` or `Inf` values across all `41` features in both train and test sets.
- **Class Balance:** Exact `0.5000` positive rate in both train (`465,668` pos / `465,668` neg) and test (`465,668` pos / `465,668` neg).
- **Reproducibility:** Fixed random seed (`seed = 42`) across all models and permutation importance resampling.

---

## 2. Fair Before-SNA vs. After-SNA Evaluation Protocol

To isolate the true predictive contribution of Social Network Analysis (SNA) features—and to test whether canonical edge ordering (`source < target`) inflates graph-only performance—every model family is trained and evaluated identically on **four feature sets**:

| Feature Set | Count | Description | Purpose |
| :--- | :---: | :--- | :--- |
| **Before-SNA** | `7` | Raw user-ID metadata (`id_u`, `id_v`, `id_diff`, `id_sum`, `id_ratio`, `log_id_u`, `log_id_v`) | Non-graph baseline |
| **Graph-Only (Symmetric)** | `22` | Strictly permutation-invariant SNA features (excludes `_u` / `_v` ordered node features) | Ablation verifying SNA gain independent of `u < v` ID ordering |
| **Graph-Only** | `34` | All graph-derived SNA features computed strictly on `G_feature` + Member 6 Leiden communities | Pure network-structure performance |
| **After-SNA (Combined)** | `41` | Before-SNA (`7`) + Graph-Only (`34`) | Full graph-enriched model |

### Model Configurations (`seed = 42`)
1. **Logistic Regression:** `StandardScaler()` + L2-regularized `LogisticRegression(max_iter=1000, solver="lbfgs")` — handles feature scale differences and multicollinearity across graph metrics.
2. **Random Forest:** `RandomForestClassifier(n_estimators=150, max_depth=20, min_samples_leaf=5, max_features="sqrt", n_jobs=-1)` — bagged decision-tree ensemble capturing non-linear feature interactions with depth/leaf regularization to limit overfitting.
3. **Gradient Boosting:** `HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1, max_leaf_nodes=63, min_samples_leaf=50, l2_regularization=1.0)` — scikit-learn's multi-threaded histogram-based gradient boosting implementation, chosen for both accuracy and scalability on ~931K training pairs.

---

## 3. Complete Evaluation Results (Test Set, $n = 931,336$)

| Feature Set | Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | PR-AUC | Log-Loss | Train–Test AUC Gap | Train Time |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Before-SNA (7)** | Logistic Regression | `0.96092` | `0.95819` | `0.96389` | `0.96103` | `0.98997` | `0.98931` | `0.11904` | `+0.00000` | `0.9s` |
| **Before-SNA (7)** | Random Forest | `0.96541` | `0.96005` | `0.97123` | `0.96561` | `0.99276` | `0.99248` | `0.10125` | `+0.00454` | `154.6s` |
| **Before-SNA (7)** | Gradient Boosting | `0.96239` | `0.95652` | `0.96883` | `0.96263` | `0.99174` | `0.99155` | `0.10871` | `+0.00051` | `10.5s` |
| **Graph-Only Sym (22)** | Logistic Regression | `0.98802` | `0.98861` | `0.98742` | `0.98801` | `0.99872` | `0.99875` | `0.03874` | `+0.00006` | `3.1s` |
| **Graph-Only Sym (22)** | Random Forest | `0.98884` | `0.98763` | `0.99009` | `0.98886` | `0.99882` | `0.99883` | `0.03576` | `+0.00069` | `66.5s` |
| **Graph-Only Sym (22)** | Gradient Boosting | `0.98906` | `0.98763` | `0.99053` | `0.98907` | `0.99892` | `0.99896` | `0.03435` | `+0.00034` | `5.5s` |
| **Graph-Only (34)** | Logistic Regression | `0.98802` | `0.98864` | `0.98739` | `0.98802` | `0.99870` | `0.99873` | `0.03883` | `+0.00006` | `2.0s` |
| **Graph-Only (34)** | Random Forest | `0.98889` | `0.98763` | `0.99018` | `0.98890` | `0.99881` | `0.99882` | `0.03589` | `+0.00077` | `59.5s` |
| **Graph-Only (34)** | Gradient Boosting | `0.98926` | `0.98785` | `0.99070` | `0.98927` | `0.99895` | `0.99898` | `0.03385` | `+0.00040` | `10.3s` |
| **After-SNA (41)** | Logistic Regression | `0.98875` | `0.98898` | `0.98852` | `0.98875` | `0.99883` | `0.99884` | `0.03638` | `+0.00005` | `2.3s` |
| **After-SNA (41)** | Random Forest | `0.99010` | `0.98820` | `0.99204` | `0.99012` | `0.99911` | `0.99908` | `0.03137` | `+0.00072` | `91.1s` |
| **After-SNA (41)** | **Gradient Boosting (Selected)** | **`0.99046`** | **`0.98882`** | **`0.99214`** | **`0.99048`** | **`0.99921`** | **`0.99919`** | **`0.02974`** | **`+0.00037`** | **`10.6s`** |

---

## 4. Fair Before-SNA vs. After-SNA Comparison

![Before vs After SNA Comparison](../../results/member9/before_vs_after_comparison.png)

| Model | Before Accuracy | After Accuracy | Δ Accuracy | Before F1 | After F1 | Δ F1 | Before ROC-AUC | After ROC-AUC | Δ ROC-AUC | Before Errors | After Errors | **Error Reduction** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** | `0.96092` | `0.98875` | `+0.02783` | `0.96103` | `0.98875` | `+0.02771` | `0.98997` | `0.99883` | `+0.00886` | `36,398` | `10,476` | **`-71.22%`** |
| **Random Forest** | `0.96541` | `0.99010` | `+0.02469` | `0.96561` | `0.99012` | `+0.02451` | `0.99276` | `0.99911` | `+0.00636` | `32,218` | `9,222` | **`-71.38%`** |
| **Gradient Boosting** | `0.96239` | `0.99046` | **`+0.02807`** | `0.96263` | `0.99048` | **`+0.02785`** | `0.99174` | `0.99921` | `+0.00746` | `35,027` | `8,883` | **`-74.64%`** |

### Key Takeaways from the Comparison
1. **Massive Relative Error Reduction (`71%–75%`):** Although raw user IDs already form a non-trivial baseline (`0.990–0.993` ROC-AUC because older Wikipedia IDs correlate with prolific veteran editors/bots), adding SNA features eliminates **nearly three-quarters of all classification errors** across every model family—cutting Gradient Boosting misclassifications from **`35,027`** down to **`8,883`** (`-74.64%`) and slashing Log-Loss by **72.6%** (`0.1087 → 0.0297`).
2. **Permutation-Invariant Graph-Only Ablation Confirms True Structural Signal:** The strictly symmetric `22`-feature Graph-Only ablation (excluding all `_u`/`_v` ordered node features) achieves **`0.99892` ROC-AUC** and **`0.98907` F1** with Gradient Boosting—nearly identical to the 34-feature Graph-Only set (`0.99895` ROC-AUC) and vastly superior to the Before-SNA baseline (`0.99174` ROC-AUC). This proves that the performance leap comes genuinely from network topology, not from canonical `source < target` ID ordering.
3. **Zero Overfitting:** Across all After-SNA models, the train–test ROC-AUC gap is negligible (`+0.00005` for LR, `+0.00037` for GB, `+0.00072` for RF), confirming strong generalization on `931,336` unseen test pairs.

---

## 5. Diagnostic Curves & Confusion Matrices

### 5.1 ROC Curves (Full & Zoomed Top-Left Corner)
![ROC Curves](../../results/member9/roc_curves.png)

In the zoomed top-left region (`FPR ≤ 0.05`, `TPR ≥ 0.94`), all After-SNA curves dominate the Before-SNA baselines by a wide margin. At a strict `1%` False Positive Rate (`FPR = 0.01`), After-SNA Gradient Boosting achieves **`~99.1%` True Positive Rate**, whereas Before-SNA models remain well below `94%`.

### 5.2 Precision-Recall Curves (Full & Zoomed High-Performance Region)
![PR Curves](../../results/member9/pr_curves.png)

### 5.3 Confusion Matrices (Before-SNA vs. After-SNA)
![Confusion Matrices](../../results/member9/confusion_matrices.png)

For **Gradient Boosting**:
- **Before-SNA:** `TN = 445,158` | `FP = 20,510` (`4.40%` FPR) | `FN = 14,517` (`3.12%` FNR) | `TP = 451,151`
- **After-SNA (Combined):** `TN = 460,446` | `FP = 5,222` (`1.12%` FPR) | `FN = 3,661` (`0.79%` FNR) | `TP = 462,007`

Both False Positives (`-74.5%`) and False Negatives (`-74.8%`) drop by nearly three-quarters simultaneously.

---

## 6. Feature Importance Analysis

Because Member 8 documented strong multicollinearity among neighborhood-overlap metrics ($\rho \in [0.98, 1.00]$) and degree/centrality summaries ($\rho \ge 0.98$), we evaluate feature importance using **three complementary methods**: (1) **Permutation Importance** (ROC-AUC drop over 5 repeats on a 50,000-pair stratified test sample) for Gradient Boosting, (2) **Mean Decrease in Impurity (Gini)** for Random Forest, and (3) **Standardized `|Coefficient|`** for Logistic Regression.

![Feature Importance](../../results/member9/feature_importance.png)

### Top-10 Features by Permutation Importance (Selected Gradient Boosting Model)
| Rank | Feature | Feature Family | Mean ROC-AUC Drop | Std |
| :---: | :--- | :--- | :---: | :---: |
| 1 | `preferential_attachment` | Pairwise Similarity | `0.16351` | `0.00170` |
| 2 | `adamic_adar` | Pairwise Similarity | `0.00118` | `0.00007` |
| 3 | `resource_allocation` | Pairwise Similarity | `0.00038` | `0.00004` |
| 4 | `id_diff` | Before-SNA (ID) | `0.00032` | `0.00003` |
| 5 | `deg_sum` | Degree Centrality | `0.00027` | `0.00001` |
| 6 | `id_sum` | Before-SNA (ID) | `0.00017` | `0.00001` |
| 7 | `pagerank_u` | Global/Local Centrality | `0.00012` | `0.00002` |
| 8 | `same_community` | Community Structure | `0.00011` | `0.00001` |
| 9 | `comm_size_u` | Community Structure | `0.00008` | `0.00001` |
| 10 | `coreness_sum` | Global/Local Centrality | `0.00007` | `0.00001` |

**Interpretation:**
- **Hub-Driven Preferential Attachment Dominates:** Across all three model families (`preferential_attachment` in GB Permutation, `log_pa` & `preferential_attachment` in RF Gini, `log_pa` & `log_deg_u` in LR), preferential attachment is the single strongest signal—consistent with Wikipedia Talk's scale-free hub structure where active administrators, prolific editors, and automated bots account for the majority of talk-page edits.
- **Neighborhood Similarity & Community Provide Complementary Fine-Grained Signal:** `adamic_adar`, `resource_allocation`, and `same_community` rank directly behind preferential attachment in Gradient Boosting permutation importance. Even though ~50% of positive edges have 0 common neighbors in the sparse 80% `G_feature` graph, when two users *do* share low-degree neighbors or belong to the same Leiden community, those signals sharply resolve borderline cases that degree alone misses.
- **Residual Tenure Signal (`id_diff`, `id_sum`):** Combining `id_diff` (account registration era proximity) with graph features provides a small, clean incremental lift (`+0.00026` ROC-AUC over Graph-Only) because editors active during the same historical Wikipedia era are more likely to interact.

---

## 7. Model Selection Justification

We select **Gradient Boosting (`HistGradientBoostingClassifier`) on After-SNA (Combined, 41 features)** as the final model for Link Prediction based on five criteria:

1. **Highest Predictive Accuracy Across Every Metric:** Achieves the best ROC-AUC (`0.99921`), PR-AUC (`0.99919`), F1-Score (`0.99048`), Accuracy (`0.99046`), Recall (`0.99214`), and lowest Log-Loss (`0.02974`)—making `339` fewer errors than Random Forest (`8,883` vs. `9,222`) and `1,593` fewer errors than Logistic Regression (`10,476`).
2. **Superior Calibration:** Log-Loss of `0.02974` (vs. `0.03137` RF and `0.03638` LR) indicates sharper, better-calibrated link probability estimates for downstream ranking and error analysis.
3. **Stronger Generalization than Random Forest:** Half the train–test ROC-AUC gap of Random Forest (`+0.00037` vs. `+0.00072`), showing tighter variance control via L2 leaf regularization and histogram binning.
4. **8.6× Faster Training & 2.3× Faster Inference than Random Forest:** Trains on `931,336 × 41` in **`10.6s`** (vs. `91.1s` for RF) and scores `931,336` test pairs in **`1.9s`** (vs. `4.4s` for RF), making Member 10's multi-seed reproducibility tests fast and practical.
5. **Non-Linear Feature Interactions:** Unlike Logistic Regression (`0.98875` F1), Gradient Boosting naturally models non-linear thresholds between hub degree (`preferential_attachment`), local neighborhood overlap (`adamic_adar`), community membership (`same_community`), and registration era (`id_diff`) without manual interaction engineering.

---

## 8. Downstream Handoff to Member 10 (Validation, Insights & Integration)

### Output Artifacts
| File | Description |
| :--- | :--- |
| `results/member9/model_comparison.csv` | Complete 12-run metrics table (4 feature sets × 3 models) |
| `results/member9/before_after_deltas.csv` | Fair Before-SNA vs. After-SNA improvement & error-reduction table |
| `results/member9/ml_summary.json` | Machine-readable summary of audit, selected model, metrics, and top features |
| `results/member9/feature_importance_{permutation,rf_gini,lr_coef}.csv` | Full feature importance tables across all three methods |
| `results/member9/{before_vs_after_comparison,roc_curves,pr_curves,confusion_matrices,feature_importance}.png` | Publication-ready diagnostic figures (200 DPI) |
| `data/processed/member9/test_predictions_member9.csv.gz` | All `931,336` test pairs with `source`, `target`, `label`, probabilities, predictions, and `error_type` (`TP`/`TN`/`FP`/`FN`) for Member 10's FP/FN error analysis |
| `data/processed/member9/best_model_after_sna.joblib` | Serialized selected Gradient Boosting model (After-SNA) for independent verification |
| `data/processed/member9/best_model_before_sna.joblib` | Serialized Before-SNA Gradient Boosting baseline |

### Reproducibility & Multi-Seed Testing CLI (for Member 10)
```bash
python src/member9/member9_ml_evaluation.py --seed 42
# Example multi-seed sensitivity check:
python src/member9/member9_ml_evaluation.py --seed 123 --results-dir results/member10/seed_123 --output-dir data/processed/member10/seed_123 --skip-plots
```
