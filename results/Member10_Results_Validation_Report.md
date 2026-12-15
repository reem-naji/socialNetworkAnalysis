# Member 10 – Results Validation, Error Analysis, Insights & Integration

## 1. Purpose
This section independently reviews the supplied Member 8 and Member 9 outputs. The analysis is based on the result archives provided for this review. It validates the recorded integrity checks, summarizes model performance, examines classification errors, and interprets the selected model's permutation importance.

## 2. Validation and Integrity Checks

The supplied Member 8 summary reports a feature graph with **2,388,953 nodes**, **3,725,346 edges**, and **1 connected component**. It contains **931,336 training pairs** and **931,336 test pairs**, with **7 Before-SNA features** and **41 combined After-SNA features**.

The recorded Member 8 checks show zero intersections between `G_feature` and both positive-edge sets:
- `G_feature ∩ train_pos = 0`
- `G_feature ∩ test_pos = 0`

Member 9's audit reports:
- Train/test pair overlap: **0**
- Non-finite feature values: **0**
- Positive rate in training and test sets: **0.50** and **0.50**
- Identifier columns excluded from the feature matrices: `source, target, label`

All 9 checks represented in `member10_validation_checks.csv` pass based on the supplied summary metadata. These are validations of the recorded audit outputs; they are not a fresh recomputation from the raw train/test feature files.

## 3. Best Model and Overall Performance

The selected model is **Gradient Boosting** using **After-SNA (Combined)** with 41 features. Its test results are:

| Metric | Result |
|---|---:|
| Accuracy | 0.99046 (99.05%) |
| Precision | 0.98882 (98.88%) |
| Recall | 0.99214 (99.21%) |
| F1-score | 0.99048 |
| ROC-AUC | 0.99921 |
| PR-AUC | 0.99919 |
| Log-loss | 0.02974 |

The results indicate strong separation between positive and negative candidate links on the balanced test set. The high recall means the model identifies most positive links, while the high precision indicates that most predicted links are positive.

## 4. Before-SNA vs. After-SNA

For Gradient Boosting, adding SNA features changes performance as follows:

| Metric | Before-SNA | After-SNA | Change |
|---|---:|---:|---:|
| Accuracy | 0.96239 | 0.99046 | +0.02807 |
| F1-score | 0.96263 | 0.99048 | +0.02785 |
| ROC-AUC | 0.99174 | 0.99921 | +0.00746 |
| PR-AUC | 0.99155 | 0.99919 | +0.00764 |
| FP + FN | 35,027 | 8,883 | 74.64% fewer errors |

The After-SNA model improves all listed metrics. The error count decreases from **35,027** to **8,883**, a reduction of **74.64%**. This supports the value of network-derived features beyond the raw user-ID baseline.

## 5. False Positive and False Negative Analysis

At the 0.5 classification threshold, the Gradient Boosting confusion-matrix counts are:

| Error type | Before-SNA | After-SNA |
|---|---:|---:|
| True Negatives (TN) | 445,158 | 460,446 |
| False Positives (FP) | 20,510 | 5,222 |
| False Negatives (FN) | 14,517 | 3,661 |
| True Positives (TP) | 451,151 | 462,007 |

After-SNA reduces false positives by **74.54%** and false negatives by **74.78%** relative to Before-SNA.

- **False Positive:** a pair predicted as a link although its label is negative. In this task, this means the model predicts a future/held-out interaction for a pair that is labelled as a non-link in the constructed dataset.
- **False Negative:** a positive pair that the model fails to identify.

The supplied ZIP does not contain `test_predictions_member9.csv.gz`. Therefore, the aggregate FP/FN counts can be reported from `ml_summary.json` and `model_comparison.csv`, but individual node pairs cannot yet be inspected to explain specific errors. The row-level error analysis should be completed when that prediction file is provided.

## 6. Feature Importance and Network Insights

Permutation importance for the selected Gradient Boosting model ranks features by the decrease in ROC-AUC after shuffling each feature. The leading features are:

| Rank | Feature | Feature family | Mean ROC-AUC drop |
|---:|---|---|---:|
| 1 | `preferential_attachment` | Pairwise Similarity | 0.163505 |
| 2 | `adamic_adar` | Pairwise Similarity | 0.001180 |
| 3 | `resource_allocation` | Pairwise Similarity | 0.000382 |
| 4 | `id_diff` | Before-SNA (ID) | 0.000325 |
| 5 | `deg_sum` | Degree Centrality | 0.000266 |
| 6 | `id_sum` | Before-SNA (ID) | 0.000170 |
| 7 | `pagerank_u` | Global/Local Centrality | 0.000118 |
| 8 | `same_community` | Community Structure | 0.000109 |
| 9 | `comm_size_u` | Community Structure | 0.000080 |
| 10 | `coreness_sum` | Global/Local Centrality | 0.000070 |


`preferential_attachment` is the dominant feature, with a mean ROC-AUC decrease of **0.163505** when shuffled. This suggests that the combined degrees of the two users are highly informative for predicting links in this dataset. Adamic-Adar and Resource Allocation also contribute, indicating that shared-neighbor structure provides additional predictive information.

Community membership (`same_community`) and centrality-related features appear among the top-ranked features, but their measured permutation contributions are much smaller than preferential attachment. These results suggest that hub connectivity is the strongest signal in this model, while neighborhood overlap, community structure, and centrality provide smaller complementary signals.

Permutation importance describes predictive usefulness in this fitted model; it does not establish causation. Correlated features may share or mask importance.

## 7. Reproducibility and Seed Sensitivity

The supplied Member 9 run records **random seed = 42**. This confirms that a seed was recorded for the current run, but a single run cannot measure sensitivity to seed changes.

A multi-seed experiment remains outstanding. Member 9 should be rerun with several additional seeds (for example 123 and 2026), saving each run's `ml_summary.json`. Compare F1, ROC-AUC, PR-AUC, and the selected model across runs. The current evidence does not support claiming that performance is stable across different seeds.

## 8. Validation Notes and Limitations

1. The supplied archives do not include `test_predictions_member9.csv.gz`; individual FP/FN edge inspection is therefore pending.
2. Only seed 42 is represented in the supplied summary; multi-seed reproducibility is pending.
3. The Member 9 code selects the best After-SNA model using test-set ROC-AUC (with PR-AUC and F1 as tie-breakers). Since the same test set is then used to report the selected model's performance, the final score may be mildly optimistic due to test-set model selection. For a stricter final evaluation, model selection should use a validation set and the test set should be reserved for one final evaluation.
4. Member 8's `feature_summary.json` reports univariate feature AUC values on the test set. These should be treated as descriptive diagnostics, not as a basis for tuning or choosing features using the test labels.
5. A small train–test ROC-AUC gap is reassuring, but by itself it does not prove that overfitting is absent.

## 9. Conclusion

The supplied results show that adding Social Network Analysis features substantially improves link-prediction performance over the Before-SNA baseline. Gradient Boosting with the combined 41-feature set is the strongest reported configuration, achieving **0.9905 F1-score** and **0.9992 ROC-AUC**. Preferential attachment is the dominant predictive feature, while neighborhood similarity, community structure, and centrality add smaller contributions.

The integrity checks recorded by Members 8 and 9 pass in the supplied summaries. To complete the full Member 10 validation, the row-level prediction file and additional seed runs are still required.
