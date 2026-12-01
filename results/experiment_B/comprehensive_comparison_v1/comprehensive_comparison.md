# Experiment B: comprehensive comparison of DDoS anomaly detectors

**Version:** 1.0  |  **Evaluation:** full saved validation and test splits  |  **Features:** 39 baseline features

## Abstract

This report synthesizes completed Experiment B artifacts for Isolation Forest, HNSW-based Approximate Local Outlier Factor (LOF), and Random Fourier Feature (RFF) plus incremental SGD One-Class SVM (OCSVM). All three production configurations were evaluated on all 23,005,957 test rows after thresholds were calibrated from benign validation scores to a nominal 1% false-positive rate. Test recall was 0.9102 for Isolation Forest, 0.9744 for Approximate LOF, and 0.9775 for Approximate OCSVM; precision was approximately 0.9999 for all. OCSVM had the highest recall and F1 among these saved baselines, while LOF had slightly lower test FPR than Isolation Forest and OCSVM. These are metric-specific observations under this split, not evidence of a universal winner. The split is a random row split with source-file overlap, so it does not establish generalization to unseen capture files.

## Study scope and split

The verified data contain 46,776,700 rows from 309 source files and 33 attack categories. Split sizes were 769,553 benign-only training rows, 23,001,190 validation rows, and 23,005,957 test rows. Each full-data evaluation used all validation and test records; the saved summaries mark sampling as false.
Source-file overlap between splits is intentional in Experiment B. Consequently, the reported results assess row-level holdout performance within this dataset construction. Do not claim unseen-capture, unseen-source, or deployment generalization from these numbers. A source-disjoint evaluation is needed for that claim.

## Full 39-feature baseline results

| Model | Test recall | F1 | Precision | Test FPR | ROC AUC | PR AUC | Validation FPR | TP / FN | FP / TN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Isolation Forest | 0.910210 | 0.952959 | 0.999922 | 0.009796 | 0.991448 | 0.999932 | 0.010002 | 20,790,177 / 2,050,911 | 1,615 / 163,254 |
| HNSW-based Approximate LOF | 0.974435 | 0.987018 | 0.999929 | 0.009577 | 0.990546 | 0.999901 | 0.010002 | 22,257,161 / 583,927 | 1,579 / 163,290 |
| RFF + SGD Approximate OCSVM | 0.977491 | 0.988583 | 0.999929 | 0.009589 | 0.990244 | 0.999924 | 0.010002 | 22,326,958 / 514,130 | 1,581 / 163,288 |

Each test set contains 22,841,088 attack rows and 164,869 benign rows. The calibrated threshold is the 99th percentile of benign validation scores (nominal target FPR 0.01); observed validation FPR is 0.0100018929 for all three saved production baselines. The validation threshold is selected using benign labels only. Test FPR differs slightly across models.

### Confusion matrices

Counts are also supplied in `full_feature_confusion_matrices.csv` in tidy form.

**Isolation Forest** (rows actual benign/attack; columns predicted benign/attack):

| Actual | Predicted benign | Predicted attack |
|---|---:|---:|
| Benign | 163,254 | 1,615 |
| Attack | 2,050,911 | 20,790,177 |

**HNSW-based Approximate LOF** (rows actual benign/attack; columns predicted benign/attack):

| Actual | Predicted benign | Predicted attack |
|---|---:|---:|
| Benign | 163,290 | 1,579 |
| Attack | 583,927 | 22,257,161 |

**RFF + SGD Approximate OCSVM:** TN=163,288, FP=1,581, FN=514,130, TP=22,326,958.

### Recall across all attack categories

The complete 33-category, three-model table (99 rows) is in `recall_by_attack_category.csv`, including category counts, detected and missed rows, and recall. Category supports vary substantially, so macro or rare-category conclusions should not be inferred from the aggregate metrics. The three saved sources agree on 33 attack categories; the OCSVM category file also contains a benign summary row, excluded from this attack-only table.

| Attack category | Support | Isolation Forest recall | Approximate LOF recall | Approximate OCSVM recall |
|---|---:|---:|---:|---:|
| Backdoor_Malware | 1,614 | 0.0799 | 0.0192 | 0.0682 |
| BrowserHijacking | 2,925 | 0.0636 | 0.0444 | 0.0431 |
| CommandInjection | 2,646 | 0.0646 | 0.0393 | 0.0529 |
| DDoS-ACK_Fragmentation | 142,444 | 0.9930 | 0.9996 | 0.9997 |
| DDoS-HTTP_Flood | 14,371 | 0.9937 | 0.9997 | 0.9983 |
| DDoS-ICMP_Flood | 3,600,407 | 0.9996 | 0.9998 | 1.0000 |
| DDoS-ICMP_Fragmentation | 227,037 | 0.9967 | 0.9982 | 0.9996 |
| DDoS-PSHACK_FLOOD | 2,048,352 | 0.2608 | 1.0000 | 0.9996 |
| DDoS-RSTFINFLOOD | 2,022,162 | 0.9997 | 1.0000 | 0.9952 |
| DDoS-SYN_Flood | 2,029,441 | 0.9999 | 0.9998 | 1.0000 |
| DDoS-SlowLoris | 11,699 | 0.7846 | 0.9998 | 0.9981 |
| DDoS-SynonymousIP_Flood | 1,799,643 | 0.9997 | 0.9998 | 1.0000 |
| DDoS-TCP_Flood | 2,248,826 | 0.9949 | 1.0000 | 1.0000 |
| DDoS-UDP_Flood | 2,707,349 | 0.9984 | 0.9999 | 1.0000 |
| DDoS-UDP_Fragmentation | 143,291 | 0.9952 | 0.9994 | 0.9998 |
| DNS_Spoofing | 89,259 | 0.1806 | 0.0197 | 0.0729 |
| DictionaryBruteForce | 6,609 | 0.2167 | 0.0079 | 0.2710 |
| DoS-HTTP_Flood | 35,960 | 0.9959 | 0.9994 | 0.9991 |
| DoS-SYN_Flood | 1,014,898 | 0.9994 | 0.9998 | 0.9998 |
| DoS-TCP_Flood | 1,335,696 | 0.9836 | 1.0000 | 1.0000 |
| DoS-UDP_Flood | 1,534,783 | 0.9968 | 1.0000 | 1.0000 |
| MITM-ArpSpoofing | 153,617 | 0.1383 | 0.0705 | 0.0707 |
| Mirai-greeth_flood | 496,220 | 0.9988 | 0.9997 | 1.0000 |
| Mirai-greip_flood | 375,857 | 0.9973 | 0.9998 | 1.0000 |
| Mirai-udpplain | 445,110 | 0.9994 | 0.9997 | 0.9999 |
| Recon-HostDiscovery | 67,220 | 0.5504 | 0.0506 | 0.5509 |
| Recon-OSScan | 49,362 | 0.2828 | 0.0761 | 0.2947 |
| Recon-PingSweep | 1,157 | 0.1711 | 0.0078 | 0.1046 |
| Recon-PortScan | 41,112 | 0.3943 | 0.1068 | 0.4030 |
| SqlInjection | 2,623 | 0.0881 | 0.0046 | 0.0633 |
| Uploading_Attack | 638 | 0.0846 | 0.0251 | 0.0925 |
| VulnerabilityScan | 186,797 | 0.0896 | 0.0105 | 0.0878 |
| XSS | 1,963 | 0.0596 | 0.0357 | 0.0662 |

## Reduced-feature analysis and feature selection

The reduced runs use 5, 10, 15, and 20 features, based on a combined rank formed by averaging the model-specific global feature ranks from unified permutation SHAP. The source ranking table is retained as `combined_feature_ranking.csv`. Number ranked first in both methods; ack_count, Header_Length, syn_flag_number, and Tot sum completed the top five combined ranks. Feature ranking and the reduced-run comparison use test results after the feature set was formed; interpret reduced-set performance as a study comparison, not a fresh independent feature-selection validation unless the original workflow documentation establishes otherwise.

| Feature count | OCSVM recall | OCSVM F1 | OCSVM ROC AUC | LOF recall | LOF F1 | LOF ROC AUC |
|---:|---:|---:|---:|---:|---:|---:|
| 5 | 0.976552 | 0.988102 | 0.990006 | 0.156920 | 0.271254 | 0.913470 |
| 10 | 0.978400 | 0.989049 | 0.992549 | 0.974503 | 0.987051 | 0.988501 |
| 15 | 0.978636 | 0.989167 | 0.992400 | 0.974164 | 0.986877 | 0.987388 |
| 20 | 0.978351 | 0.989022 | 0.992720 | 0.974420 | 0.987010 | 0.990196 |

OCSVM reduced-feature recall remains within roughly 0.001 of its full-feature baseline across 5–20 features. LOF at 10–20 features is close to its full-feature operating point. Five-feature LOF is a material failure: production-epsilon test recall is only 0.1569, F1=0.2713, ROC AUC=0.9135, despite PR AUC=0.9988. The high PR AUC reflects the extreme attack prevalence and does not rescue poor thresholded recall.

### Five-feature LOF instability

With five features, 275,689 of 769,553 training rows (35.8%) have zero K-distance; 275,622 training LRD values are capped under the production 1e-12 floor. This creates enormous and fragile LOF scores and a threshold of 106,470,957,056. A sensitivity calculation using the 0.1st/1st percentile of positive training mean reachability as the floor improves recall to about 0.686, but this changes the scoring rule and is a diagnostic sensitivity result, not the production result. It must not be represented as a validated replacement model. At 10, 15, and 20 features, the numbers of zero K-distance rows are 1,603, 862, and 618, respectively; sensitivity to the selected floor is much smaller. See `reduced_lof_zero_distance_sensitivity.csv`.

## Explainability: methods and interpretation

The explanation outputs are not interchangeable and should be named precisely.

1. **Unified sample-based permutation SHAP:** SHAP PermutationExplainer, 39 features, 50-row background, 102 validation instances covering three instances from each of the 33 attack categories, with 5- and 10-permutation settings. It provides comparable model-specific local attributions on the selected sample, not full-validation explanations. Ranking stability is reported in the convergence artifacts.

2. **OCSVM full-validation analytic integrated-gradients-style attribution:** cosine RFF path contributions integrated analytically, averaged over ten random background draws per validation record from the benign training population. It processed all 23,001,190 validation rows and saved a 23,001,190 × 39 float32 attribution matrix. Completeness audit MAE was 4.10e-8, but the full-population background expectation was approximated with ten draws per record. These are not exhaustive exact Shapley values; refer to them as analytic integrated-gradient-style attributions, not SHAP.

3. **LOF neighbor-distance decomposition:** full-validation fixed-neighbor Euclidean distance decomposition over K=20 neighbors. It is not SHAP. All validation rows were processed and reconstruction checks passed; maximum relative reconstruction error was 5.63e-7. This describes feature contributions to the observed neighbor distances under a fixed neighbor set, not feature contribution to a globally additive model output.

These distinctions matter: the first is a sample-based Shapley approximation, the second is a full-validation path attribution for the RFF model, and the third is a geometric decomposition of LOF neighbor distances. Their rankings should not be pooled as if they measured the same quantity.

## Robustness, sensitivity, and reproducibility

### LOF K and HNSW ef_search

Saved full-feature sensitivity runs cover K=10, 20, 40 and, at K=20, ef_search=50, 100, 200. Across these configurations, test recall ranges about 0.9738–0.9746 and F1 about 0.9867–0.9871; K=20/ef=200 has the best recorded recall/F1 in this small sensitivity grid, while K=20/ef=50 has the lowest FPR. These are sensitivity observations, not a broad tuning guarantee. Index-search approximation and K/ef settings affect neighbor sets.

### LOF scoring parity and implementation caveats

The saved production full-feature test scores reproduce under the faithful scorer to a maximum relative difference of 2.19e-7, and the confusion matrix matches its metadata. However, an alternate expanded-neighbor implementation has a large raw score discrepancy (maximum absolute difference 231.496) because hnswlib query output semantics and K versus K+1 retrieval/self-exclusion differ. Neighbor IDs differ even when distances match; K-versus-K+1 set match is only 89.3% for sampled full-feature rows. Sampled threshold predictions did not flip in the full-feature parity audit. At five features, score magnitudes are ill-conditioned and the parity audit notes an extreme absolute difference despite small relative error; this reinforces numeric instability.

An uploaded resume script has a labels/distances assignment bug: hnswlib returns labels then distances, while that script binds them in the reverse order. The audit confirms this uploaded script is not the generator for saved v4 reduced references; v4 uses the correct assignment. Do not use the faulty resume script to claim reproducibility or to regenerate results. The saved v4 scorer/references passed their sampled parity checks.

LOF formulas also differ at the zero-distance boundary: full-feature query LRD uses 1/(mean reachability + 1e-12); reduced runs use 1/max(mean reachability, 1e-12). Training self-neighbor exclusion and test threshold comparison semantics are documented in the parity audit. Preserve these details when reproducing or comparing scores.

### OCSVM gamma sensitivity

For gamma from 0.00641 to 0.10256 (0.25× to 4× the production gamma), test recall drops sharply at 2× and 4×, from around 0.9775 at 0.25×–1× to 0.8368 and 0.5678. The 0.5× setting has the highest recorded recall/F1 in the grid (0.977740 / 0.988709), while 0.25× has the highest ROC AUC (0.991241). This indicates operating-threshold classification is materially gamma-sensitive beyond the lower three tested values. It does not establish an optimum beyond the tested grid.

## Computational efficiency

The saved efficiency assessment measured fresh scorer calls on every row of validation and test using saved production artifacts, 20,000-row batches, and separate processes. Throughput excludes parquet decoding, data conversion, checkpoint writes, metric calculations, and model/index load. Peak RSS is measured process high-water RSS and includes imports, artifact loading, and scorer allocations. Hardware was Apple M1 arm64, 8 logical CPUs, 8 GiB RAM; software versions are detailed in `efficiency_assessment_v1/hardware_software_context.json`.

| Model | Full training rows | Historical fit time (s) | Validation scoring (s; rows/s) | Test scoring (s; rows/s) | Peak RSS validation/test (MiB) |
|---|---:|---:|---:|---:|---:|
| Isolation Forest | 769,553 | 18.126 | 62.04; 370,774 | 62.32; 369,129 | 769 / 734 |
| HNSW-based Approximate LOF | 769,553 | not recorded | 250.73; 91,736 | 265.40; 86,683 | 632 / 651 |
| RFF + incremental SGDOneClassSVM | 769,553 | 3.138 | 62.33; 369,044 | 62.16; 370,107 | 849 / 845 |

LOF HNSW index construction and initial training-neighbor search times were not recorded. The reported 0.081 s is only the LRD calculation from already saved neighbor arrays, not LOF fit time. Isolation Forest historical validation timing (7,267.925 s in tuning) conflicts sharply with the fresh scorer-only 62.04 s measurement; preserve both as differently scoped or unexplained values, and do not average them. Historical test/validation wall times for the models include differing amounts of loading, IO, or metric work; see the original efficiency report for detail. Fit times are historical measurements, not a controlled same-process benchmark. No efficiency winner is claimed.

## Full-data evaluation scope and limitations

- All three 39-feature final evaluations cover the full test split; reduced-feature and sensitivity artifacts report full test row counts as well. No models were retrained and no new full-data rescoring was performed for this synthesis.
- Random row split with source-file overlap limits claims of generalization to independent captures or deployments.
- Approximate methods have method-specific limitations: LOF depends on HNSW neighbor retrieval and density regularization; OCSVM depends on finite random Fourier features and incremental SGD. Saved runs do not quantify uncertainty across model seeds.
- Metrics are strongly affected by the 99.3% attack prevalence in validation/test; precision and PR AUC should be interpreted with prevalence and the split design in view.
- Reduced-feature score thresholds and LOF zero-distance regularization are feature-count-specific; raw score magnitudes are not comparable across models or feature sets.
- Some legacy CSV fields are missing or NaN (for example reduced OCSVM validation FPR and LOF benign/attack counts). We preserve these missing values; shared counts are available in the final baseline summaries.
- Category-specific comparisons inherit uneven category sizes and should be accompanied by supports.
- The explanation methods have different semantics and coverage; they do not support a single unified importance scale.

## Paper-ready summary

On the Experiment B random row split, all three full-feature detectors achieved approximately 0.9999 precision at thresholds calibrated to a 1% benign-validation false-positive rate. Approximate OCSVM produced the highest observed test recall (0.9775) and F1 (0.9886), followed by Approximate LOF (0.9744; 0.9870) and Isolation Forest (0.9102; 0.9530). Test FPRs were 0.00959, 0.00958, and 0.00980, respectively. These results characterize this split and operating point; because rows from source files overlap across partitions, they do not establish performance on unseen capture files. OCSVM retained near-baseline recall in the tested 5–20-feature runs. LOF was comparable at 10–20 features but failed sharply at five features because zero neighbor distances affected a substantial fraction of its training density estimates. Therefore reduced-feature results require algorithm-specific robustness checks, and five-feature LOF should not be presented as successful compression. The study used approximate RFF and HNSW components, and saved runtime measurements have nonuniform scopes; direct efficiency ranking is not warranted.

## Reproducibility and files

Synthesis script: `/Users/nehan/DDoS_SHAP_Research/scripts/experiment_B_comprehensive_synthesis_v1.py`. Rebuild this report and its CSV/JSON summaries on macOS with:

```sh
cd /Users/nehan/DDoS_SHAP_Research
python3 scripts/experiment_B_comprehensive_synthesis_v1.py
```

This script reads saved summaries and writes only under `results/experiment_B/comprehensive_comparison_v1/`; it does not load models, retrain, or score data. Principal outputs: detailed Markdown report, JSON and CSV metric summaries, tidy full-feature confusion matrices, all 33 category recalls per model, reduced-feature metrics, feature ranks, efficiency measurements, sensitivity tables, and parity/zero-distance source artifacts.

