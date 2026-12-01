# Comprehensive Model Comparison

## Experimental design

- Experiment A: source-file-based split.
- Experiment B: random row-based split.
- All three anomaly detection models were evaluated.
- All final test evaluations processed the complete test sets.
- Approximate LOF and RFF-SGD OCSVM are labelled as approximate methods.

## Overall results

| Experiment | Model | Accuracy | Precision | Recall | F1 | FPR | ROC-AUC | PR-AUC |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| A | Isolation Forest | 0.938657 | 0.999368 | 0.938273 | 0.967857 | 0.037267 | 0.977974 | 0.999615 |
| B | Isolation Forest | 0.910783 | 0.999922 | 0.910210 | 0.952959 | 0.009796 | 0.991448 | 0.999932 |
| A | Approximate LOF | 0.951363 | 0.999779 | 0.950799 | 0.974674 | 0.013194 | 0.979417 | 0.999500 |
| B | Approximate LOF | 0.974550 | 0.999929 | 0.974435 | 0.987018 | 0.009577 | 0.990546 | 0.999901 |
| A | Approximate OCSVM | 0.959390 | 0.999668 | 0.959061 | 0.978944 | 0.019977 | 0.981509 | 0.999693 |
| B | Approximate OCSVM | 0.977584 | 0.999929 | 0.977491 | 0.988583 | 0.009589 | 0.990244 | 0.999924 |

## Category-wise reporting

Category-level Detection_Rate is treated as category-level Recall.
Missing category-level F1 values are left unavailable rather than invented.

## Interpretation

1. Experiment A evaluates generalisation to unseen source files.
2. Experiment B allows source-file overlap across splits.
3. Threshold-based metrics use validation-calibrated thresholds.
4. ROC-AUC and PR-AUC assess anomaly-score ranking.
5. Category-wise recall should be examined for attack-specific weaknesses.
6. Approximate LOF and approximate RFF-SGD OCSVM must be identified clearly.

## Limitations

This is a descriptive comparison, not a statistical significance test.
Experiment A and Experiment B have different split designs.
Execution times should only be compared when measurement stages match.
Unavailable source metrics have not been fabricated.