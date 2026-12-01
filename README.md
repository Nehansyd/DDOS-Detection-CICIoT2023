# Explainable Unsupervised DDoS Detection for IoT Networks

This repository contains the research paper, code, and selected results for a comparative study of explainable, benign-only anomaly detection on the CICIoT2023 dataset.

## Authors

- Serin Shabu — Department of BCA, Rajagiri College of Management and Applied Sciences
- Nehan Syed K A — Department of BCA, Rajagiri College of Management and Applied Sciences
- Joice T — Department of Computer Applications, Federal Institute of Science and Technology (FISAT)

## Paper

The full paper is available as [`CICIoT2023 DDoS Detection Paper.docx`](CICIoT2023%20DDoS%20Detection%20Paper.docx). It describes the experimental setup, results, limitations, and references.

## Study overview

The study compares HNSW-based approximate Local Outlier Factor (LOF) with Random Fourier Features (RFF)-based approximate One-Class Support Vector Machine (OCSVM). Both models are trained using benign traffic only. The experiments use the 39 numerical CICIoT2023 features, calibrate thresholds on validation data, and evaluate on a separate test split. Permutation-based SHAP analysis ranks features and informs reduced-feature experiments.

The paper reports the following baseline test results:

| Model | Accuracy | Recall | F1-score | False positive rate |
| --- | ---: | ---: | ---: | ---: |
| RFF-based approximate OCSVM | 97.76% | 97.75% | 98.86% | 0.9589% |
| HNSW-based approximate LOF | 97.45% | 97.44% | 98.70% | 0.9577% |

The paper also reports SHAP ranking stability, reduced-feature experiments, robustness analysis, and computational-efficiency assessments. It notes limitations including evaluation on one dataset, overlap in source files across splits, approximate-model trade-offs, a limited SHAP validation sample, and no live-network evaluation.

## Repository contents

- `scripts/` — preprocessing, data-quality and split audits, model experiments, feature attribution, and evaluation scripts.
- `results/` — selected aggregate tables, validation summaries, comparison reports, and figures. Large generated artifacts and row-level samples are excluded.
- `requirements.txt` — Python dependencies.
- `CICIoT2023 DDoS Detection Paper.docx` — research paper.

## Dataset and data handling

The CICIoT2023 dataset is **not included**. The paper describes the full dataset as 46,776,700 records from 309 CSV files, with 39 numerical features. Obtain the dataset from its official source and review each script for its expected input paths and layout before running it. The dataset, derived train/validation/test data, model files, and large generated outputs are excluded from this repository.

## Running the code

Use Python 3 in a virtual environment and install dependencies with:

```bash
pip install -r requirements.txt
```

There is no single end-to-end entry point. Choose the script for the experiment you want and read its comments for required inputs, configuration, and outputs. Some experiments require data-preparation steps and substantial compute; results may not be reproducible without the original data, environment, and resources.

## Citation and contact

Please cite the included paper when using this work. The paper lists the authors' affiliations, contact details, methodology, and references.
