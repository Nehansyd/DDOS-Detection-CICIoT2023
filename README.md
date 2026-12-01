# DDoS Detection using CICIoT2023

Research code and selected aggregate results for explainable, unsupervised DDoS detection experiments using CICIoT2023. The project includes LOF and OCSVM experiments, Isolation Forest comparisons, SHAP-based feature analysis, preprocessing, verification, and evaluation scripts.

## Repository contents

- `scripts/` contains research, preprocessing, model, attribution, audit, and evaluation scripts.
- `results/` contains selected small aggregate tables, verification summaries, comparison reports, and figures. Row-level examples, cohorts, checkpoints, and large generated artifacts are excluded.
- `requirements.txt` lists the Python dependencies.

## Dataset and generated files

The CICIoT2023 dataset and derived train, validation, and test data are not included. Obtain the dataset from its official source and review each script for its expected input layout before running it. Model files and large generated outputs are also excluded; scripts may need to be run to recreate them.

## Running the code

Use Python 3 in a virtual environment and install dependencies with `pip install -r requirements.txt`. There is no single end-to-end entry point; start with the script for the experiment you want and check its comments for required inputs and outputs.
