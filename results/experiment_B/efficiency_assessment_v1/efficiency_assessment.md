# Experiment B computational-efficiency assessment

This report consolidates saved full-data fit/preparation measurements with fresh, checkpointed inference passes over the complete validation and test splits. It establishes resource measurements and limitations; it does not rank models.

**Environment:** Apple M1 (arm64), 8 logical CPUs, 8 GiB RAM; macOS-27.0-arm64-arm-64bit; Python 3.9.6; NumPy 2.0.2, scikit-learn 1.6.1, PyArrow 21.0.0, hnswlib 0.8.0.

## Full-data measurements

Training rows: 769,553; validation rows: 23,001,190; test rows: 23,005,957; 39 features. The new measurements use 20,000-row scoring batches. Validation and test scores were produced from saved production models/indexes in separate fresh `python3` processes.

| Model | Fit time (s) | HNSW build (s) | LOF density prep (s) | Validation scoring (s) / rec/s | Test scoring (s) / rec/s | Peak RSS (validation/test, GiB) |
|---|---:|---:|---:|---:|---:|---:|
| Isolation Forest | 18.12579321861267 | NA | NA | 62.04 / 370774 | 62.32 / 369129 | 0.751 / 0.717 |
| HNSW-based Approximate LOF | NA | NA | 0.081* | 250.73 / 91736 | 265.40 / 86683 | 0.617 / 0.636 |
| RFF + incremental SGDOneClassSVM | 3.1380966670000134 | NA | NA | 62.33 / 369044 | 62.16 / 370107 | 0.829 / 0.825 |

Fit and LOF-specific notes:

- Isolation Forest fit time (18.126 s): saved best-configuration tuning record; full 769,553-row, 39-feature model, 100 trees, `max_samples=1.0`.
- RFF + SGDOneClassSVM fit time (3.138 s): saved completed production-gamma run; all 769,553 training rows; 1,024 RFF components, gamma=1/39, nu=0.01, seed=42.
- LOF index construction duration and initial training-neighbour search duration were not persisted, so they are unknown. The 0.081 s value is only the LRD transformation from already saved neighbour arrays; it excludes index construction and neighbour retrieval.

## Historical full-data stage timings (kept separate)

| Model | Existing record | Time (s) | Scope / comparability note |
|---|---|---:|---|
| Isolation Forest | Tuning validation | 7,267.925 | Full validation; strongly discrepant with fresh 62.04 s scorer-call timing. Retained as recorded, not averaged or substituted.
| Isolation Forest | Final test total elapsed | 187.816 | Whole final-test pipeline, not isolated scoring.
| HNSW Approximate LOF | Robustness validation | 262.859 | Full validation stage; may include input and batch overhead.
| HNSW Approximate LOF | Robustness test incl. metrics | 275.933 | Full test stage, explicitly includes metric work.
| HNSW Approximate LOF | Tuning LRD transform | 0.081 | From saved neighbour arrays; excludes HNSW construction and neighbour retrieval.
| RFF + SGDOneClassSVM | Production gamma validation wall | 69.635 | Full validation stage; stored scoring sub-time 69.540 s.
| RFF + SGDOneClassSVM | Production gamma test wall incl. AUC | 81.437 | Full test stage including AUC; stored scoring sub-time 70.369 s.

## Measurement definitions and limits

- Scoring seconds and throughput report accumulated in-memory model-call time, excluding parquet decode, pandas conversion, checkpoint writes, metrics, thresholding, and model/index loading. This gives a narrower definition than some original stage timers, so those historical timings are retained in their source artifacts and are not blended here.
- Peak memory is a measured process high-water RSS from macOS `getrusage(RUSAGE_SELF).ru_maxrss`, captured separately for each model/split process. It is not an estimate. It includes imports, model/index loading, and scorer allocations.
- All six new passes covered the full validation/test row counts and checkpointed scores after each batch. Existing production files were left intact. Filesystem cache state was not purged or controlled.
- Fit times are previously recorded timings, not rerun in this measurement pass. For Isolation Forest the fit time is from tuning; for OCSVM it is from the full-data gamma run.
- The historical Isolation Forest tuning validation time is much longer than the fresh in-memory scorer-call measurement; this unexplained discrepancy is preserved as a limitation pending source-level audit.
- No efficiency winner or overall model ranking is claimed; timing definitions and setup costs differ.

## Reproduction

From `/Users/nehan/DDoS_SHAP_Research`:

```sh
python3 scripts/experiment_B_efficiency_measurement_v1.py isolation_forest validation
python3 scripts/experiment_B_efficiency_measurement_v1.py isolation_forest test
python3 scripts/experiment_B_efficiency_measurement_v1.py lof validation
python3 scripts/experiment_B_efficiency_measurement_v1.py lof test
python3 scripts/experiment_B_efficiency_measurement_v1.py ocsvm validation
python3 scripts/experiment_B_efficiency_measurement_v1.py ocsvm test
```

Each run resumes from a signature-checked row checkpoint and writes scores plus a measurement JSON under `results/experiment_B/efficiency_assessment_v1/`. Existing results are preserved.
