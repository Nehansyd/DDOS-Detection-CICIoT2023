# Experiment B - Category-Wise Model Comparison

## Dataset

- CICIoT2023
- 33 attack categories
- Benign_Final excluded from attack-category comparison
- Three anomaly detection models

## Method

Category-wise recall is used as the common comparison metric.
Category-wise F1 and precision are not compared because
the source reports do not provide equivalent category-level
false-positive attribution for all three models.

## Model summary

            Model  Attack_Categories  Mean_Category_Recall  Median_Category_Recall  Minimum_Category_Recall  Maximum_Category_Recall  Categories_Above_90_Percent  Categories_Below_50_Percent
 Isolation Forest                 33              0.619752                0.983568                 0.059603                 0.999867                           17                           14
  Approximate LOF                 33              0.591287                0.999444                 0.004575                 0.999978                           19                           14
Approximate OCSVM                 33              0.643359                0.998330                 0.043077                 0.999999                           19                           13

## Important methodological note

The three models are compared on the same 33 attack categories.
The original category-level reports are preserved.
This comparison does not use the benign class as an attack category.

Experiment B uses a random row-based split and may contain
source-file overlap between training, validation and test sets.

Approximate LOF uses HNSW-based neighbour search.
Approximate OCSVM uses an RFF feature map and incremental SGD.