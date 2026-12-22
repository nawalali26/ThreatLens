# Network Intrusion Detection — Project Report

## 1. Introduction

This module implements a machine learning pipeline for network intrusion detection using the CSE-CIC-IDS2018 dataset. The objective is to classify network traffic as either Benign or Bot.

The pipeline covers dataset loading, cleaning, exploratory data analysis, preprocessing, model training, evaluation, and visualization.

## 2. Dataset Overview

- Dataset: CSE-CIC-IDS2018
- File: `data/network/03-02-2018.csv`
- Target column: `Label`
- Task: Binary classification
- Sample size loaded: 100,000 rows
- Original features: 79 input columns and one target column.

Initial class distribution:

| Class | Samples | Percentage |
|---|---:|---:|
| Benign | 72,707 | 72.71% |
| Bot | 27,293 | 27.29% |

## 3. Data Cleaning

The initial dataset contained missing values, infinite values, duplicate records, and constant columns.

The cleaning process included:

- Handling infinite values.
- Removing duplicate records.
- Removing constant columns.
- Handling missing values.
- Removing configured irrelevant columns.
- Preparing the binary target variable.

After cleaning, 80,463 rows remained from the original 100,000 sampled rows.

The cleaned dataset contained:

| Class | Samples |
|---|---:|
| Benign | 66,075 |
| Bot | 14,388 |

## 4. Preprocessing

The cleaned data was divided into training and testing sets using an 80:20 split.

| Split | Samples |
|---|---:|
| Training | 64,370 |
| Testing | 16,093 |

A total of 67 input features were used.

Preprocessing included numerical imputation, scaling where required, and categorical encoding. Preprocessing transformations were fitted using training data to avoid leaking test-set information into the training process.

## 5. Models Evaluated

The following classifiers were evaluated:

- Logistic Regression (scaled)
- Logistic Regression (unscaled)
- K-Nearest Neighbors (k=3)
- K-Nearest Neighbors (k=11)
- Decision Tree (full depth)
- Decision Tree (maximum depth 5)
- Random Forest
- Gradient Boosting

## 6. Model Evaluation

The following results were obtained during the recorded pipeline run.

| Model | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| Logistic Regression (scaled) | 0.989685 | 0.998163 | 0.944058 | 0.970357 |
| Logistic Regression (unscaled) | 0.983160 | 0.965037 | 0.939889 | 0.952297 |
| KNN (k=3) | 0.999254 | 0.997915 | 0.997915 | 0.997915 |
| KNN (k=11) | 0.999130 | 0.996533 | 0.998610 | 0.997570 |
| Decision Tree (full depth) | 0.999316 | 0.999303 | 0.996873 | 0.998087 |
| Decision Tree (depth=5) | 0.998944 | 0.997219 | 0.996873 | 0.997046 |
| Random Forest | 0.998944 | 0.997219 | 0.996873 | 0.997046 |
| Gradient Boosting | 0.999751 | 0.999305 | 0.999305 | 0.999305 |

Gradient Boosting achieved the highest test accuracy and F1-score in this experiment.

### 6.1 Confusion Matrix

For Gradient Boosting:

| Metric | Count |
|---|---:|
| True Negatives | 13,213 |
| False Positives | 2 |
| False Negatives | 2 |
| True Positives | 2,876 |

The model correctly classified most samples in the test set, with four incorrect predictions.

## 7. Feature Importance

Gradient Boosting feature importance identified the following leading features:

| Feature | Importance |
|---|---:|
| RST Flag Cnt | 0.383274 |
| Fwd IAT Tot | 0.368251 |
| Flow Duration | 0.198609 |
| Fwd Pkts/s | 0.026210 |
| Fwd IAT Max | 0.005754 |
| Init Fwd Win Byts | 0.003084 |
| Bwd Header Len | 0.002526 |
| Fwd IAT Min | 0.002425 |
| Flow IAT Min | 0.001430 |
| Flow Pkts/s | 0.001250 |

The three leading features account for approximately 95% of the total feature importance. This concentration warrants further investigation to understand how these traffic characteristics distinguish the two classes.

## 8. Visualizations and Outputs

The pipeline generates visualizations and result tables, including:

- Class distribution.
- Missing values.
- Correlation heatmap.
- Feature distributions by class.
- Outlier analysis.
- Confusion matrices.
- Model comparison.
- Training versus testing accuracy.
- Decision tree depth comparison.
- Feature importance.
- False positive versus false negative analysis.

Generated files are stored in `outputs/network/figures/` and `outputs/network/tables/`.

## 9. Limitations and Future Work

The reported results should be interpreted within the scope of this experiment.

- The experiment uses a sampled dataset from a single collection day.
- A random train-test split does not establish performance on future network traffic.
- Very high model scores require further validation on independent data.
- The concentration of feature importance in three features should be investigated.
- Future experiments should evaluate additional collection days and unseen network environments.

## 10. Conclusion

The network intrusion detection pipeline successfully performs data cleaning, preprocessing, model benchmarking, and evaluation.

Gradient Boosting achieved the strongest results among the evaluated classifiers, with a test accuracy of approximately 99.98% and an F1-score of approximately 99.93%.

Further validation on independent network traffic is necessary before drawing conclusions about real-world generalization.
