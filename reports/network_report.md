# Network Intrusion Detection: Report

## 1. Problem and dataset setup

**Problem.** Act as a SOC junior analyst and build a triage classifier that flags malicious network traffic.

**Task.** Binary classification on flow statistics from CSE-CIC-IDS2018 (`03-02-2018.csv`), using a stratified sample of 100,000 rows.

**Target variable.** `Label`: `Bot` = malicious (1, positive class), `Benign` = 0. Precision, recall and F1 are measured for the Bot class.

**Class distribution (sample).** 72,707 Benign (72.71%) and 27,293 Bot (27.29%). The classes are imbalanced, so accuracy is read together with precision and recall:

- **False negative (FN):** bot traffic goes unnoticed (security risk).
- **False positive (FP):** normal traffic is flagged (analyst workload).

## 2. Exploratory data analysis

Figures are in `outputs/network/figures/`.

1. **Class balance** (`class_balance.png`): Benign flows clearly outnumber Bot flows.
2. **Missing and infinite values** (`missing_values.png`): the sample has 537 infinite values, which are treated as missing.
3. **Duplicates:** 50 rows are exact duplicates with all columns present. After `Timestamp` and `Dst Port` are dropped, 19,537 rows are duplicates and are removed, leaving 80,463.
4. **Constant columns:** 10 were found and dropped.
5. **Correlation** (`correlation_heatmap.png`): packet-length features move together, and so do the timing features. `Flow Duration` and `Fwd IAT Tot` are almost perfectly correlated, as are `Pkt Len Mean` and `Pkt Size Avg`.
6. **Distributions and outliers** (`feature_dist_by_class.png`, `outliers_boxplot.png`): flow duration, rate and packet-length features are skewed, so they are plotted on a `log1p` scale. The models use the original values.

Removal affects the classes unequally:

| Class | Before | After | Removed |
|---|---:|---:|---:|
| Benign | 72,707 | 66,075 | 9.1% |
| Bot | 27,293 | 14,388 | 47.3% |

## 3. Preprocessing pipeline

- `Timestamp` and `Dst Port` are dropped, because they can identify this one attack run instead of bot behaviour.
- Infinite values are turned into missing values and filled with the training-set median, which is robust to skew and outliers.
- Duplicates are removed **before** the split, so identical rows cannot appear in both train and test.
- The target is label-encoded. The 67 features are numeric, so no categorical encoding is needed.
- Stratified 80/20 split, `random_state=42`. All models use the same split (64,370 training and 16,093 test rows: 13,215 Benign, 2,878 Bot).
- Imputer and scaler are fitted on the training data only (no leakage).
- Logistic Regression and KNN get scaled data. Trees and ensembles do not need it. Logistic Regression is also run unscaled for comparison.
- SVC is not used because it is too slow on a sample this large. Gradient Boosting is the fifth model.

## 4. Model results

| Model | Scaled | Test acc | Precision | Recall | F1 | Train F1 | FP | FN |
|---|---|---|---|---|---|---|---|---|
| Gradient Boosting | no | 0.9998 | 0.9993 | 0.9993 | 0.9993 | 0.9993 | 2 | 2 |
| Decision Tree (full depth) | no | 0.9993 | 0.9993 | 0.9969 | 0.9981 | 0.9998 | 2 | 9 |
| KNN k=3 | yes | 0.9993 | 0.9979 | 0.9979 | 0.9979 | 0.9978 | 6 | 6 |
| KNN k=11 | yes | 0.9991 | 0.9965 | 0.9986 | 0.9976 | 0.9962 | 10 | 4 |
| Decision Tree (max_depth=5) | no | 0.9989 | 0.9972 | 0.9969 | 0.9970 | 0.9972 | 8 | 9 |
| Random Forest | no | 0.9989 | 0.9972 | 0.9969 | 0.9970 | 0.9998 | 8 | 9 |
| LogReg (scaled) | yes | 0.9897 | 0.9982 | 0.9441 | 0.9704 | 0.9704 | 5 | 161 |
| LogReg (unscaled) | no | 0.9832 | 0.9650 | 0.9399 | 0.9523 | 0.9521 | 98 | 173 |

Decision tree depth sweep (`decision_tree_depth_curve.png`): test accuracy rises from 0.830 at depth 1 to **0.9996 at depth 8**, then dips slightly to 0.9993 at unlimited depth.

## 5. Critical analysis

**Q1. Best model overall. Does it change with recall or F1?**
Gradient Boosting leads on accuracy, recall and F1, so the choice does not change. The gaps between the top models are only a few flows on one test split.

**Q2. Underfitting and overfitting.**
- The depth-1 tree underfits: its test accuracy of 83.0% is close to the 82.1% obtained by always predicting Benign.
- The other models show little gap between training and test scores, so there is no strong overfitting.
- The full-depth tree and Random Forest have very small gaps (train F1 0.9998, test F1 0.9981 and 0.9970).

**Q3. Effect of data characteristics.**
- **Scaling:** it raises Logistic Regression's F1 from 0.952 to 0.970, cuts false positives from 98 to 5 and cuts fit time from about 25 s to 0.7 s.
- **Skewed features:** tree models split on thresholds and are not affected by scale, and they score higher than Logistic Regression.
- **Class imbalance:** scaled Logistic Regression reaches 99.0% accuracy but still misses 161 bot flows, so accuracy alone is misleading.

**Q4. Which features drive the decisions?**
Gradient Boosting relies mostly on three features:

| Feature | Importance |
|---|---:|
| `RST Flag Cnt` | 0.383 |
| `Fwd IAT Tot` | 0.368 |
| `Flow Duration` | 0.199 |

Together they give about 95% of the total importance. `Fwd IAT Tot` and `Flow Duration` are highly correlated, so their separate values should not be over-interpreted. Importance does not show direction or prove that a flow is malicious.

## 6. Security trade-off

In a SOC, a missed attack usually costs more than a false alarm.

| Model | FP (false alarms) | FN (bots missed) | Miss rate |
|---|---|---|---|
| Gradient Boosting | 2 | 2 | 0.07% |
| KNN k=11 | 10 | 4 | 0.14% |
| KNN k=3 | 6 | 6 | 0.21% |
| LogReg (scaled) | 5 | 161 | 5.6% |

**Gradient Boosting** is the preferred model: it has the fewest false negatives and false positives. It was the slowest to train, but prediction is fast. KNN is accurate but slow at prediction time.

## 7. Limitations

- One capture day and one attack type, so results may not carry over to other traffic.
- One train/test split and no cross-validation.
- Default settings and no hyperparameter tuning.
- Scores this high need checking on independent data.