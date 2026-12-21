# Android Malware Detection: Report

## 1. Problem and dataset setup

**Problem.** Build an app-store pre-screening check that flags suspicious Android apps before users install them.

**Task.** Binary classification on static features from the Drebin dataset (`drebin-215-dataset-5560malware-9476-benign.csv`).

**Target variable.** `class`: `S` = malware (1, positive class), `B` = benign (0). Precision, recall and F1 are measured for the malware class.

**Data.** 15,036 apps and 215 features marking the permissions and API-call signatures found in each app (0 = absent, 1 = present).

**Class distribution (raw file).** 9,476 benign (63.02%) and 5,560 malware (36.98%). The classes are moderately imbalanced, so accuracy is read together with precision and recall:

- **False negative (FN):** a malware app gets into the store (security risk).
- **False positive (FP):** a legitimate app is flagged (review effort, developer friction).

## 2. Exploratory data analysis

Figures are in `outputs/android/figures/`.

1. **Class balance** (`class_balance.png`): benign apps outnumber malware apps.
2. **Missing values** (`missing_values.png`): the file uses `?` as a placeholder. It appears in 5 cells, in 5 rows, all in one column.
3. **Duplicates:** 7,775 rows are exact duplicates and are removed before the split, leaving 7,261 apps. This is more than half of the raw file.
4. **Constant columns:** none.
5. **Correlation** (`correlation_heatmap.png`): service and binder features move together. `bindService`, `ServiceConnection` and `onServiceConnected` are almost perfectly correlated, as are `transact` and `attachInterface`.
6. **Prevalence by class** (`feature_prevalence_by_class.png`), shares after cleaning:

| Feature | Malware | Benign |
|---|---|---|
| `transact` | 8.9% | 68.3% |
| `onServiceConnected` | 12.3% | 69.8% |
| `bindService` | 12.0% | 69.3% |
| `READ_PHONE_STATE` | 88.8% | 51.7% |
| `TelephonyManager.getDeviceId` | 81.0% | 50.0% |
| `TelephonyManager.getLine1Number` | 48.9% | 15.3% |

The first three lean towards benign apps and the last three towards malware.

## 3. Preprocessing pipeline

- `?` is turned into a missing value and filled with the training-set median.
- Duplicates are removed **before** the split, so identical rows cannot appear in both train and test.
- The target is label-encoded. The features are already numeric.
- Stratified 80/20 split, `random_state=42`. All models use the same split (1,453 test apps: 1,109 benign, 344 malware).
- Imputer and scaler are fitted on the training data only (no leakage).
- Logistic Regression, KNN and SVC get scaled data. Trees and ensembles do not need it. Logistic Regression is also run unscaled for comparison.

## 4. Model results

| Model | Scaled | Test acc | Precision | Recall | F1 | Train F1 | FP | FN |
|---|---|---|---|---|---|---|---|---|
| Random Forest | no | 0.975 | 0.981 | 0.910 | 0.944 | 1.000 | 6 | 31 |
| SVC (RBF) | yes | 0.975 | 0.984 | 0.907 | 0.944 | 0.966 | 5 | 32 |
| LogReg (scaled) | yes | 0.970 | 0.952 | 0.919 | 0.935 | 0.957 | 16 | 28 |
| Gradient Boosting | no | 0.968 | 0.972 | 0.892 | 0.930 | 0.939 | 9 | 37 |
| LogReg (unscaled) | no | 0.966 | 0.951 | 0.904 | 0.927 | 0.950 | 16 | 33 |
| KNN k=3 | yes | 0.966 | 0.951 | 0.904 | 0.927 | 0.961 | 16 | 33 |
| KNN k=11 | yes | 0.960 | 0.958 | 0.869 | 0.912 | 0.923 | 13 | 45 |
| Decision Tree (full depth) | no | 0.942 | 0.869 | 0.890 | 0.879 | 1.000 | 46 | 38 |
| Decision Tree (max_depth=5) | no | 0.908 | 0.763 | 0.890 | 0.821 | 0.839 | 95 | 38 |

Decision tree depth sweep (`decision_tree_depth_curve.png`): test accuracy rises from 0.763 at depth 1 to **0.942 at depth 12**, then stays flat, while train accuracy keeps rising from 0.979 to 1.000.

## 5. Critical analysis

**Q1. Best model overall. Does it change with recall or F1?**
Random Forest and SVC share the highest accuracy (97.45%), and Random Forest is marginally ahead on F1 (0.9442 against 0.9440). If recall matters most, scaled Logistic Regression is first (0.919, 28 missed apps). The best model therefore depends on the metric. These gaps are only a few apps on one test split.

**Q2. Underfitting and overfitting.**
- The full-depth tree overfits most: F1 is 1.000 in training and 0.879 in testing (gap 0.120).
- Random Forest also fits the training data almost perfectly, but its gap is smaller (0.055) and its test F1 is 0.065 higher than the single tree's. Averaging many trees reduces variance.
- The depth-5 tree underfits: its train and test scores are close but both low.
- KNN k=3 has a larger gap (0.035) than k=11 (0.012), as expected for a smaller k.

**Q3. Effect of data characteristics.**
- **Scaling:** Logistic Regression's F1 rises only from 0.927 to 0.935. The features are already on a 0/1 scale.
- **Many sparse binary features:** the linear and kernel models do well, and a forest is much stronger than a single tree.
- **Class imbalance:** 63/37 in the raw file. In most models recall is lower than precision, so malware is missed more often than benign apps are flagged.
- **Duplicates:** removing them shrinks the data from 15,036 to 7,261 rows and stops copies of one app leaking from train to test.

**Q4. Which features drive the decisions?**
- **Random Forest top 10** includes `android.os.Binder`, `TelephonyManager.getDeviceId`, `SEND_SMS`, `transact` and `READ_PHONE_STATE`.
- **Logistic Regression top 10** (by absolute coefficient) includes `sendMultipartTextMessage`, `SEND_SMS`, `Runtime.exec` and `android.intent.action.PACKAGE_REPLACED`.

SMS sending, device-ID access and command execution are plausible malware behaviour. Importance does not show direction: some top features, such as `transact`, are more common in benign apps. No single feature proves that an app is malicious.

## 6. Security trade-off

For a store pre-screen where flagged apps go to a human reviewer, **scaled Logistic Regression** is a suitable choice. It has the highest recall (91.9%) and the fewest false negatives (28), and its 16 false positives are a manageable review load. If reviewer time were very limited, SVC (5 false positives) or Random Forest (6) would be better. Even the best model misses about 8% of malware, so it should support other checks and not replace them.

## 7. Limitations

- One train/test split and no cross-validation.
- Default decision threshold and no hyperparameter tuning.
- Static features only: behaviour that appears at run time is not captured.
- The dataset is a fixed snapshot, so newer malware may look different.