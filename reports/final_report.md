# ThreatLens: Multi-Model Classification for Cybersecurity Threat Detection

## 1. Objective and design
ThreatLens compares classifiers on three binary security tasks. Three reusable classes do the work: `DataSetManager` (load, clean, split, preprocess), `ModelBenchmark` (train and evaluate) and `Visualizer` (figures). Each dataset has its own pipeline, and `main.py` runs them.

All studies use a stratified 80/20 split with `random_state=42`. Imputers and scalers are fitted on training data only.

## 2. Datasets
| Dataset | Positive class | Data used | Balance | Main challenge |
|---|---|---|---|---|
| Network (CSE-CIC-IDS2018, 03-02-2018) | Bot | 80,463 rows after cleaning a 100,000 sample | 82/18 | Imbalance, infinite values |
| Web phishing | Phishing | 11,256 URLs after removing 174 duplicates | 50/50 | Mixed feature scales |
| Android (Drebin) | Malware | 7,261 apps after removing duplicates | 76/24 | Sparse binary features |

## 3. Models
Logistic Regression (scaled and unscaled), KNN (k=3 and 11), Decision Tree (unlimited and depth 5), Random Forest and Gradient Boosting. SVC is also run on phishing and Android; it is skipped on network data because of runtime.

## 4. Results (test F1)
| Model | Network | Phishing | Android |
|---|---|---|---|
| Logistic Regression, scaled | 0.970 | 0.940 | 0.935 |
| Logistic Regression, unscaled | 0.952 | 0.799 | 0.927 |
| KNN, k=3 | 0.998 | 0.932 | 0.927 |
| KNN, k=11 | 0.998 | 0.930 | 0.912 |
| Decision Tree, unlimited | 0.998 | 0.932 | 0.879 |
| Decision Tree, depth 5 | 0.997 | 0.916 | 0.821 |
| Random Forest | 0.997 | 0.959 | 0.944 |
| Gradient Boosting | 0.999 | 0.946 | 0.930 |
| SVC (RBF) | not run | 0.954 | 0.944 |

Scores are not comparable across datasets, because the tasks and class balances differ.

## 5. Comparative analysis
**Best model.** Gradient Boosting leads on network data and Random Forest on phishing. On Android, Random Forest and SVC are effectively tied. Prioritising recall changes the answer only for Android, where scaled Logistic Regression misses the fewest malware apps (28, against 31 for Random Forest).

**Overfitting and underfitting.** The unlimited Decision Tree overfits clearly on Android (F1 1.000 train, 0.879 test) and on phishing (1.000 train, 0.932 test). Random Forest also fits training data almost perfectly but generalises better. A depth-5 tree underfits Android. On network data most models show little train/test gap.

**Feature scaling.** It matters most for phishing, where Logistic Regression F1 rises from 0.799 to 0.940, because features range from 0/1 flags to large counts. It matters little for Android, whose features are already binary. Trees do not need it.

**Class imbalance.** On network data, scaled Logistic Regression is 99.0% accurate yet misses 161 Bot flows. Recall and F1 are therefore more informative than accuracy.

## 6. Recommendation
Tree ensembles are the strongest general choice across the three tasks. Where a missed threat costs more than a false alarm, choose by false negatives: Gradient Boosting for network traffic, Random Forest for phishing and scaled Logistic Regression for Android.

## 7. Limitations
- One train/test split, with no cross-validation or hyperparameter tuning.
- The network study covers one day and one attack type, so its near-perfect scores may not generalise.
- All datasets are fixed snapshots, and attackers change their methods over time.
