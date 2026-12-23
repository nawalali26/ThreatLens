# ThreatLens: Multi-Model Machine Learning for Cybersecurity Threat Detection

A Python machine learning project that trains and compares nine scikit-learn classifiers on three cybersecurity datasets: network intrusion traffic, phishing web pages and Android malware. It is built from three reusable classes, each with one clear job: a `DataSetManager` that prepares the data, a `ModelBenchmark` that trains and scores the models, and a `Visualizer` that draws every figure.

The classes know nothing about any particular dataset. Each dataset has its own small pipeline file that plugs into them, so the same code produces comparable results for all three. Every model is trained on the exact same train/test split, and preprocessing is fitted on the training data only, so no test information leaks in.

> **Project status:** all three pipelines, their reports and the final report (`reports/final_report.md`) are complete.

---

## Table of contents

- [What it does](#what-it-does)
- [Figures](#figures)
- [Datasets](#datasets)
- [Models compared](#models-compared)
- [Results](#results)
- [How the pipeline works](#how-the-pipeline-works)
- [Classes](#classes)
- [Architecture](#architecture)
- [Project structure](#project-structure)
- [Running the project](#running-the-project)
- [Usage from code](#usage-from-code)
- [Testing](#testing)
- [Design decisions](#design-decisions)
- [Known limitations](#known-limitations)
- [Roadmap](#roadmap)
- [Team and contributions](#team-and-contributions)

---

## What it does

- **Loads and inspects a dataset.** Shape, data types, missing values, infinite values, duplicate rows, class counts and constant columns are checked and printed before any modelling.
- **Cleans without leaking.** Infinite values become missing values, duplicates and constant columns are dropped, and identifier columns (such as the raw `url` text) are removed. Imputation and scaling are not done here. They happen later, after the split.
- **Splits once.** A stratified 80/20 train/test split with `random_state=42` is shared by every model.
- **Preprocesses on training data only.** A median imputer and a standard scaler are fitted on the training set and then applied to the test set. Scaled and unscaled versions are cached separately.
- **Trains nine classifiers** in one workflow and records accuracy, precision, recall, F1, train scores, timings and the confusion matrix counts for each.
- **Sweeps decision-tree depth** to show where a single tree starts to overfit.
- **Exposes feature importance** for tree models and the absolute coefficients for logistic regression.
- **Separates error types.** For a binary task it reports false positives and false negatives per model, which matters in security, where a missed threat costs more than a false alarm.
- **Saves every figure and table** under `outputs/<dataset>/`, so the report can reference them directly.
- **Catches model failures.** If one model fails to train, the others still run and the error is recorded instead of crashing the benchmark.

---

## Figures

All figures are produced by the `Visualizer` class and saved to `outputs/phishing/figures/`.

**Class balance.** The phishing dataset is split exactly 50/50, so accuracy is a fair headline metric.

![Class balance](outputs/phishing/figures/class_balance.png)

**Model comparison.** Grouped bars of accuracy, precision, recall and F1 for every model.

![Model comparison](outputs/phishing/figures/model_comparison.png)

**Train vs test.** The gap between the paired bars makes overfitting visible.

![Train vs test](outputs/phishing/figures/train_vs_test.png)

**False positives vs false negatives.** A false negative is a phishing link let through. A false positive is a legitimate site blocked.

![FP vs FN](outputs/phishing/figures/fp_vs_fn.png)

<details>
<summary>More figures</summary>

![Correlation heatmap](outputs/phishing/figures/correlation_heatmap.png)

![Feature distributions by class](outputs/phishing/figures/feature_dist_by_class.png)

![Outliers](outputs/phishing/figures/outliers_boxplot.png)

![Decision tree depth curve](outputs/phishing/figures/decision_tree_depth_curve.png)

![Random Forest feature importance](outputs/phishing/figures/feature_importance_rf.png)

![Logistic Regression coefficients](outputs/phishing/figures/feature_importance_lr.png)

![Confusion matrices](outputs/phishing/figures/confusion_matrices.png)

![Missing values](outputs/phishing/figures/missing_values.png)

</details>

---

## Datasets

| Dataset | Task | Role of the user | Source |
|---|---|---|---|
| **Network Intrusion** (CSE-CIC-IDS2018) | Benign vs. malicious traffic flows | SOC junior analyst building a traffic triage classifier | [Kaggle](https://www.kaggle.com/datasets/solarmainframe/ids-intrusion-csv) |
| **Web Phishing Detection** | Phishing vs. legitimate URL | Builder of a browser or email-gateway link filter | [Kaggle](https://www.kaggle.com/datasets/shashwatwork/web-page-phishing-detection-dataset) |
| **Android Malware** (Drebin) | Malware vs. benign app | Builder of an app-store pre-screening check | [Kaggle](https://www.kaggle.com/datasets/shashwatwork/android-malware-dataset-for-machine-learning) |

Each dataset stresses the models in a different way:

- **Network:** strong class imbalance, missing and infinite values in flow-rate columns, and skewed features.
- **Phishing:** balanced classes, 87 engineered features and no missing values. Dropping the `url` column reveals 174 duplicate rows, which are removed, along with six constant columns. This makes it the cleanest place to study error types.
- **Android:** 215 binary indicator features, which is ideal for seeing an unconstrained tree overfit and a forest reduce variance.

---

## Models compared

| Model | Family | Scaled | Why it is included |
|---|---|---|---|
| Logistic Regression | Linear | Yes and no | Baseline, and shows what scaling changes |
| K-Nearest Neighbors, k=3 and k=11 | Distance-based | Yes | Shows the bias/variance effect of k |
| Decision Tree, full depth and `max_depth=5` | Tree | No | Shows overfitting and the effect of limiting depth |
| Random Forest (200 trees) | Bagging ensemble | No | Compared against a single tree |
| SVC (RBF) | Kernel (bonus) | Yes | Strong non-linear baseline |
| Gradient Boosting | Boosting ensemble (bonus) | No | Strong tabular baseline |

---

## Results

### Phishing detection

After removing duplicates there are 11,256 URLs. The test set has 2,252 URLs (1,143 legitimate and 1,109 phishing), from a 20% stratified split with `random_state=42`. Phishing is the positive class. The full write-up is in [`reports/phishing_report.md`](reports/phishing_report.md).

| Model | Accuracy | Precision | Recall | F1 | FP | FN |
|---|---|---|---|---|---|---|
| Random Forest | 0.960 | 0.960 | 0.959 | 0.959 | 44 | 46 |
| SVC (RBF) | 0.954 | 0.954 | 0.953 | 0.954 | 51 | 52 |
| Gradient Boosting | 0.946 | 0.940 | 0.951 | 0.946 | 67 | 54 |
| Logistic Regression (scaled) | 0.940 | 0.940 | 0.940 | 0.940 | 67 | 67 |
| KNN k=3 | 0.935 | 0.950 | 0.915 | 0.932 | 53 | 94 |
| Decision Tree (full depth) | 0.933 | 0.932 | 0.931 | 0.932 | 75 | 76 |
| KNN k=11 | 0.933 | 0.950 | 0.911 | 0.930 | 53 | 99 |
| Decision Tree (max_depth=5) | 0.918 | 0.925 | 0.907 | 0.916 | 82 | 103 |
| Logistic Regression (unscaled) | 0.802 | 0.797 | 0.801 | 0.799 | 226 | 221 |

What the numbers show:

- **Scaling matters for linear and distance models.** Logistic regression scores 0.940 scaled and 0.802 unscaled, and the unscaled model does not converge even at `max_iter=1000`. KNN without scaling loses about 10 points of F1 (0.932 to 0.832 for k=3). Features range from 0/1 flags to URL lengths in the hundreds.
- **Full-depth trees overfit.** Both the full-depth tree and the forest reach 100% training accuracy. Test accuracy of the tree peaks near depth 12 and then drops slightly.
- **The forest beats a single tree** by about 2.7 points of accuracy, which is the variance reduction bagging is meant to give.
- **KNN is cautious.** Both KNN models have the highest precision (0.950) but the lowest recall of the main models, so they let more phishing links through.
- **Noise stress test.** With Gaussian noise of 0.5 standard deviations added to the features, F1 falls from 0.959 to 0.927 for Random Forest and from 0.932 to 0.867 for the single deep tree. The forest degrades much less because averaging many trees cancels out noise.
- **Random Forest wins on both error types.** It has the fewest false negatives (46), which matters most for a bank-grade filter, and the fewest false positives (44), which matters most for a browser extension. KNN is the weakest choice for a strict filter, with 94 to 99 phishing links let through.

### Android malware detection

After removing duplicates there are 7,261 apps. The test set has 1,453 apps (1,109 benign and 344 malware), from the same kind of stratified 20% split. Malware is the positive class. The full write-up is in [`reports/android_report.md`](reports/android_report.md).

| Model | Accuracy | Precision | Recall | F1 | FP | FN |
|---|---|---|---|---|---|---|
| Random Forest | 0.975 | 0.981 | 0.910 | 0.944 | 6 | 31 |
| SVC (RBF) | 0.975 | 0.984 | 0.907 | 0.944 | 5 | 32 |
| Logistic Regression (scaled) | 0.970 | 0.952 | 0.919 | 0.935 | 16 | 28 |
| Gradient Boosting | 0.968 | 0.972 | 0.892 | 0.930 | 9 | 37 |
| Logistic Regression (unscaled) | 0.966 | 0.951 | 0.904 | 0.927 | 16 | 33 |
| KNN k=3 | 0.966 | 0.951 | 0.904 | 0.927 | 16 | 33 |
| KNN k=11 | 0.960 | 0.958 | 0.869 | 0.912 | 13 | 45 |
| Decision Tree (full depth) | 0.942 | 0.869 | 0.890 | 0.879 | 46 | 38 |
| Decision Tree (max_depth=5) | 0.908 | 0.763 | 0.890 | 0.821 | 95 | 38 |

What the numbers show:

- **Random Forest and SVC are practically tied** for the highest accuracy (97.45%) and F1 (0.944).
- **Scaled logistic regression misses the least malware** (28 apps), which makes it a good fit for a pre-screen with human review.
- **The full-depth tree overfits.** Its F1 falls from 1.000 in training to 0.879 in testing, while the forest reaches 0.944.
- **Scaling matters little here** (F1 0.935 against 0.927), because the features are already 0/1.

![Android model comparison](outputs/android/figures/model_comparison.png)

![Android false positives vs false negatives](outputs/android/figures/fp_vs_fn.png)

### Network intrusion

Benign vs. Bot traffic from the 03-02-2018 file (16,093 test rows). SVC is skipped because of runtime.

| Model | Test acc | Precision | Recall | F1 | FP | FN |
|---|---|---|---|---|---|---|
| Gradient Boosting | 0.9998 | 0.999 | 0.999 | 0.999 | 2 | 2 |
| Decision Tree (full depth) | 0.999 | 0.999 | 0.997 | 0.998 | 2 | 9 |
| KNN k=3 | 0.999 | 0.998 | 0.998 | 0.998 | 6 | 6 |
| KNN k=11 | 0.999 | 0.997 | 0.999 | 0.998 | 10 | 4 |
| Decision Tree (max_depth=5) | 0.999 | 0.997 | 0.997 | 0.997 | 8 | 9 |
| Random Forest | 0.999 | 0.997 | 0.997 | 0.997 | 8 | 9 |
| Logistic Regression (scaled) | 0.990 | 0.998 | 0.944 | 0.970 | 5 | 161 |
| Logistic Regression (unscaled) | 0.983 | 0.965 | 0.940 | 0.952 | 98 | 173 |

Scores this high come from one capture day and one attack type, so they may not generalise. See `reports/network_report.md`.

---

## How the pipeline works

Every dataset follows the same sequence. Only the configuration differs.

1. **Load** the CSV (one file, or several concatenated, with optional stratified sampling for huge files).
2. **Inspect** the raw data and print a summary.
3. **Clean:** replace infinities, drop duplicates, constant columns and listed identifier columns.
4. **EDA:** class balance, missing values, correlation heatmap, feature distributions by class and outlier boxplots.
5. **Split** once, stratified, with a fixed seed.
6. **Preprocess** on the training set only, then apply to the test set.
7. **Benchmark** all registered models, plus a decision-tree depth sweep.
8. **Diagnostics:** confusion matrices, model comparison, train vs test, depth curve, false positives vs false negatives and feature importance.
9. **Save** figures and CSV tables, and return a result dictionary.

---

## Classes

| Class | File | Responsibility |
|---|---|---|
| `DataSetManager` | `src/dataset_manager.py` | Load, inspect, clean, split and preprocess without leakage. Encodes the target (the positive class becomes 1) |
| `ModelBenchmark` | `src/model_benchmark.py` | Register models, train them on the shared split, compute metrics, confusion matrices, depth sweep, importances and the FP/FN table |
| `Visualizer` | `src/visualizer.py` | Draw and save every EDA and diagnostic figure with a consistent style |
| `PhishingPipeline` | `pipelines/phishing_pipeline.py` | Dataset-specific steps: configuration, `-1` placeholder and correlated-pair checks, EDA choices, trade-off analysis |
| `AndroidPipeline` | `pipelines/android_pipeline.py` | Dataset-specific steps for Drebin: `?` placeholder counts, permission and API prevalence by class, overfitting analysis |

**Division of labour:** the pipeline decides what to do, `DataSetManager` prepares the data, `ModelBenchmark` produces numbers, and `Visualizer` turns them into pictures. The shared classes never import from `pipelines/`.

---

## Architecture

### Components

```mermaid
flowchart LR
    CSV["data/&lt;dataset&gt;/*.csv"] --> DM["DataSetManager<br/>load, inspect, clean, split, preprocess"]
    DM --> MB["ModelBenchmark<br/>train, evaluate, compare"]
    DM -- "EDA dataframes" --> VZ["Visualizer<br/>all figures"]
    MB -- "results, matrices, importances" --> VZ

    P["pipelines/&lt;dataset&gt;_pipeline.py<br/>CONFIG and run(cfg)"] --> DM
    P --> MB
    P --> VZ

    VZ --> FIG["outputs/&lt;dataset&gt;/figures"]
    MB --> TAB["outputs/&lt;dataset&gt;/tables"]
    P --> MAIN["main.py<br/>run one or all pipelines"]
```

### Preventing data leakage

```mermaid
flowchart TD
    A([Raw dataframe]) --> B["clean():<br/>inf to NaN, drop duplicates,<br/>constant and identifier columns"]
    B --> C["split():<br/>stratified 80/20, random_state=42"]
    C --> D[Train set]
    C --> E[Test set]
    D --> F["Fit imputer (and scaler)<br/>on TRAIN only"]
    F --> G[Transform train]
    F --> H[Transform test]
    E --> H
    G --> I[Fit models]
    H --> J[Evaluate models]
    I --> J
```

---

## Project structure

```
ThreatLens/
├── main.py                       runs one or all pipelines
├── requirements.txt
├── src/
│   ├── __init__.py               exports the three classes
│   ├── dataset_manager.py        DataSetManager
│   ├── visualizer.py             Visualizer
│   └── model_benchmark.py        ModelBenchmark
├── pipelines/
│   ├── network_pipeline.py       CSE-CIC-IDS2018
│   ├── phishing_pipeline.py      web phishing detection
│   └── android_pipeline.py       Drebin Android malware
├── notebooks/                    one demo notebook per dataset plus a final demo
├── data/                         raw CSVs (git-ignored)
├── outputs/
│   ├── network/{figures,tables}/
│   ├── phishing/{figures,tables}/
│   ├── android/{figures,tables}/
│   └── combined/                 cross-dataset summary
└── reports/                      written report per dataset plus the final report
```

Pipelines import from `src/`, never the reverse. Each dataset writes only to its own folder under `outputs/`, so nothing overwrites another dataset's results.

---

## Running the project

**Requirements:** Python 3.10 or newer, with NumPy, Pandas, Matplotlib, Seaborn and scikit-learn.

```bash
git clone https://github.com/nawalali26/ThreatLens.git
cd ThreatLens

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python -c "from src import DataSetManager, Visualizer, ModelBenchmark; print('ok')"
```

### Data

Raw datasets are not committed. Download each file from the Kaggle links above and place it like this:

```
data/phishing/dataset_phishing.csv
data/network/03-02-2018.csv
data/android/drebin-215-dataset-5560malware-9476-benign.csv
```

### Run the pipelines

From the repository root:

```bash
python main.py --dataset all        # or: network, phishing, android
```

Each pipeline writes its figures and tables to `outputs/<dataset>/`. When all three datasets run, `main.py` also saves `outputs/combined/summary.csv`. The network run takes a few minutes.

The demo notebooks are in `notebooks/`: `00_final_demo.ipynb` covers all three datasets, and `01` to `03` cover one each.

---

## Usage from code

Every pipeline exposes a `CONFIG` dictionary and a `run(cfg)` function, so any of them can be called from a script or notebook.

```python
from pipelines.phishing_pipeline import run, CONFIG

result = run(CONFIG)
result["results_df"]      # one row per model: metrics, train scores, timings, tn/fp/fn/tp
result["depth_df"]        # decision-tree depth sweep
result["figures_dir"]     # where the PNGs were saved
result["notes"]           # best models, top features, overfitting gaps
```

The shared classes can also be used directly:

```python
from src import DataSetManager, Visualizer, ModelBenchmark

dm = DataSetManager("data/phishing/dataset_phishing.csv", "status", "phishing",
                    positive_label="phishing", drop_cols=["url"])
dm.load(); dm.inspect(); dm.clean(); dm.split()

bench = ModelBenchmark(dm)
bench.register_default_models()
results = bench.run_all()

viz = Visualizer("outputs/phishing/figures", "phishing")
viz.plot_model_comparison(results)
```

| Method | Purpose |
|---|---|
| `DataSetManager.load()`, `inspect()`, `clean()`, `split()` | Prepare the data |
| `DataSetManager.get_processed(scale)` | Train and test arrays, fitted on the training set only |
| `ModelBenchmark.register(name, estimator, scaled)` | Add a custom model |
| `ModelBenchmark.register_default_models()` | Add the nine standard models |
| `ModelBenchmark.run_all()` | Train and evaluate everything, return a results table |
| `ModelBenchmark.depth_sweep()` | Train and test accuracy over tree depths |
| `ModelBenchmark.get_feature_importances(name)` | Importances or absolute coefficients |
| `ModelBenchmark.get_fp_fn()` | False positive and false negative counts |
| `Visualizer.plot_*()` | Save a figure and return its path |

Every `Visualizer` method saves a PNG, closes the figure and returns the saved path.

---

## Testing

Testing and final verification: **Abdullah Shafiq**. Unit tests for `DataSetManager`: **Ali Abdullah**.

The three pipelines, `main.py` and the demo notebooks were run and their results checked.

---

## Design decisions

| Topic | Decision |
|---|---|
| Random seed | `random_state=42` everywhere |
| Split | Stratified 80/20, shared by all models |
| Leakage | Imputer and scaler are fitted on the training split only |
| Missing values | Median imputation |
| Scaling | Standard scaling for logistic regression, KNN and SVC. Trees and forests use unscaled data |
| Averaging | Binary precision, recall and F1 for the positive (threat) class on two-class tasks; weighted for multi-class |
| Positive class | The threat class (phishing, malicious) is encoded as 1 |
| Identifier columns | The raw `url` text is dropped because the engineered features already describe it |
| Duplicates | Removed before the split, so identical rows cannot appear in both train and test |
| `-1` placeholders | Kept as plain numbers (not turned into NaN) so trees can use "unknown" as a signal. This is a deliberate choice, see limitations |
| Constant columns | Dropped during cleaning, since they carry no information |
| Logistic regression | `max_iter=1000`, raised from the default. The scaled model converges, the unscaled one still warns |
| Random Forest | 200 trees |
| Paths | Relative to the repository root, no absolute paths |
| Output layout | Each dataset writes to its own `outputs/<dataset>/` folder |
| Failures | A model that fails is recorded in `ModelBenchmark.errors` and the rest still run |

---

## Known limitations

- **`-1` placeholders are kept as numbers.** `domain_age` is `-1` in about 15.7% of phishing rows. Trees can use this as an "unknown" signal, but logistic regression and KNN just see a small number.
- **One split, no cross-validation.** The results come from a single 80/20 split, so differences of a few tenths of a point between models are not significant.
- **Default decision threshold only.** Predictions use the standard 0.5 cutoff, so the trade-off between false positives and false negatives comes from choosing a model, not from adjusting the threshold.
- **Hyperparameters are not tuned.** The models use mostly default settings, apart from `max_iter`, the forest size and the two k values.
- **Unscaled logistic regression does not converge** within 1,000 iterations. It is kept on purpose to show the effect of scaling.
- **Reputation features need outside lookups.** `google_index`, `page_rank` and `domain_age` rank among the top features, but a brand-new legitimate site may not have them. The data is also a fixed snapshot, so a model trained on it will age.
- **The raw phishing CSV is still tracked** in git (`data/phishing/dataset_phishing.csv`), even though `data/*/*.csv` is in `.gitignore`. It needs `git rm --cached`.
- **Static features only.** The phishing features were extracted from a fixed snapshot of pages, so a real filter would face newer and adversarial URLs that the dataset does not contain.

---

## Roadmap

- [x] `DataSetManager`: load, inspect, clean, stratified split, leakage-free preprocessing
- [x] `ModelBenchmark`: nine models, metrics, confusion matrices, depth sweep, importances
- [x] `Visualizer`: EDA and diagnostic figures
- [x] Phishing pipeline with figures and tables
- [x] Phishing report and demo notebook
- [x] Android pipeline code (215 binary features)
- [x] Android pipeline run, with figures, tables, report and demo notebook
- [x] Network intrusion pipeline (sampled subset, class imbalance)
- [x] `main.py` to run one or all pipelines and build a combined summary
- [x] Grid layout for the confusion-matrix figure
- [x] Network demo notebook, network report and the final report
- [ ] Optional: cross-validation for more reliable comparisons

---

## Team and contributions

| Member | Shared class | Dataset study | Other work |
|---|---|---|---|
| **Nawal Ali** | `ModelBenchmark`: model training, metrics, depth sweep, feature importance | Android malware: pipeline, results, report and demo notebook | Repository setup and initial structure commit |
| **Ali Abdullah** | `DataSetManager`: loading, cleaning, splitting and leakage-free preprocessing | Network intrusion: pipeline, results, report and demo notebook | Unit tests for `DataSetManager` |
| **Abdullah Shafiq** (team lead) | `Visualizer`: all EDA and diagnostic figures | Web phishing: pipeline, results, report and demo notebook | Team lead: task division and project structure design. Integration: `main.py`, final demo notebook, final report, README, pinned requirements, `.gitignore` and repository cleanup, plot and layout fixes, regenerated results, pull request merges (including network intrusion), testing and final verification |
