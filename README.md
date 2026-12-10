# ThreatLens: Multi-Model Machine Learning for Cybersecurity Threat Detection

A Python machine learning project that trains and compares nine scikit-learn classifiers on three cybersecurity datasets: network intrusion traffic, phishing web pages and Android malware. It is built from three reusable classes, each with one clear job: a `DataSetManager` that prepares the data, a `ModelBenchmark` that trains and scores the models, and a `Visualizer` that draws every figure.

The classes know nothing about any particular dataset. Each dataset has its own small pipeline file that plugs into them, so the same code produces comparable results for all three. Every model is trained on the exact same train/test split, and preprocessing is fitted on the training data only, so no test information leaks in.

> **Project status:** the three shared classes and the phishing pipeline are implemented. See [Roadmap](#roadmap) for what is left.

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
- **Phishing:** balanced classes, 87 engineered features, no missing values and no duplicates. Six constant columns are dropped. This makes it the cleanest place to study error types.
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

Test set of 2,286 URLs (20% stratified split, `random_state=42`). Phishing is the positive class.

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
| Logistic Regression (unscaled) | 0.804 | 0.800 | 0.803 | 0.801 | 223 | 219 |

What the numbers show:

- **Scaling matters for linear models.** Logistic regression scores 0.940 scaled and 0.804 unscaled, because features range from 0/1 flags to URL lengths in the hundreds.
- **Full-depth trees overfit.** Both the full-depth tree and the forest reach 100% training accuracy. Test accuracy of the tree peaks near depth 12 and then drops slightly.
- **The forest beats a single tree** by about 2.7 points of accuracy, which is the variance reduction bagging is meant to give.
- **KNN is cautious.** Both KNN models have the highest precision (0.950) but the lowest recall of the main models, so they let more phishing links through.
- **Random Forest wins on both error types.** It has the fewest false negatives (46), which matters most for a bank-grade filter, and the fewest false positives (44), which matters most for a browser extension. KNN is the weakest choice for a strict filter, with 94 to 99 phishing links let through.

### Network intrusion and Android malware

Not run yet.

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
data/network/<chosen CSE-CIC-IDS2018 day file(s)>.csv
data/android/<Drebin CSV file>.csv
```

### Run a pipeline

From the repository root:

```bash
python -m pipelines.phishing_pipeline
```

A phishing run takes roughly 25 seconds. It prints the dataset summary and the results table, then writes the figures and tables to `outputs/phishing/`. Running all datasets together through `main.py` is planned (see [Roadmap](#roadmap)).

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

Tests use `pytest`. The visualizer tests generate dummy data and check that each plot method creates a file and returns its path, including with nine long model names so that labels do not overlap.

```bash
pip install pytest
python -m pytest tests/ -q
```

The `tests/` folder is currently listed in `.gitignore`, so the test files are not part of the repository.

---

## Design decisions

| Topic | Decision |
|---|---|
| Random seed | `random_state=42` everywhere |
| Split | Stratified 80/20, shared by all models |
| Leakage | Imputer and scaler are fitted on the training split only |
| Missing values | Median imputation |
| Scaling | Standard scaling for logistic regression, KNN and SVC. Trees and forests use unscaled data |
| Averaging | Weighted precision, recall and F1, so the same code works for multi-class tasks |
| Positive class | The threat class (phishing, malicious) is encoded as 1 |
| Identifier columns | The raw `url` text is dropped because the engineered features already describe it |
| Constant columns | Dropped during cleaning, since they carry no information |
| Logistic regression | `max_iter=1000`, raised from the default to avoid convergence warnings |
| Random Forest | 200 trees |
| Paths | Relative to the repository root, no absolute paths |
| Output layout | Each dataset writes to its own `outputs/<dataset>/` folder |
| Failures | A model that fails is recorded in `ModelBenchmark.errors` and the rest still run |

---

## Known limitations

- **Only the phishing dataset has been run.** The network and Android pipelines are still empty.
- **`-1` placeholders are not treated as missing.** Some phishing features use `-1` to mean "unknown". The pipeline counts them but the median imputer still treats them as real values.
- **One split, no cross-validation.** The results come from a single 80/20 split, so differences of a few tenths of a point between models are not significant.
- **Default decision threshold only.** Predictions use the standard 0.5 cutoff, so the trade-off between false positives and false negatives comes from choosing a model, not from adjusting the threshold.
- **Hyperparameters are not tuned.** The models use mostly default settings, apart from `max_iter`, the forest size and the two k values.
- **Logistic regression may warn about convergence.** The unscaled model in particular can hit the iteration limit.
- **The wide confusion-matrix figure.** All models are drawn in one row, so with nine models the image is very wide.
- **Tests are not tracked.** The `tests/` folder is ignored by git.
- **Static features only.** The phishing features were extracted from a fixed snapshot of pages, so a real filter would face newer and adversarial URLs that the dataset does not contain.

---

## Roadmap

- [x] `DataSetManager`: load, inspect, clean, stratified split, leakage-free preprocessing
- [x] `ModelBenchmark`: nine models, metrics, confusion matrices, depth sweep, importances
- [x] `Visualizer`: EDA and diagnostic figures
- [x] Phishing pipeline with figures and tables
- [ ] Network intrusion pipeline (sampled subset, class imbalance)
- [ ] Android malware pipeline (215 binary features)
- [ ] `main.py` to run one or all pipelines and build a combined summary
- [ ] Treat `-1` placeholders as missing values in the phishing data
- [ ] Grid layout for the confusion-matrix figure
- [ ] Demo notebooks and the written reports
- [ ] Pin exact versions in `requirements.txt`
- [ ] Optional: cross-validation for more reliable comparisons

---