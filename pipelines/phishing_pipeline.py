"""Web phishing detection pipeline for ThreatLens (Member 2).

Run from the repo root:  python -m pipelines.phishing_pipeline
"""
import os

import numpy as np
import pandas as pd

from src.dataset_manager import DataSetManager
from src.model_benchmark import ModelBenchmark
from src.visualizer import Visualizer

CONFIG = {
    "dataset_name": "phishing",
    "csv_path": "data/phishing/dataset_phishing.csv",
    "target_col": "status",
    "positive_label": "phishing",   # phishing = 1, legitimate = 0
    "task": "binary",
    "drop_cols": ["url"],           # raw text identifier; engineered features already describe it
    "sample_n": None,
    "test_size": 0.2,
    "random_state": 42,
    "output_dir": "outputs/phishing",
}

# Features we would like to look at in the EDA (only the ones that exist are used)
EDA_FEATURES = ["length_url", "nb_dots", "nb_www", "ratio_digits_url",
                "google_index", "page_rank", "domain_age", "web_traffic"]


def find_placeholders(df, target_col):
    """Count -1 values per column. In this dataset -1 often means 'unknown'."""
    features = df.drop(columns=[target_col]).select_dtypes(include="number")
    counts = (features == -1).sum()
    return counts[counts > 0].sort_values(ascending=False).to_dict()


def find_correlated_pairs(df, target_col, threshold=0.9):
    """List feature pairs with |correlation| above the threshold."""
    corr = df.drop(columns=[target_col]).select_dtypes(include="number").corr().abs()
    pairs = []
    names = list(corr.columns)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            if corr.iloc[i, j] > threshold:
                pairs.append((names[i], names[j], round(float(corr.iloc[i, j]), 3)))
    return pairs


def run(cfg=CONFIG):
    """Run the full EDA and model comparison for the phishing dataset.

    Args:
        cfg: dict with the settings from CONFIG.
    Returns:
        dict with keys: dataset, inspection, results_df, depth_df, figures_dir, notes.
    """
    out_dir = cfg["output_dir"]
    figures_dir = os.path.join(out_dir, "figures")
    tables_dir = os.path.join(out_dir, "tables")
    os.makedirs(tables_dir, exist_ok=True)

    dm = DataSetManager(
        cfg["csv_path"], cfg["target_col"], cfg["dataset_name"],
        positive_label=cfg["positive_label"], drop_cols=cfg["drop_cols"],
        test_size=cfg["test_size"], random_state=cfg["random_state"],
        sample_n=cfg["sample_n"], task=cfg["task"])
    viz = Visualizer(figures_dir, cfg["dataset_name"])

    # ---- 1. Load, inspect, clean ----
    dm.load()
    inspection = dm.inspect()            # raw view: duplicates, missing, constant columns
    viz.plot_missing_values(dm.df)
    df = dm.clean()                      # inf -> NaN, drop url, duplicates, constant columns

    # ---- 2. EDA (at least 3 plots) ----
    target = cfg["target_col"]
    viz.plot_class_balance(df[target], title="Class balance (phishing vs legitimate)")

    df_num = df.copy()                   # numeric copy of the target so it can appear in the heatmap
    df_num["is_phishing"] = (df[target] == cfg["positive_label"]).astype(int)
    # Visualizer ranks features by overall correlation, so pick the ones most related to the label here
    num = df_num.drop(columns=[target])
    top_corr = num.corr()["is_phishing"].drop("is_phishing").abs().nlargest(14).index
    viz.plot_correlation_heatmap(num[list(top_corr) + ["is_phishing"]], top_n=15)

    features = [f for f in EDA_FEATURES if f in df.columns][:6]
    viz.plot_feature_distributions(df, target, features)
    viz.plot_outliers(df, features)

    notes = {
        "placeholder_minus_one": find_placeholders(df, target),
        "correlated_pairs": find_correlated_pairs(df, target),
        "constant_cols_dropped": dm.constant_cols,
        "n_rows_after_cleaning": len(df),
    }

    # ---- 3. Split and model ----
    dm.split()
    bench = ModelBenchmark(dm, random_state=cfg["random_state"])
    bench.register_default_models()
    results_df = bench.run_all()
    if bench.errors:  # run_all() hides model failures in this dict, so show them
        print("WARNING: some models failed:", bench.errors)
    depth_df = bench.depth_sweep()
    bench.save_results(tables_dir)

    # ---- 4. Diagnostic plots ----
    labels = dm.class_labels
    viz.plot_all_confusion_matrices(bench.get_confusion_matrices(), labels)
    viz.plot_model_comparison(results_df)
    viz.plot_train_vs_test(results_df, metric="f1")
    viz.plot_depth_curve(depth_df)
    viz.plot_fp_fn(bench.get_fp_fn())

    # ---- 5. Security trade-off + feature importance ----
    rf_importance = bench.get_feature_importances("RandomForest")
    lr_importance = bench.get_feature_importances("LogReg (scaled)")
    viz.plot_feature_importance(rf_importance, top_n=15, title="Random Forest feature importance",
                                fname="feature_importance_rf.png")
    viz.plot_feature_importance(lr_importance, top_n=15, title="Logistic Regression |coefficient|",
                                fname="feature_importance_lr.png")

    top_rf = list(rf_importance.head(10).index)
    top_lr = list(lr_importance.head(10).index)
    notes["top_rf_features"] = top_rf
    notes["top_lr_features"] = top_lr
    notes["shared_top10_features"] = [f for f in top_rf if f in top_lr]

    # Which model is best depends on what we care about
    notes["best_by_f1"] = results_df.sort_values("f1", ascending=False).iloc[0]["model"]
    notes["best_by_recall"] = results_df.sort_values("recall", ascending=False).iloc[0]["model"]
    notes["fewest_false_negatives"] = results_df.sort_values("fn").iloc[0]["model"]
    notes["fewest_false_positives"] = results_df.sort_values("fp").iloc[0]["model"]

    # Overfitting: gap between train and test F1
    gap = results_df.assign(f1_gap=results_df["train_f1"] - results_df["f1"])
    notes["f1_gap"] = gap.set_index("model")["f1_gap"].round(4).to_dict()

    print("\n--- Summary ---")
    print(bench.get_summary_table().to_string(index=False))
    for key in ["best_by_f1", "best_by_recall", "fewest_false_negatives", "fewest_false_positives"]:
        print(f"{key}: {notes[key]}")

    return {"dataset": cfg["dataset_name"], "inspection": inspection,
            "results_df": results_df, "depth_df": depth_df,
            "figures_dir": figures_dir, "notes": notes}


if __name__ == "__main__":
    run()