"""Android malware detection pipeline for ThreatLens (Member 3).

Dataset: Drebin static features (215 permission / API-call flags per app).
Run from the repo root:  python -m pipelines.android_pipeline
"""

import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.dataset_manager import DataSetManager
from src.model_benchmark import ModelBenchmark
from src.visualizer import Visualizer

CONFIG = {
    "dataset_name": "android",
    "csv_path": "data/android/drebin-215-dataset-5560malware-9476-benign.csv",
    "target_col": "class",
    "positive_label": "S",      # S = malware (1), B = benign (0). Verify against the CSV.
    "task": "binary",
    "drop_cols": [],
    "sample_n": None,
    "test_size": 0.2,
    "random_state": 42,
    "output_dir": "outputs/android",
}

# Substrings of feature names that are classic malware indicators
SUSPICIOUS_KEYWORDS = ["sms", "getdeviceid", "getsubscriberid", "getline1number",
                       "exec", "chmod", "read_phone_state", "install_packages"]


class AndroidPipeline:
    """EDA, benchmarking and trade-off analysis for the Android malware dataset."""

    def __init__(self, cfg=None):
        self.cfg = dict(CONFIG if cfg is None else cfg)
        self.figures_dir = os.path.join(self.cfg["output_dir"], "figures")
        self.tables_dir = os.path.join(self.cfg["output_dir"], "tables")
        self.dm = self.viz = self.bench = None
        self.inspection = self.df = self.results_df = self.depth_df = None
        self.notes = {}

    def _is_malware(self):
        """0/1 target: 1 = malware."""
        labels = self.df[self.cfg["target_col"]].astype(str).str.strip()
        return (labels == str(self.cfg["positive_label"])).astype(int)

    def _features(self):
        """Numeric feature columns of the cleaned data (target excluded)."""
        return self.df.drop(columns=[self.cfg["target_col"]]).select_dtypes(include="number")

    # ------------------------------------------------------------ load + clean
    def load_and_clean(self):
        """Load, count '?' placeholders, inspect, and clean (duplicates, constants)."""
        cfg = self.cfg
        os.makedirs(self.tables_dir, exist_ok=True)

        # '?' cells are turned into NaN by DataSetManager.load(), so count them first
        raw = pd.read_csv(cfg["csv_path"], dtype=str, keep_default_na=False)
        question = raw.apply(lambda col: col.str.strip() == "?")

        self.dm = DataSetManager(
            cfg["csv_path"], cfg["target_col"], cfg["dataset_name"],
            positive_label=cfg["positive_label"], drop_cols=cfg["drop_cols"],
            test_size=cfg["test_size"], random_state=cfg["random_state"],
            sample_n=cfg["sample_n"], task=cfg["task"],
        )
        self.viz = Visualizer(self.figures_dir, cfg["dataset_name"])

        self.dm.load()
        self.inspection = self.dm.inspect()
        self.viz.plot_missing_values(self.dm.df)
        rows_before = len(self.dm.df)
        self.df = self.dm.clean()

        self.notes = {
            "question_mark_cells": int(question.values.sum()),
            "question_mark_rows": int(question.any(axis=1).sum()),
            "rows_before_cleaning": rows_before,
            "duplicates_removed": self.inspection["n_duplicates"],
            "rows_after_cleaning": len(self.df),
            "constant_cols_dropped": self.dm.constant_cols,
        }

    # --------------------------------------------------------------------- EDA
    def run_eda(self):
        """Class balance, correlation heatmap, and feature prevalence by class."""
        y, feats = self._is_malware(), self._features()

        self.viz.plot_class_balance(self.df[self.cfg["target_col"]],
                                    title="Class balance (benign vs malware)")

        top = feats.corrwith(y).abs().fillna(0).nlargest(19).index
        heat = feats[top].assign(is_malware=y)
        self.viz.plot_correlation_heatmap(heat, top_n=20)

        # Share of apps with each feature present, per class
        prev = pd.DataFrame({"malware": feats[y == 1].mean(), "benign": feats[y == 0].mean()})
        prev["diff"] = prev["malware"] - prev["benign"]
        prev = prev.reindex(prev["diff"].abs().sort_values(ascending=False).index)
        prev.head(20).round(4).to_csv(os.path.join(self.tables_dir, "feature_prevalence.csv"))
        self._plot_prevalence(prev.head(10))
        self.notes["top_prevalence_features"] = prev.head(10).index.tolist()

    def _plot_prevalence(self, top):
        """Bar chart of the 10 features whose frequency differs most between classes."""
        top = top.iloc[::-1]
        pos = np.arange(len(top))
        fig, ax = plt.subplots(figsize=(9, 6))
        ax.barh(pos - 0.2, top["malware"], height=0.4, label="malware")
        ax.barh(pos + 0.2, top["benign"], height=0.4, label="benign")
        ax.set_yticks(pos)
        ax.set_yticklabels(top.index)
        ax.set_xlabel("Share of apps with the feature")
        ax.set_title("Top 10 features by prevalence gap - android")
        ax.legend()
        fig.tight_layout()
        fig.savefig(os.path.join(self.figures_dir, "feature_prevalence_by_class.png"),
                    dpi=150, bbox_inches="tight")
        plt.close(fig)

    # --------------------------------------------------------------- modelling
    def train_and_benchmark(self):
        """Split once, train all default models, run the depth sweep, save tables."""
        self.dm.split()
        self.bench = ModelBenchmark(self.dm, random_state=self.cfg["random_state"])
        self.bench.register_default_models()
        self.results_df = self.bench.run_all()
        if self.bench.errors:
            print("WARNING: some models failed:", self.bench.errors)
        self.depth_df = self.bench.depth_sweep()
        self.bench.save_results(self.tables_dir)

    def plot_diagnostics(self):
        """Confusion matrices, model comparison, train vs test, depth curve, FP/FN."""
        self.viz.plot_all_confusion_matrices(self.bench.get_confusion_matrices(),
                                             self.dm.class_labels)
        self.viz.plot_model_comparison(self.results_df)
        self.viz.plot_train_vs_test(self.results_df, metric="f1")
        self.viz.plot_depth_curve(self.depth_df)
        self.viz.plot_fp_fn(self.bench.get_fp_fn())

    def analyze_tradeoffs(self):
        """Feature importance, overfitting evidence, scaling effect, error trade-offs."""
        rf = self.bench.get_feature_importances("RandomForest")
        lr = self.bench.get_feature_importances("LogReg (scaled)")
        self.viz.plot_feature_importance(rf, top_n=15, title="Random Forest feature importance",
                                         fname="feature_importance_rf.png")
        self.viz.plot_feature_importance(lr, top_n=15, title="Logistic Regression |coefficient|",
                                         fname="feature_importance_lr.png")
        top_rf, top_lr = list(rf.head(10).index), list(lr.head(10).index)
        self.notes["top_rf_features"] = top_rf
        self.notes["top_lr_features"] = top_lr
        self.notes["suspicious_features_found"] = sorted(
            f for f in set(top_rf + top_lr)
            if any(k in f.lower() for k in SUSPICIOUS_KEYWORDS))

        res = self.results_df.set_index("model")
        self.notes["best_by_f1"] = res["f1"].idxmax()
        self.notes["best_by_recall"] = res["recall"].idxmax()
        self.notes["fewest_false_negatives"] = res["fn"].idxmin()
        self.notes["fewest_false_positives"] = res["fp"].idxmin()
        self.notes["f1_gap"] = (res["train_f1"] - res["f1"]).round(4).to_dict()

        # Binary flags share one scale, so scaling is expected to change little
        delta = res.loc["LogReg (scaled)", "f1"] - res.loc["LogReg (unscaled)", "f1"]
        self.notes["logreg_scaling_f1_delta"] = round(float(delta), 4)

        # Single tree: best depth vs full depth, then Random Forest vs that tree
        d = self.depth_df
        best = d.loc[d["test_accuracy"].idxmax()]
        self.notes["best_depth"] = None if pd.isna(best["max_depth"]) else int(best["max_depth"])
        self.notes["best_depth_test_accuracy"] = round(float(best["test_accuracy"]), 4)
        self.notes["full_depth_train_accuracy"] = round(float(d.iloc[-1]["train_accuracy"]), 4)
        self.notes["full_depth_test_accuracy"] = round(float(d.iloc[-1]["test_accuracy"]), 4)
        self.notes["rf_minus_dt_test_f1"] = round(float(
            res.loc["RandomForest", "f1"] - res.loc["DecisionTree (full depth)", "f1"]), 4)

    def print_summary(self):
        """Print the benchmark table and headline findings."""
        print("\n--- Summary ---")
        print(self.bench.get_summary_table().to_string(index=False))
        for key in ["best_by_f1", "best_by_recall", "fewest_false_negatives",
                    "best_depth", "full_depth_train_accuracy", "rf_minus_dt_test_f1",
                    "logreg_scaling_f1_delta", "suspicious_features_found"]:
            print(f"{key}: {self.notes[key]}")

    def run(self):
        """Run the full EDA and model comparison for the Android dataset."""
        self.load_and_clean()
        self.run_eda()
        self.train_and_benchmark()
        self.plot_diagnostics()
        self.analyze_tradeoffs()
        self.print_summary()
        return {
            "dataset": self.cfg["dataset_name"],
            "inspection": self.inspection,
            "results_df": self.results_df,
            "depth_df": self.depth_df,
            "figures_dir": self.figures_dir,
            "notes": self.notes,
        }


def run(cfg=None):
    """Run the Android pipeline with an optional config dictionary."""
    return AndroidPipeline(cfg).run()


if __name__ == "__main__":
    AndroidPipeline().run()