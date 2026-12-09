"""Web phishing detection pipeline for ThreatLens (Member 2).

Run from the repo root:  python -m pipelines.phishing_pipeline
"""

import os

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
EDA_FEATURES = [
    "length_url",
    "nb_dots",
    "nb_www",
    "ratio_digits_url",
    "google_index",
    "page_rank",
    "domain_age",
    "web_traffic",
]


class PhishingPipeline:
    """Object-oriented pipeline for phishing EDA, benchmarking, and trade-off analysis."""

    def __init__(self, cfg=None):
        self.cfg = dict(CONFIG if cfg is None else cfg)
        self.figures_dir = os.path.join(self.cfg["output_dir"], "figures")
        self.tables_dir = os.path.join(self.cfg["output_dir"], "tables")

        self.dm = None
        self.viz = None
        self.bench = None
        self.inspection = None
        self.df = None
        self.results_df = None
        self.depth_df = None
        self.notes = {}

    @staticmethod
    def find_placeholders(df, target_col):
        """Count -1 values per column. In this dataset -1 often means 'unknown'."""
        features = df.drop(columns=[target_col]).select_dtypes(include="number")
        counts = (features == -1).sum()
        return counts[counts > 0].sort_values(ascending=False).to_dict()

    @staticmethod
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

    def load_and_clean(self):
        """Load, inspect, plot missing values, and clean the dataset."""
        os.makedirs(self.tables_dir, exist_ok=True)
        cfg = self.cfg

        self.dm = DataSetManager(
            cfg["csv_path"],
            cfg["target_col"],
            cfg["dataset_name"],
            positive_label=cfg["positive_label"],
            drop_cols=cfg["drop_cols"],
            test_size=cfg["test_size"],
            random_state=cfg["random_state"],
            sample_n=cfg["sample_n"],
            task=cfg["task"],
        )
        self.viz = Visualizer(self.figures_dir, cfg["dataset_name"])

        self.dm.load()
        self.inspection = self.dm.inspect()
        self.viz.plot_missing_values(self.dm.df)
        self.df = self.dm.clean()

        target = cfg["target_col"]
        self.notes = {
            "placeholder_minus_one": self.find_placeholders(self.df, target),
            "correlated_pairs": self.find_correlated_pairs(self.df, target),
            "constant_cols_dropped": self.dm.constant_cols,
            "n_rows_after_cleaning": len(self.df),
        }

    def run_eda(self):
        """Generate exploratory plots for class balance, correlations, and features."""
        cfg = self.cfg
        target = cfg["target_col"]
        df = self.df

        self.viz.plot_class_balance(
            df[target], title="Class balance (phishing vs legitimate)"
        )

        # Numeric copy of the target so it can appear in the heatmap
        df_num = df.copy()
        df_num["is_phishing"] = (df[target] == cfg["positive_label"]).astype(int)
        num = df_num.drop(columns=[target])
        top_corr = num.corr()["is_phishing"].drop("is_phishing").abs().nlargest(14).index
        self.viz.plot_correlation_heatmap(num[list(top_corr) + ["is_phishing"]], top_n=15)

        features = [f for f in EDA_FEATURES if f in df.columns][:6]
        self.viz.plot_feature_distributions(df, target, features)
        self.viz.plot_outliers(df, features)

    def train_and_benchmark(self):
        """Split data, train default models, run depth sweep, and save CSV tables."""
        self.dm.split()
        self.bench = ModelBenchmark(self.dm, random_state=self.cfg["random_state"])
        self.bench.register_default_models()
        self.results_df = self.bench.run_all()
        if self.bench.errors:
            print("WARNING: some models failed:", self.bench.errors)
        self.depth_df = self.bench.depth_sweep()
        self.bench.save_results(self.tables_dir)

    def plot_diagnostics(self):
        """Plot confusion matrices, model comparisons, depth curve, and FP/FN."""
        labels = self.dm.class_labels
        self.viz.plot_all_confusion_matrices(self.bench.get_confusion_matrices(), labels)
        self.viz.plot_model_comparison(self.results_df)
        self.viz.plot_train_vs_test(self.results_df, metric="f1")
        self.viz.plot_depth_curve(self.depth_df)
        self.viz.plot_fp_fn(self.bench.get_fp_fn())

    def analyze_tradeoffs(self):
        """Plot feature importances and record security trade-offs and overfitting gaps."""
        rf_importance = self.bench.get_feature_importances("RandomForest")
        lr_importance = self.bench.get_feature_importances("LogReg (scaled)")
        self.viz.plot_feature_importance(
            rf_importance,
            top_n=15,
            title="Random Forest feature importance",
            fname="feature_importance_rf.png",
        )
        self.viz.plot_feature_importance(
            lr_importance,
            top_n=15,
            title="Logistic Regression |coefficient|",
            fname="feature_importance_lr.png",
        )

        top_rf = list(rf_importance.head(10).index)
        top_lr = list(lr_importance.head(10).index)
        self.notes["top_rf_features"] = top_rf
        self.notes["top_lr_features"] = top_lr
        self.notes["shared_top10_features"] = [f for f in top_rf if f in top_lr]

        df_res = self.results_df
        self.notes["best_by_f1"] = df_res.sort_values("f1", ascending=False).iloc[0]["model"]
        self.notes["best_by_recall"] = df_res.sort_values("recall", ascending=False).iloc[0]["model"]
        self.notes["fewest_false_negatives"] = df_res.sort_values("fn").iloc[0]["model"]
        self.notes["fewest_false_positives"] = df_res.sort_values("fp").iloc[0]["model"]

        gap = df_res.assign(f1_gap=df_res["train_f1"] - df_res["f1"])
        self.notes["f1_gap"] = gap.set_index("model")["f1_gap"].round(4).to_dict()

    def print_summary(self):
        """Print the benchmark table and top models by security metric."""
        print("\n--- Summary ---")
        print(self.bench.get_summary_table().to_string(index=False))
        for key in ["best_by_f1", "best_by_recall", "fewest_false_negatives", "fewest_false_positives"]:
            print(f"{key}: {self.notes[key]}")

    def run(self):
        """Run the full EDA and model comparison for the phishing dataset."""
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
    """Run the phishing pipeline with an optional config dictionary."""
    return PhishingPipeline(cfg).run()


if __name__ == "__main__":
    PhishingPipeline().run()
