import os

import numpy as np
import pandas as pd

from src.dataset_manager import DataSetManager
from src.visualizer import Visualizer
from src.model_benchmark import ModelBenchmark


CONFIG = {
    "dataset_name": "network",
    "csv_path": "data/network/03-02-2018.csv",
    "target_col": "Label",
    "positive_label": None,
    "task": "binary",
    "drop_cols": ["Timestamp", "Dst Port"],
    "sample_n": 100000,
    "test_size": 0.2,
    "random_state": 42,
    "output_dir": "outputs/network",
}


class NetworkPipeline:

    def __init__(self, cfg):
        self.cfg = cfg

        self.output_dir = cfg["output_dir"]
        self.figures_dir = os.path.join(self.output_dir, "figures")
        self.tables_dir = os.path.join(self.output_dir, "tables")

        os.makedirs(self.figures_dir, exist_ok=True)
        os.makedirs(self.tables_dir, exist_ok=True)

        self.dm = DataSetManager(
            csv_path=cfg["csv_path"],
            target_col=cfg["target_col"],
            dataset_name=cfg["dataset_name"],
            positive_label=cfg["positive_label"],
            drop_cols=cfg["drop_cols"],
            test_size=cfg["test_size"],
            random_state=cfg["random_state"],
            sample_n=cfg["sample_n"],
            task=cfg["task"]
        )

        self.visualizer = Visualizer(
            self.figures_dir,
            dataset_name=cfg["dataset_name"]
        )

        self.benchmark = None
        self.inspection = None
        self.depth_df = None
        self.results = None
        self.notes = {}

    def load_and_clean(self):
        """Load, inspect, and clean the network dataset."""

        print("\n========== LOADING DATA ==========")

        df = self.dm.load()

        self.notes["rows_before_cleaning"] = len(df)

        info = self.dm.inspect()
        self.inspection = info

        self.notes["duplicates_before_cleaning"] = info["n_duplicates"]
        self.notes["infinite_values"] = info["n_inf"]
        self.notes["missing_values"] = info["missing"]
        self.notes["constant_columns"] = info["constant_cols"]

        # Count infinities as missing, the same way clean() treats them
        self.visualizer.plot_missing_values(
            df.replace([np.inf, -np.inf], np.nan))

        print("\n========== CLEANING DATA ==========")

        self.dm.clean()

        self.notes["rows_after_cleaning"] = len(self.dm.df)
        self.notes["duplicates_removed"] = (
            self.notes["rows_before_cleaning"]
            - self.notes["rows_after_cleaning"]
        )

        print("Rows before cleaning:", self.notes["rows_before_cleaning"])
        print("Rows after cleaning:", self.notes["rows_after_cleaning"])

        return self.dm.df

    def perform_eda(self):
        """Generate exploratory data analysis plots."""

        print("\n========== EXPLORATORY DATA ANALYSIS ==========")

        df = self.dm.df

        # 1. Class distribution
        self.visualizer.plot_class_balance(
            df[self.cfg["target_col"]],
            title="Network Intrusion Class Distribution"
        )

        # 2. Correlation heatmap
        numeric_df = df.select_dtypes(include="number")

        self.visualizer.plot_correlation_heatmap(
            numeric_df,
            top_n=20
        )

        # 3. Feature distributions and outliers (dataset uses short names)
        features = [
            "Flow Duration",
            "Flow Byts/s",
            "Flow Pkts/s",
            "Pkt Len Mean",
            "Fwd Pkt Len Mean",
            "Bwd Pkt Len Mean",
        ]
        features = [col for col in features if col in df.columns]

        if features:
            # Log scale for skewed values; a copy, so model data is unchanged
            plot_df = np.log1p(df[features].clip(lower=0))
            plot_df.columns = [f"log1p({col})" for col in features]
            log_features = list(plot_df.columns)
            plot_df[self.cfg["target_col"]] = df[self.cfg["target_col"]]

            self.visualizer.plot_feature_distributions(
                plot_df, self.cfg["target_col"], log_features)
            self.visualizer.plot_outliers(plot_df, log_features)

        print("EDA plots generated successfully.")

        self.notes["eda_features"] = features

    def prepare_data(self):
        """Split the data and prepare scaled/unscaled features."""

        print("\n========== DATA PREPARATION ==========")

        self.dm.split()

        # Both scaled and unscaled versions are prepared
        # by ModelBenchmark when each model is evaluated.
        self.dm.get_processed(True)
        self.dm.get_processed(False)

        print("Training rows:", len(self.dm.y_train))
        print("Testing rows:", len(self.dm.y_test))
        print("Features:", len(self.dm.feature_names))

    def run_benchmark(self):
        """Train and evaluate all registered classification models."""

        print("\n========== MODEL BENCHMARKING ==========")

        self.benchmark = ModelBenchmark(
            data_manager=self.dm,
            random_state=self.cfg["random_state"]
        )

        # Register required models and Gradient Boosting.
        # SVC is excluded because it can be expensive on 100k rows.
        self.benchmark.register_default_models(include_bonus=False)

        # Add Gradient Boosting as the fifth model.
        from sklearn.ensemble import GradientBoostingClassifier

        self.benchmark.register(
            "GradientBoosting",
            GradientBoostingClassifier(
                random_state=self.cfg["random_state"]
            ),
            False
        )

        self.results = self.benchmark.run_all()

        print("\n========== MODEL RESULTS ==========")
        print(self.results.to_string(index=False))

        if self.benchmark.errors:
            print("\nModels that could not run:")
            for name, error in self.benchmark.errors.items():
                print(name, ":", error)

        return self.results

    def generate_evaluation_plots(self):
        """Generate all model evaluation and comparison plots."""

        print("\n========== GENERATING EVALUATION PLOTS ==========")

        if self.results is None or self.results.empty:
            raise RuntimeError("Run the benchmark before generating plots.")

        # 1. Confusion matrices
        confusion_matrices = self.benchmark.get_confusion_matrices()

        self.visualizer.plot_all_confusion_matrices(
            confusion_matrices,
            labels=self.dm.class_labels
        )

        # 2. Model comparison
        self.visualizer.plot_model_comparison(
            self.results,
            metrics=(
                "test_accuracy",
                "precision",
                "recall",
                "f1"
            )
        )

        # 3. Training versus testing performance
        self.visualizer.plot_train_vs_test(
            self.results,
            metric="accuracy"
        )

        # 4. Decision tree depth sweep
        self.depth_df = self.benchmark.depth_sweep()

        self.visualizer.plot_depth_curve(self.depth_df)

        # 5. Feature importance of the best model (matches the report)
        importances = self.benchmark.get_feature_importances(
            "GradientBoosting"
        )

        self.visualizer.plot_feature_importance(
            importances,
            top_n=15,
            title="Gradient Boosting feature importance"
        )

        # 6. False positives and false negatives
        fp_fn = self.benchmark.get_fp_fn()

        self.visualizer.plot_fp_fn(fp_fn)

        # Save FP/FN values
        fp_fn.to_csv(
            os.path.join(self.tables_dir, "fp_fn_summary.csv"),
            index=False
        )

        print("Evaluation plots generated.")

    def save_statistics(self):
        """Save dataset statistics and model results."""

        print("\n========== SAVING RESULTS ==========")

        # Dataset summary
        pd.DataFrame([
            {
                "metric": "Rows before cleaning",
                "value": self.notes["rows_before_cleaning"]
            },
            {
                "metric": "Rows after cleaning",
                "value": self.notes["rows_after_cleaning"]
            },
            {
                "metric": "Duplicates before cleaning",
                "value": self.notes["duplicates_before_cleaning"]
            },
            {
                "metric": "Infinite values before cleaning",
                "value": self.notes["infinite_values"]
            }
        ]).to_csv(
            os.path.join(self.tables_dir, "dataset_summary.csv"),
            index=False
        )

        # Class distribution
        self.dm.df[self.cfg["target_col"]].value_counts().rename_axis(
            "class"
        ).reset_index(
            name="count"
        ).to_csv(
            os.path.join(self.tables_dir, "class_distribution.csv"),
            index=False
        )

        # Model benchmark results and depth sweep
        self.benchmark.save_results(self.tables_dir)

        print("All tables saved.")

    def run(self):
        """Execute the complete network intrusion detection pipeline."""

        self.load_and_clean()
        self.perform_eda()
        self.prepare_data()

        self.run_benchmark()
        self.generate_evaluation_plots()
        self.save_statistics()

        print("\n========== PIPELINE COMPLETED ==========")

        return {
            "dataset": self.cfg["dataset_name"],
            "inspection": self.inspection,
            "results_df": self.results,
            "depth_df": self.depth_df,
            "figures_dir": self.figures_dir,
            "notes": self.notes,
        }


def run(cfg=None):
    """Run the network intrusion detection pipeline."""

    if cfg is None:
        cfg = CONFIG

    pipeline = NetworkPipeline(cfg)

    return pipeline.run()


if __name__ == "__main__":
    run()