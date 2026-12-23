import os
import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np


class Visualizer:

    def __init__(self, output_dir, dataset_name="", dpi=150):
        """Initialize the visualizer."""
        self.output_dir = output_dir
        self.dataset_name = dataset_name
        self.dpi = dpi

        os.makedirs(output_dir, exist_ok=True)
        sns.set_theme(style="whitegrid")

    def _save(self, fig, fname):
        """Save and close the figure."""
        path = os.path.join(self.output_dir, fname)

        fig.tight_layout()
        fig.savefig(path, dpi=self.dpi, bbox_inches="tight")
        plt.close(fig)

        return path

    def plot_class_balance(self, y, title=None, fname="class_balance.png"):
        """Plot class distribution."""
        fig, ax = plt.subplots(figsize=(7, 5))

        sns.countplot(x=pd.Series(y).astype(str), ax=ax)

        ax.set_title(title or f"Class Balance - {self.dataset_name}")
        ax.set_xlabel("Class")
        ax.set_ylabel("Count")

        return self._save(fig, fname)

    def plot_missing_values(self, df, fname="missing_values.png"):
        """Plot missing values in each column."""
        missing = df.isnull().sum()
        missing = missing[missing > 0]

        fig, ax = plt.subplots(figsize=(9, 5))

        if len(missing) == 0:
            ax.text(0.5, 0.5, "No Missing Values",
                    ha="center", va="center")
            ax.set_axis_off()
        else:
            missing.sort_values().plot(kind="barh", ax=ax)

        ax.set_title(f"Missing Values - {self.dataset_name}")
        ax.set_xlabel("Number of Missing Values")

        return self._save(fig, fname)

    def plot_correlation_heatmap(
        self, df, top_n=20, fname="correlation_heatmap.png"
    ):
        """Plot correlations between numeric features."""
        numeric_df = df.select_dtypes(include=np.number)

        if numeric_df.empty:
            raise ValueError("No numeric columns found.")

        corr = numeric_df.corr()

        if len(corr.columns) > top_n:
            selected = corr.abs().sum().nlargest(top_n).index
            corr = corr.loc[selected, selected]

        fig, ax = plt.subplots(figsize=(9, 7))

        sns.heatmap(corr, annot=len(corr) <= 15,
                    cmap="coolwarm", center=0, ax=ax)

        ax.set_title(f"Correlation Heatmap - {self.dataset_name}")

        return self._save(fig, fname)

    def plot_feature_distributions(
        self, df, target_col, features,
        fname="feature_dist_by_class.png"
    ):
        """Plot feature distributions for each class."""
        features = [f for f in features if f in df.columns]

        if not features:
            raise ValueError("No valid features found.")

        rows = int(np.ceil(len(features) / 2))

        fig, axes = plt.subplots(
            rows, 2, figsize=(12, 4 * rows), squeeze=False
        )

        for i, feature in enumerate(features):
            sns.histplot(
                data=df,
                x=feature,
                hue=target_col,
                kde=True,
                ax=axes.flat[i]
            )

            axes.flat[i].set_title(feature)

        for i in range(len(features), rows * 2):
            axes.flat[i].set_visible(False)

        fig.suptitle(f"Feature Distributions - {self.dataset_name}")

        return self._save(fig, fname)

    def plot_outliers(
        self, df, features, fname="outliers_boxplot.png"
    ):
        """Plot boxplots to identify outliers."""
        features = [f for f in features if f in df.columns]

        if not features:
            raise ValueError("No valid features found.")

        fig, axes = plt.subplots(
            1, len(features),
            figsize=(5 * len(features), 5),
            squeeze=False
        )

        for i, feature in enumerate(features):
            sns.boxplot(y=df[feature], ax=axes[0, i])
            axes[0, i].set_title(feature)

        fig.suptitle(f"Outlier Analysis - {self.dataset_name}")

        return self._save(fig, fname)

    def plot_confusion_matrix(self, cm, labels, title, fname):
        """Plot a confusion matrix."""
        fig, ax = plt.subplots(figsize=(6, 5))

        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=labels,
            yticklabels=labels,
            ax=ax
        )

        ax.set_title(f"{title} - {self.dataset_name}")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")

        return self._save(fig, fname)

    def plot_all_confusion_matrices(
        self, cms, labels, fname="confusion_matrices.png"
    ):
        """Plot confusion matrices for all models."""
        if not cms:
            raise ValueError("No confusion matrices provided.")

        cols = min(4, len(cms))
        rows = int(np.ceil(len(cms) / cols))
        fig, axes = plt.subplots(
            rows, cols,
            figsize=(5 * cols, 4.5 * rows),
            squeeze=False
        )
        for extra in axes.flat[len(cms):]:
            extra.set_visible(False)

        for i, (name, cm) in enumerate(cms.items()):
            sns.heatmap(
                cm,
                annot=True,
                fmt="d",
                cmap="Blues",
                xticklabels=labels,
                yticklabels=labels,
                ax=axes.flat[i]
            )

            axes.flat[i].set_title(name)
            axes.flat[i].set_xlabel("Predicted")
            axes.flat[i].set_ylabel("Actual")

        fig.suptitle(f"Confusion Matrices - {self.dataset_name}")

        return self._save(fig, fname)

    def plot_model_comparison(
        self,
        results_df,
        metrics=("accuracy", "precision", "recall", "f1"),
        fname="model_comparison.png"
    ):
        """Compare model performance."""
        df = results_df.set_index("model")
        # run_all() names the test accuracy "test_accuracy", so fall back to that
        columns = [m if m in df.columns else "test_" + m for m in metrics]
        data = df[columns]
        data.columns = list(metrics)

        fig, ax = plt.subplots(figsize=(max(10, len(df) * 1.2), 6))

        data.plot(kind="bar", ax=ax)

        ax.set_title(f"Model Comparison - {self.dataset_name}")
        ax.set_xlabel("Models")
        ax.set_ylabel("Score")
        ax.set_ylim(max(0, data.min().min() - 0.05), 1.0)  # zoom in: scores are close together
        ax.grid(axis="x", visible=False)
        ax.legend(title="Metrics", loc="upper left", bbox_to_anchor=(1.01, 1))
        plt.setp(ax.get_xticklabels(), rotation=45, ha="right")

        return self._save(fig, fname)

    def plot_train_vs_test(
        self, results_df, metric="f1",
        fname="train_vs_test.png"
    ):
        """Compare training and testing scores."""
        df = results_df.set_index("model")
        # run_all() names the test F1 plain "f1" but test accuracy "test_accuracy"
        test_col = f"test_{metric}" if f"test_{metric}" in df.columns else metric
        data = df[[f"train_{metric}", test_col]]

        fig, ax = plt.subplots(figsize=(max(10, len(df) * 1.2), 6))

        data.plot(kind="bar", ax=ax)

        ax.set_title(f"Train vs Test {metric.upper()}")
        ax.set_xlabel("Models")
        ax.set_ylabel("Score")
        ax.set_ylim(max(0, data.min().min() - 0.05), 1.0)
        ax.grid(axis="x", visible=False)
        ax.legend(["Train", "Test"], loc="upper left", bbox_to_anchor=(1.01, 1))
        plt.setp(ax.get_xticklabels(), rotation=45, ha="right")

        return self._save(fig, fname)

    def plot_depth_curve(
        self, depth_df, fname="decision_tree_depth_curve.png"
    ):
        """Plot decision tree accuracy at different depths."""
        fig, ax = plt.subplots(figsize=(8, 5))

        # evenly spaced positions keep "None" (unlimited) at the far right
        x = range(len(depth_df))
        labels = ["None" if pd.isna(d) else str(int(d))
                  for d in depth_df["max_depth"]]
        ax.plot(x, depth_df["train_accuracy"], marker="o", label="Training")
        ax.plot(x, depth_df["test_accuracy"], marker="o", label="Testing")
        ax.set_xticks(list(x), labels)

        ax.set_title(f"Decision Tree Depth - {self.dataset_name}")
        ax.set_xlabel("Maximum Depth")
        ax.set_ylabel("Accuracy")
        ax.legend()

        return self._save(fig, fname)

    def plot_feature_importance(
        self, importances, top_n=15, title="",
        fname="feature_importance.png"
    ):
        """Plot the most important features."""
        data = importances.abs().nlargest(top_n).sort_values()

        fig, ax = plt.subplots(figsize=(9, 6))

        data.plot(kind="barh", ax=ax)

        ax.set_title(title or f"Feature Importance - {self.dataset_name}")
        ax.set_xlabel("Importance")
        ax.set_ylabel("Features")

        return self._save(fig, fname)

    def plot_fp_fn(self, results_df, fname="fp_vs_fn.png"):
        """Compare false positives and false negatives."""
        data = results_df.set_index("model")[["fp", "fn"]]

        fig, ax = plt.subplots(figsize=(10, 6))

        data.plot(kind="bar", ax=ax)

        ax.set_title(f"False Positives vs False Negatives - {self.dataset_name}")
        ax.set_xlabel("Models")
        ax.set_ylabel("Number of Errors")
        ax.grid(axis="x", visible=False)
        ax.legend(["False Positives", "False Negatives"], loc="upper left", bbox_to_anchor=(1.01, 1))
        plt.setp(ax.get_xticklabels(), rotation=45, ha="right")

        return self._save(fig, fname)