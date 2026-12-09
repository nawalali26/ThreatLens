import os
import time

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier


RESULT_COLUMNS = [
    "model", "scaled", "train_accuracy", "test_accuracy",
    "precision", "recall", "f1", "train_f1",
    "fit_time_s", "predict_time_s", "tn", "fp", "fn", "tp"
]


class ModelBenchmark:

    def __init__(self, data_manager, average="weighted", random_state=42):
        self.data_manager = data_manager
        self.average = average
        self.random_state = random_state

        self.registered_models = []
        self.trained_models = {}
        self.confusion_matrices = {}
        self.results = None
        self.depth_results = None
        self.errors = {}

    def register(self, name: str, estimator, scaled: bool) -> None:
        """Register a model for benchmarking.

        Args:
            name: Unique model name.
            estimator: Untrained scikit-learn model.
            scaled: Whether to use scaled features.

        Raises:
            ValueError: If the model name already exists.
        """
        for registered_name, _, _ in self.registered_models:
            if name == registered_name:
                raise ValueError(f"Model name already registered: {name}")

        self.registered_models.append((name, clone(estimator), bool(scaled)))

    def register_default_models(self, include_bonus=True) -> None:
        """Register the required models and optional bonus models.

        Args:
            include_bonus: Whether to include SVC and GradientBoosting.
        """
        random_state = self.random_state

        self.register(
            "LogReg (scaled)",
            LogisticRegression(max_iter=1000, random_state=random_state),
            True
        )

        self.register(
            "LogReg (unscaled)",
            LogisticRegression(max_iter=1000, random_state=random_state),
            False
        )

        self.register(
            "KNN k=3",
            KNeighborsClassifier(n_neighbors=3, n_jobs=-1),
            True
        )

        self.register(
            "KNN k=11",
            KNeighborsClassifier(n_neighbors=11, n_jobs=-1),
            True
        )

        self.register(
            "DecisionTree (full depth)",
            DecisionTreeClassifier(random_state=random_state),
            False
        )

        self.register(
            "DecisionTree (max_depth=5)",
            DecisionTreeClassifier(max_depth=5, random_state=random_state),
            False
        )

        self.register(
            "RandomForest",
            RandomForestClassifier(
                n_estimators=200,
                random_state=random_state,
                n_jobs=-1
            ),
            False
        )

        if include_bonus:
            self.register(
                "SVC (RBF)",
                SVC(kernel="rbf", random_state=random_state),
                True
            )

            self.register(
                "GradientBoosting",
                GradientBoostingClassifier(random_state=random_state),
                False
            )

    def _get_average_method(self, target_values):
        """Choose the averaging method based on the number of classes."""
        if len(np.unique(target_values)) == 2:
            return "binary"

        return self.average

    def run_all(self) -> pd.DataFrame:
        """Train and evaluate all registered models.

        Returns:
            DataFrame containing the evaluation results.
        """
        if not self.registered_models:
            raise RuntimeError(
                "No models registered. Call register_default_models() first."
            )

        self.trained_models = {}
        self.confusion_matrices = {}
        self.errors = {}

        result_rows = []

        for model_name, estimator, use_scaled_data in self.registered_models:
            try:
                X_train, X_test, y_train, y_test = (
                    self.data_manager.get_processed(use_scaled_data)
                )

                model = clone(estimator)

                average_method = self._get_average_method(y_train)

                class_labels = np.unique(
                    np.concatenate([
                        np.asarray(y_train),
                        np.asarray(y_test)
                    ])
                )

                start_time = time.perf_counter()
                model.fit(X_train, y_train)
                fit_time = time.perf_counter() - start_time

                start_time = time.perf_counter()
                test_predictions = model.predict(X_test)
                predict_time = time.perf_counter() - start_time

                train_predictions = model.predict(X_train)

                confusion_matrix_result = confusion_matrix(
                    y_test,
                    test_predictions,
                    labels=class_labels
                )

                model_result = {
                    "model": model_name,
                    "scaled": use_scaled_data,
                    "train_accuracy": accuracy_score(
                        y_train, train_predictions
                    ),
                    "test_accuracy": accuracy_score(
                        y_test, test_predictions
                    ),
                    "precision": precision_score(
                        y_test,
                        test_predictions,
                        average=average_method,
                        zero_division=0
                    ),
                    "recall": recall_score(
                        y_test,
                        test_predictions,
                        average=average_method,
                        zero_division=0
                    ),
                    "f1": f1_score(
                        y_test,
                        test_predictions,
                        average=average_method,
                        zero_division=0
                    ),
                    "train_f1": f1_score(
                        y_train,
                        train_predictions,
                        average=average_method,
                        zero_division=0
                    ),
                    "fit_time_s": fit_time,
                    "predict_time_s": predict_time,
                    "tn": np.nan,
                    "fp": np.nan,
                    "fn": np.nan,
                    "tp": np.nan
                }

                if confusion_matrix_result.shape == (2, 2):
                    (
                        model_result["tn"],
                        model_result["fp"],
                        model_result["fn"],
                        model_result["tp"]
                    ) = (
                        int(value)
                        for value in confusion_matrix_result.ravel()
                    )

                result_rows.append(model_result)

                self.trained_models[model_name] = model
                self.confusion_matrices[model_name] = (
                    confusion_matrix_result
                )

            except Exception as error:
                self.errors[model_name] = (
                    f"{type(error).__name__}: {error}"
                )

        self.results = pd.DataFrame(
            result_rows,
            columns=RESULT_COLUMNS
        )

        return self.results.copy()

    def _check_results_available(self):
        """Check whether model evaluation has been completed."""
        if self.results is None:
            raise RuntimeError("No results yet. Call run_all() first.")

    def get_confusion_matrices(self) -> dict:
        """Return the confusion matrix of each successfully trained model."""
        self._check_results_available()
        return dict(self.confusion_matrices)

    def get_summary_table(self, sort_by="f1") -> pd.DataFrame:
        """Return model results sorted by the selected column.

        Args:
            sort_by: Column used to sort the results.

        Returns:
            Sorted results DataFrame.
        """
        self._check_results_available()

        if sort_by not in self.results.columns:
            raise ValueError(
                f"Unknown column {sort_by}. "
                f"Choose from {list(self.results.columns)}"
            )

        ascending_order = sort_by in (
            "fit_time_s", "predict_time_s", "fp", "fn"
        )

        return self.results.sort_values(
            sort_by,
            ascending=ascending_order
        ).reset_index(drop=True)

    def get_fp_fn(self) -> pd.DataFrame:
        """Return false positives, false negatives and their rates.

        Returns:
            DataFrame containing FP, FN, FPR and FNR for binary models.
        """
        self._check_results_available()

        binary_results = self.results.dropna(
            subset=["tn", "fp", "fn", "tp"]
        )

        if binary_results.empty:
            raise ValueError(
                "FP/FN analysis requires a successful binary classification model."
            )

        error_results = binary_results[["model", "fp", "fn"]].copy()

        error_results["fpr"] = (
            binary_results["fp"] /
            (binary_results["fp"] + binary_results["tn"]).replace(0, np.nan)
        )

        error_results["fnr"] = (
            binary_results["fn"] /
            (binary_results["fn"] + binary_results["tp"]).replace(0, np.nan)
        )

        return error_results.reset_index(drop=True)

    def depth_sweep(self, depths=(1, 2, 3, 5, 8, 12, 20, None)) -> pd.DataFrame:
        """Evaluate Decision Trees with different maximum depths.

        Args:
            depths: Maximum depths to test. None means unlimited depth.

        Returns:
            DataFrame containing training and testing accuracy.
        """
        X_train, X_test, y_train, y_test = (
            self.data_manager.get_processed(False)
        )

        depth_rows = []

        for max_depth in depths:
            decision_tree = DecisionTreeClassifier(
                max_depth=max_depth,
                random_state=self.random_state
            )

            decision_tree.fit(X_train, y_train)

            depth_rows.append({
                "max_depth": max_depth,
                "train_accuracy": accuracy_score(
                    y_train,
                    decision_tree.predict(X_train)
                ),
                "test_accuracy": accuracy_score(
                    y_test,
                    decision_tree.predict(X_test)
                )
            })

        self.depth_results = pd.DataFrame(
            depth_rows,
            columns=[
                "max_depth",
                "train_accuracy",
                "test_accuracy"
            ]
        )

        return self.depth_results.copy()

    def get_feature_importances(self, model_name) -> pd.Series:
        """Return sorted feature importance values for a trained model.

        Args:
            model_name: Name of the trained model.

        Returns:
            Series containing feature names and their importance values.
        """
        self._check_results_available()

        if model_name not in self.trained_models:
            raise KeyError(
                f"No trained model named {model_name}. "
                f"Available models: {list(self.trained_models)}"
            )

        model = self.trained_models[model_name]

        if hasattr(model, "feature_importances_"):
            importance_values = np.asarray(
                model.feature_importances_,
                dtype=float
            )

        elif hasattr(model, "coef_"):
            importance_values = np.abs(
                np.asarray(model.coef_, dtype=float)
            ).mean(axis=0)

        else:
            raise ValueError(
                f"{model_name} does not provide feature importances "
                "or coefficients."
            )

        feature_names = list(self.data_manager.feature_names)

        if len(feature_names) != len(importance_values):
            raise ValueError(
                "Feature names and importance values have different lengths."
            )

        return pd.Series(
            importance_values,
            index=feature_names
        ).sort_values(ascending=False)

    def save_results(self, out_dir) -> None:
        """Save the summary and decision tree depth results as CSV files.

        Args:
            out_dir: Directory where the CSV files will be saved.
        """
        self._check_results_available()

        os.makedirs(out_dir, exist_ok=True)

        self.get_summary_table().to_csv(
            os.path.join(out_dir, "summary.csv"),
            index=False
        )

        if self.depth_results is None:
            self.depth_sweep()

        self.depth_results.to_csv(
            os.path.join(out_dir, "depth_sweep.csv"),
            index=False
        )