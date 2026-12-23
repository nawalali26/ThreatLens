"""Smoke tests for DataSetManager. Run: python -m pytest tests"""

import numpy as np
import pandas as pd
import pytest

from src.dataset_manager import DataSetManager


def make_manager(tmp_path, labels=("Benign", "Bot"), **kwargs):
    """Write a small synthetic CSV and return a manager for it."""
    rng = np.random.default_rng(0)
    n = 200
    df = pd.DataFrame({
        "a": rng.normal(50, 10, n),
        "b": rng.normal(5, 2, n),
        "Label": [labels[i % len(labels)] for i in range(n)],
    })
    df.loc[0, "a"] = np.inf
    path = tmp_path / "data.csv"
    df.to_csv(path, index=False)
    return DataSetManager(str(path), "Label", "test", **kwargs)


def test_split_keeps_shapes_and_class_ratio(tmp_path):
    dm = make_manager(tmp_path)
    dm.split()
    assert len(dm.X_train) == 160 and len(dm.X_test) == 40
    assert dm.y_train.mean() == pytest.approx(0.5)
    assert dm.y_test.mean() == pytest.approx(0.5)


def test_imputer_and_scaler_use_train_only(tmp_path):
    dm = make_manager(tmp_path)
    dm.split()
    pre = dm.build_preprocessor(True)
    pre.fit(dm.X_train)
    steps = pre.named_transformers_["num"].named_steps
    assert np.allclose(steps["imputer"].statistics_, dm.X_train.median())
    filled = dm.X_train.fillna(dm.X_train.median())
    assert np.allclose(steps["scaler"].mean_, filled.mean())


def test_inf_handled_and_train_is_standardised(tmp_path):
    dm = make_manager(tmp_path)
    dm.split()
    X_train, X_test, _, _ = dm.get_processed(True)
    assert np.isfinite(X_train).all() and np.isfinite(X_test).all()
    assert np.allclose(X_train.mean(axis=0), 0, atol=1e-9)
    assert np.allclose(X_train.std(axis=0), 1)


def test_wrong_positive_label_raises(tmp_path):
    dm = make_manager(tmp_path, positive_label="bot")
    with pytest.raises(ValueError, match="not found"):
        dm.split()


def test_binary_with_three_attack_labels_raises(tmp_path):
    dm = make_manager(tmp_path, labels=("DoS", "Bot", "Web"))
    with pytest.raises(ValueError, match="3 labels"):
        dm.split()
