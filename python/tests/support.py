"""Helpers the exporter's tests share."""

import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.datasets import load_iris


class Unknown(TransformerMixin, BaseEstimator):
    """A transformer no runtime supports, for the unsupported-step errors."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return np.asarray(X, dtype=float)


ROOT = Path(__file__).resolve().parents[2]


def iris_frame():
    data = load_iris(as_frame=True)
    return data.data, data.target


def churn_frame():
    X = pd.DataFrame(
        {
            "id": range(12),
            "plan": ["free", "pro", "team", np.nan] * 3,  # NaN: pandas 2 keeps a None as None, which scikit-learn does not call missing
            "tier": [1, 2, 3] * 4,
            "age": np.linspace(20, 60, 12),
        }
    )
    return X, pd.Series(["stay", "churn"] * 6)


def _booster_libraries():
    """xgboost and lightgbm, or skip: they're optional."""
    try:
        import lightgbm
        import xgboost
    except (ImportError, OSError) as e:  # OSError: no OpenMP runtime on macOS
        pytest.skip(f"xgboost and lightgbm aren't usable here: {e}")
    return xgboost, lightgbm


def _catboost():
    """catboost, or skip: it's optional."""
    try:
        import catboost
    except (ImportError, OSError) as e:
        pytest.skip(f"catboost isn't usable here: {e}")
    return catboost


def _runtime_checks(folder):
    binary = ROOT / "build" / "test" / "learnkit_test"
    if not binary.exists():
        pytest.skip("run `npm run test:cpp` first to build the C++ tests")
    result = subprocess.run([str(binary), "--fixtures", str(folder)], capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
