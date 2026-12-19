"""Imputers and MissingIndicator (cpp/Steps.cpp, cpp/Imputers.cpp)."""

import numbers
import numpy as np
from ..errors import ExportError
from ._base import _category_value, _float, _floats, _is_nan, register
from .ensembles import _nested_pipeline


def _missing_values(missing, owner):
    """An imputer's missing_values as the file holds it: null for NaN (or
    None in an object column), a number or a string."""
    if missing is None or _is_nan(missing):
        return None
    if isinstance(missing, str):
        return missing
    if isinstance(missing, (numbers.Real, np.number)) and not isinstance(missing, (bool, np.bool_)):
        return _float(missing, f"{owner}.missing_values")
    raise ExportError(
        f"{owner} missing_values={missing!r} isn't supported: use NaN, a number or a string",
        reason="invalid",
    )


@register("KNNImputer")
def _knn_imputer(step):
    if step.metric != "nan_euclidean":
        raise ExportError(
            "KNNImputer with a custom metric is Python code the runtime can't run: use 'nan_euclidean'",
            reason="python_code",
        )
    if step.weights not in ("uniform", "distance"):
        raise ExportError(
            "KNNImputer with a weights function is Python code the runtime can't run",
            reason="python_code",
        )
    if isinstance(step.missing_values, str):
        raise ExportError("KNNImputer on string columns isn't supported", reason="invalid")
    fit = np.array(step._fit_X, dtype=np.float64)
    mask = np.asarray(step._mask_fit_X)
    fit[mask] = np.nan  # written as null
    # Each column's mean over the rows that have it, as transform computes it
    # for a row that shares no column with any donor.
    means = [
        np.ma.array(step._fit_X[:, j], mask=mask[:, j]).mean() if not mask[:, j].all() else np.nan
        for j in range(fit.shape[1])
    ]
    return {
        "type": "KNNImputer",
        "missing_values": _missing_values(step.missing_values, "KNNImputer"),
        # scikit-learn takes every donor when it asks for more than there are.
        "n_neighbors": min(int(step.n_neighbors), fit.shape[0]),
        "weights": step.weights,
        "fit_X": [_floats(row, "KNNImputer._fit_X") for row in fit],
        "means": _floats(np.array(means, dtype=np.float64), "KNNImputer means"),
        "keep_empty_features": bool(getattr(step, "keep_empty_features", False)),
        "indicator": [int(i) for i in step.indicator_.features_] if step.add_indicator else None,
    }


@register("IterativeImputer")
def _iterative_imputer(step):
    if step.sample_posterior:
        raise ExportError(
            "IterativeImputer(sample_posterior=True) draws at random, which no file can repeat",
            reason="random",
        )
    if isinstance(step.missing_values, str):
        raise ExportError("IterativeImputer on string columns isn't supported", reason="invalid")
    empty = np.asarray(step._is_empty_feature)
    keep = bool(step.keep_empty_features)
    work = int(empty.size if keep else (~empty).sum())
    initial = _simple_imputer(step.initial_imputer_)
    stats = initial["statistics"]
    width = len(stats) if initial["keep_empty_features"] else sum(v is not None for v in stats)
    if width != work:
        raise ExportError(
            f"IterativeImputer(initial_strategy={step.initial_strategy!r}) keeps {width} columns in its initial "
            f"imputation but {work} after it: scikit-learn can't run it either", reason="invalid"
        )

    def bounds(values, what):
        v = np.broadcast_to(np.asarray(values, dtype=np.float64), (work,)).copy()
        v[np.isinf(v)] = np.nan  # no bound: null
        return _floats(v, what)

    sequence = []
    for s, triplet in enumerate(step.imputation_sequence_):
        doc = _nested_pipeline("IterativeImputer", s, triplet.estimator, "regression")
        sequence.append({
            "feature": int(triplet.feat_idx),
            "neighbors": [int(c) for c in triplet.neighbor_feat_idx],
            "steps": doc["steps"],
        })
    return {
        "type": "IterativeImputer",
        "missing_values": _missing_values(step.missing_values, "IterativeImputer"),
        "initial": initial,
        "empty": [int(j) for j in np.flatnonzero(empty)],
        "keep_empty_features": keep,
        # With max_iter=0 scikit-learn stops at the initial imputation and
        # never sets the bounds (the sequence is empty, so nothing reads them).
        "min_value": bounds(getattr(step, "_min_value", -np.inf), "IterativeImputer.min_value"),
        "max_value": bounds(getattr(step, "_max_value", np.inf), "IterativeImputer.max_value"),
        "sequence": sequence,
        "indicator": [int(i) for i in step.indicator_.features_] if step.add_indicator else None,
    }


@register("MissingIndicator")
def _missing_indicator(step):
    # features_: the columns it flags (those with missing values in fit, or
    # all of them with features="all").
    # String columns (0.22): missing_values a string, compared as the
    # runtime's string ids are.
    features = [int(i) for i in step.features_]
    if not features:
        raise ExportError(
            "MissingIndicator found no missing values in training, so it outputs no columns",
            reason="invalid",
        )
    return {
        "type": "MissingIndicator",
        "missing_values": _missing_values(step.missing_values, "MissingIndicator"),
        "features": features,
        "error_on_new": bool(step.features == "missing-only" and step.error_on_new),
    }


@register("SimpleImputer")
def _simple_imputer(step):
    stats = np.asarray(step.statistics_)
    if stats.dtype == object and all(
        isinstance(v, (numbers.Real, np.number)) and not isinstance(v, (bool, np.bool_)) for v in stats
    ):
        # strategy="constant" on a DataFrame stores numbers with dtype object.
        stats = stats.astype(np.float64)
    if stats.dtype == object or not np.issubdtype(stats.dtype, np.number):
        # String columns (strategy most_frequent or constant): string
        # statistics, numbers for any numeric columns alongside them.
        statistics = [_category_value(v, f"SimpleImputer.statistics_[{j}]") for j, v in enumerate(stats)]
    else:
        statistics = _floats(stats, "SimpleImputer.statistics_")
    indicator = None
    if step.add_indicator:
        indicator = [int(i) for i in step.indicator_.features_]
    return {
        "type": "SimpleImputer",
        "missing_values": _missing_values(step.missing_values, "SimpleImputer"),
        "statistics": statistics,
        "keep_empty_features": bool(getattr(step, "keep_empty_features", False)),
        "indicator": indicator,
    }
