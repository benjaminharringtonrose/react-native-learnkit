"""Registry of step exporters, keyed by scikit-learn class name.

Each exporter takes the fitted step and returns the JSON object that the C++
runtime reads for it: {"type": <class name>, ...fitted parameters}. The
parameters of each step are specified in docs/model-format.md.

The C++ side keeps its own registry (stepKinds() / supportedSteps() in
cpp/Model.cpp); the two must list the same names.
"""

import math
import numbers

import numpy as np
import scipy.sparse as sp

from .errors import ExportError

_EXPORTERS = {}


def register(*cls_names):
    def wrap(fn):
        for name in cls_names:
            _EXPORTERS[name] = fn
        return fn

    return wrap


def exporter_for(step):
    return _EXPORTERS.get(type(step).__name__)


def supported_steps():
    return sorted(_EXPORTERS)


# ---------------------------------------------------------------------------
# Value helpers. The file is strict JSON so that apps can import it: NaN is
# written as null, and infinite parameters are refused.
# ---------------------------------------------------------------------------


def _floats(values, what):
    if sp.issparse(values):
        values = values.toarray()
    arr = np.asarray(values)
    if arr.dtype == object or not np.issubdtype(arr.dtype, np.number):
        raise ExportError(f"{what} must be numeric (got dtype {arr.dtype})")
    arr = arr.astype(np.float64)
    if np.isinf(arr).any():
        raise ExportError(f"{what} has infinite values, which a model file can't hold")
    return [None if math.isnan(v) else v for v in arr.reshape(-1).tolist()]


def _optional_floats(values, what):
    return None if values is None else _floats(values, what)


def _float(value, what):
    if isinstance(value, np.ndarray):
        if value.size != 1:
            raise ExportError(f"{what} must be a single number")
        value = value.reshape(-1)[0]
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (numbers.Real, np.number)):
        raise ExportError(f"{what} must be a number (got {value!r})")
    value = float(value)
    if math.isinf(value):
        raise ExportError(f"{what} is infinite, which a model file can't hold")
    return None if math.isnan(value) else value


# ---------------------------------------------------------------------------
# Scalers
# ---------------------------------------------------------------------------


@register("StandardScaler")
def _standard_scaler(step):
    # transform: x = (x - mean_) / scale_; mean_ is None when with_mean=False,
    # scale_ when with_std=False.
    return {
        "type": "StandardScaler",
        "mean": _optional_floats(step.mean_ if step.with_mean else None, "StandardScaler.mean_"),
        "scale": _optional_floats(step.scale_, "StandardScaler.scale_"),
    }


@register("MinMaxScaler")
def _min_max_scaler(step):
    clip = None
    if step.clip:
        clip = [float(step.feature_range[0]), float(step.feature_range[1])]
    return {
        "type": "MinMaxScaler",
        "scale": _floats(step.scale_, "MinMaxScaler.scale_"),
        "min": _floats(step.min_, "MinMaxScaler.min_"),
        "clip": clip,
    }


@register("MaxAbsScaler")
def _max_abs_scaler(step):
    return {
        "type": "MaxAbsScaler",
        "scale": _floats(step.scale_, "MaxAbsScaler.scale_"),
        # `clip` arrived in scikit-learn 1.9.
        "clip": bool(getattr(step, "clip", False)),
    }


@register("RobustScaler")
def _robust_scaler(step):
    return {
        "type": "RobustScaler",
        "center": _optional_floats(step.center_ if step.with_centering else None, "RobustScaler.center_"),
        "scale": _optional_floats(step.scale_ if step.with_scaling else None, "RobustScaler.scale_"),
    }


# ---------------------------------------------------------------------------
# SimpleImputer
# ---------------------------------------------------------------------------


def _is_nan(value):
    try:
        return value is not None and math.isnan(value)
    except TypeError:
        return False


@register("SimpleImputer")
def _simple_imputer(step):
    stats = np.asarray(step.statistics_)
    if stats.dtype == object and all(
        isinstance(v, (numbers.Real, np.number)) and not isinstance(v, (bool, np.bool_)) for v in stats
    ):
        # strategy="constant" on a DataFrame stores numbers with dtype object.
        stats = stats.astype(np.float64)
    if stats.dtype == object or not np.issubdtype(stats.dtype, np.number):
        raise ExportError(
            "SimpleImputer on string or object columns isn't supported yet: category inputs arrive with the "
            "encoders (see docs/supported-models.md)"
        )
    missing = step.missing_values
    if _is_nan(missing):
        missing = None  # NaN, written as null
    elif isinstance(missing, (numbers.Real, np.number)) and not isinstance(missing, (bool, np.bool_)):
        missing = _float(missing, "SimpleImputer.missing_values")
    else:
        raise ExportError(f"SimpleImputer missing_values={missing!r} isn't supported: use NaN or a number")
    indicator = None
    if step.add_indicator:
        indicator = [int(i) for i in step.indicator_.features_]
    return {
        "type": "SimpleImputer",
        "missing_values": missing,
        "statistics": _floats(stats, "SimpleImputer.statistics_"),
        "keep_empty_features": bool(getattr(step, "keep_empty_features", False)),
        "indicator": indicator,
    }


# ---------------------------------------------------------------------------
# Linear models
# ---------------------------------------------------------------------------


def _coef_matrix(step):
    coef = step.coef_.toarray() if sp.issparse(step.coef_) else np.asarray(step.coef_)
    return np.atleast_2d(coef)


@register("LinearRegression", "Ridge", "Lasso", "ElasticNet", "SGDRegressor")
def _linear_regressor(step):
    name = type(step).__name__
    coef = step.coef_.toarray() if sp.issparse(step.coef_) else np.asarray(step.coef_)
    if coef.ndim == 2 and coef.shape[0] == 1:
        coef = coef[0]
    if coef.ndim != 1:
        raise ExportError(f"{name} was fitted on {coef.shape[0]} targets; multi-output regression isn't supported")
    return {
        "type": name,
        "coef": _floats(coef, f"{name}.coef_"),
        "intercept": _float(np.asarray(step.intercept_, dtype=np.float64), f"{name}.intercept_"),
    }


def _logistic_proba(step):
    """How LogisticRegression.predict_proba turns decisions into probabilities.

    Without a `multi_class` parameter (newer scikit-learn): expit for two
    classes, softmax for more. Where the parameter still exists it chooses
    one-vs-rest (expit, normalised) or multinomial (softmax), with this logic,
    copied from scikit-learn 1.6's LogisticRegression.predict_proba.
    """
    multi_class = getattr(step, "multi_class", None)
    if multi_class is None:
        return "logistic" if len(step.classes_) <= 2 else "softmax"
    ovr = multi_class in ("ovr", "warn") or (
        multi_class in ("auto", "deprecated") and (len(step.classes_) <= 2 or step.solver == "liblinear")
    )
    return "logistic" if ovr else "softmax"


def _classifier(step, proba):
    name = type(step).__name__
    coef = _coef_matrix(step)
    n_classes = len(step.classes_)
    rows = 1 if n_classes == 2 else n_classes
    if coef.shape[0] != rows:
        raise ExportError(f"{name}.coef_ has {coef.shape[0]} rows; expected {rows} for {n_classes} classes")
    intercept = np.broadcast_to(np.asarray(step.intercept_, dtype=np.float64), (rows,))
    doc = {
        "type": name,
        "coef": [_floats(row, f"{name}.coef_") for row in coef],
        "intercept": _floats(intercept, f"{name}.intercept_"),
    }
    if proba is not None:
        doc["proba"] = proba
    return doc


@register("LogisticRegression")
def _logistic_regression(step):
    return _classifier(step, _logistic_proba(step))


@register("SGDClassifier")
def _sgd_classifier(step):
    proba = {"log_loss": "logistic", "modified_huber": "modified_huber"}.get(step.loss)
    return _classifier(step, proba)


@register("LinearSVC")
def _linear_svc(step):
    return _classifier(step, None)
