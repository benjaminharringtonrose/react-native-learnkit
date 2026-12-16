"""Registry of step exporters, keyed by scikit-learn class name.

Each exporter takes the fitted step and returns the JSON object that the C++
runtime reads for it: {"type": <class name>, ...fitted parameters}. The
parameters of each step are specified in docs/model-format.md.

The C++ side keeps its own registry (stepKinds() / supportedSteps() in
cpp/Model.cpp); the two must list the same names.
"""

import math
import numbers
import warnings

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


# ---------------------------------------------------------------------------
# Trees
# ---------------------------------------------------------------------------

# sklearn's Tree.split_kind values: 0 = numeric split, -1 = leaf. Anything
# else is a categorical split (scikit-learn 1.10 and later).
_NUMERIC_SPLIT_KINDS = (0, -1)


def _accepts(step, value):
    """Whether the fitted step accepts `value` (NaN or inf) in every column.

    Which inputs a tree model takes depends on the model and on the sklearn
    version, so the exporter asks the model itself.
    """
    X = np.full((1, step.n_features_in_), value)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            step.predict(X)
        except ValueError:
            return False
    return True


def _input_flags(step):
    return {"accepts_missing": _accepts(step, np.nan), "accepts_infinite": _accepts(step, np.inf)}


def _single_output(step):
    if getattr(step, "n_outputs_", 1) != 1:
        raise ExportError(f"{type(step).__name__} was fitted on {step.n_outputs_} targets; multi-output isn't supported")


def _thresholds(values, name):
    """Split thresholds; an infinite one is written as "inf" or "-inf"."""
    values = np.asarray(values, dtype=np.float64)
    if np.isnan(values).any():
        raise ExportError(f"{name} has NaN thresholds")
    return [("inf" if v > 0 else "-inf") if math.isinf(v) else float(v) for v in values.tolist()]


def _tree(tree, values, name, keep_missing=True):
    """sklearn's tree_ arrays. `values` is (n_nodes, width); internal nodes'
    values are written as 0, since only leaves are read."""
    kinds = getattr(tree, "split_kind", None)
    if kinds is not None and not np.isin(kinds, _NUMERIC_SPLIT_KINDS).all():
        raise ExportError(
            f"{name} has categorical splits, which aren't supported yet: category inputs arrive with the encoders "
            "(see docs/supported-models.md)"
        )
    left = np.asarray(tree.children_left)
    leaf = left == -1
    values = np.where(leaf[:, None], np.asarray(values, dtype=np.float64), 0.0)
    missing = np.asarray(getattr(tree, "missing_go_to_left", np.zeros(len(left))), dtype=int)
    if not keep_missing:
        missing = np.zeros_like(missing)
    return {
        "children_left": left.tolist(),
        "children_right": np.asarray(tree.children_right).tolist(),
        "feature": np.asarray(tree.feature).tolist(),
        "threshold": _thresholds(tree.threshold, f"{name}.threshold"),
        "missing_go_to_left": missing.tolist(),
        "value": _floats(values.reshape(-1), f"{name}.value"),
    }


def _class_tree(estimator, n_classes, name):
    return _tree(estimator.tree_, estimator.tree_.value[:, 0, :n_classes], name)


def _value_tree(estimator, name, **kw):
    return _tree(estimator.tree_, estimator.tree_.value[:, 0, :1], name, **kw)


@register("DecisionTreeClassifier", "RandomForestClassifier", "ExtraTreesClassifier")
def _forest_classifier(step):
    name = type(step).__name__
    _single_output(step)
    trees = getattr(step, "estimators_", [step])
    n = len(step.classes_)
    return {
        "type": name,
        **_input_flags(step),
        "trees": [_class_tree(t, n, f"{name} tree {i}") for i, t in enumerate(trees)],
    }


@register("DecisionTreeRegressor", "RandomForestRegressor", "ExtraTreesRegressor")
def _forest_regressor(step):
    name = type(step).__name__
    _single_output(step)
    trees = getattr(step, "estimators_", [step])
    return {
        "type": name,
        **_input_flags(step),
        "trees": [_value_tree(t, f"{name} tree {i}") for i, t in enumerate(trees)],
    }


_BOOST_PROBA = {"HalfBinomialLoss": "logistic", "ExponentialLoss": "exponential", "HalfMultinomialLoss": "softmax"}


def _boost_proba(step):
    loss = type(step._loss).__name__
    if loss not in _BOOST_PROBA:
        raise ExportError(f"{type(step).__name__} with loss {loss} isn't supported")
    return _BOOST_PROBA[loss]


@register("GradientBoostingClassifier", "GradientBoostingRegressor")
def _gradient_boosting(step):
    from sklearn.dummy import DummyClassifier, DummyRegressor

    name = type(step).__name__
    if not (isinstance(step.init_, str) and step.init_ == "zero") and type(step.init_) not in (
        DummyClassifier,
        DummyRegressor,
    ):
        raise ExportError(f"{name} with init={type(step.init_).__name__} isn't supported: use the default or 'zero'")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        init = step._raw_predict_init(np.zeros((1, step.n_features_in_), dtype=np.float32))[0]
    doc = {
        "type": name,
        **_input_flags(step),
        "init": _floats(init, f"{name} init"),
        "learning_rate": _float(step.learning_rate, f"{name}.learning_rate"),
        # The stages traverse with `x <= threshold` only (NaN goes right).
        "trees": [
            [_value_tree(t, f"{name} stage {s}", keep_missing=False) for t in stage]
            for s, stage in enumerate(step.estimators_)
        ],
    }
    if hasattr(step, "classes_"):
        doc["proba"] = _boost_proba(step)
    return doc


def _hist_tree(predictor, name):
    nodes = predictor.nodes
    if nodes["is_categorical"].any():
        raise ExportError(
            f"{name} has categorical splits, which aren't supported yet: category inputs arrive with the encoders "
            "(see docs/supported-models.md)"
        )
    leaf = nodes["is_leaf"].astype(bool)
    return {
        "children_left": np.where(leaf, -1, nodes["left"].astype(np.int64)).tolist(),
        "children_right": np.where(leaf, -1, nodes["right"].astype(np.int64)).tolist(),
        "feature": np.where(leaf, -2, nodes["feature_idx"].astype(np.int64)).tolist(),
        "threshold": _thresholds(np.where(leaf, -2.0, nodes["num_threshold"]), f"{name}.num_threshold"),
        "missing_go_to_left": nodes["missing_go_to_left"].astype(int).tolist(),
        "value": _floats(np.where(leaf, nodes["value"], 0.0), f"{name}.value"),
    }


@register("HistGradientBoostingClassifier", "HistGradientBoostingRegressor")
def _hist_gradient_boosting(step):
    name = type(step).__name__
    if getattr(step, "_preprocessor", None) is not None:
        raise ExportError(
            f"{name} with categorical features isn't supported yet: category inputs arrive with the encoders "
            "(see docs/supported-models.md)"
        )
    doc = {
        "type": name,
        **_input_flags(step),
        "baseline": _floats(np.asarray(step._baseline_prediction).reshape(-1), f"{name} baseline"),
        "trees": [
            [_hist_tree(p, f"{name} iteration {i}") for p in iteration] for i, iteration in enumerate(step._predictors)
        ],
    }
    if hasattr(step, "classes_"):
        doc["proba"] = _boost_proba(step)
    else:
        links = {"IdentityLink": "identity", "LogLink": "log"}
        link = type(step._loss.link).__name__
        if link not in links:
            raise ExportError(f"{name} with loss {step.loss!r} isn't supported")
        doc["link"] = links[link]
    return doc


@register("IsolationForest")
def _isolation_forest(step):
    from sklearn.ensemble._iforest import _average_path_length

    name = "IsolationForest"
    trees = []
    for i, (tree, paths, averages) in enumerate(
        zip(step.estimators_, step._decision_path_lengths, step._average_path_length_per_tree)
    ):
        # The depth term sklearn adds per tree, computed as it computes it.
        depth = (np.asarray(paths, dtype=np.float64) + np.asarray(averages, dtype=np.float64)) - 1.0
        trees.append(_tree(tree.tree_, depth[:, None], f"{name} tree {i}"))
    subsample = step._max_features != step.n_features_in_
    denominator = len(step.estimators_) * _average_path_length([step._max_samples])
    return {
        "type": name,
        **_input_flags(step),
        "trees": trees,
        "features": [np.asarray(f).tolist() for f in step.estimators_features_] if subsample else None,
        "denominator": _float(denominator, f"{name} denominator"),
        "offset": _float(step.offset_, f"{name}.offset_"),
    }
