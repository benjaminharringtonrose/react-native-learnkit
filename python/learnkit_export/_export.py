"""Turns a fitted estimator or Pipeline into a .lk.json document."""

import collections.abc
import hashlib
import json
import math
import numbers
import os
import re
import warnings
from collections.abc import Mapping
from typing import Any

import numpy as np
import sklearn
from sklearn.base import is_classifier, is_outlier_detector, is_regressor, is_clusterer
from sklearn.exceptions import NotFittedError
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted

from ._format import (
    FORMAT,
    METHODS,
    MULTI_OUTPUT_SCHEMA_VERSION,
    WEIGHTS_SCHEMA_VERSION,
    OPTIONS_SCHEMA_VERSION,
    QUANTILES_SCHEMA_VERSION,
    PACKED_SCHEMA_VERSION,
    PLAIN_SCHEMA_VERSION,
    SKLEARN_TESTED,
)
from ._packed import pack_arrays, to_binary
from ._targets import decode
from ._steps.decomposition import score_samples_field
from ._steps import (
    SELECTORS,
    TRANSFORMING_ESTIMATORS,
    _unfrozen,
    CATBOOST,
    booster_encoder,
    catboost_categorical,
    catboost_labels,
    catboost_feature_names,
    dict_keys,
    exporter_for,
    input_categories,
    input_kinds,
    is_identity,
    unwrapped,
    with_final_estimator,
)
from .errors import ExportError, UnsupportedStepError


def _requires_fit(estimator):
    """False for a step that learns nothing. scikit-learn 1.6's
    check_is_fitted calls a HashingVectorizer or FeatureHasher unfitted;
    later versions don't."""
    return type(estimator).__name__ not in ("HashingVectorizer", "FeatureHasher")


def _exporter_version():
    from . import __version__

    return __version__


def _check_sklearn_version(version):
    """Warns when scikit-learn is outside the versions this release is tested
    with: a new release can change a fitted model's internals."""
    m = re.match(r"(\d+)\.(\d+)", version)
    if not m:
        return
    minor = (int(m.group(1)), int(m.group(2)))
    low, high = SKLEARN_TESTED
    if low <= minor <= high:
        return
    warnings.warn(
        f"learnkit-export {_exporter_version()} is tested with scikit-learn {low[0]}.{low[1]} to "
        f"{high[0]}.{high[1]}, and this is {version}. Export with a sample and check the model "
        "with selfTest() in the app before relying on it.",
        UserWarning,
        stacklevel=3,
    )


def _ends_in_rfe(estimator):
    steps = _steps_of(estimator)
    return bool(steps) and type(steps[-1]).__name__ in ("RFE", "RFECV")


def _steps_of(estimator):
    """The pipeline's steps in order, with nested pipelines flattened and
    wrappers (RANSACRegressor) replaced by what they run."""
    estimator = unwrapped(estimator)
    if isinstance(estimator, Pipeline):
        steps = []
        for _, step in estimator.steps:
            if is_identity(step):
                continue
            steps.extend(_steps_of(step))
        return steps
    # A booster fitted on pandas categories (0.20): the step that codes them
    # comes first.
    encoder = booster_encoder(estimator) if type(estimator).__name__.startswith(("XGB", "LGBM")) else None
    return [estimator] if encoder is None else [encoder, estimator]


def _feature_names_in(estimator):
    """The input column names a model was fitted with, or None. A CatBoost
    model keeps them in feature_names_."""
    names = getattr(estimator, "feature_names_in_", None)
    if names is None and type(unwrapped(estimator)).__name__ in CATBOOST:
        names = catboost_feature_names(unwrapped(estimator))
    return names


def _n_features_in(estimator, default=None):
    """n_features_in_. A CatBoost model read back with load_model says 0, so
    its feature names are counted."""
    final = unwrapped(estimator)
    if type(final).__name__ in CATBOOST and not getattr(final, "n_features_in_", 0):
        return len(final.feature_names_ or [])
    return getattr(estimator, "n_features_in_", default)


def _catboost_categories(estimator):
    """The names of the input columns a model that is a CatBoost model (with
    no steps before it) reads as categories."""
    final = unwrapped(estimator)
    while hasattr(final, "steps") and len(final.steps) == 1:
        final = unwrapped(final.steps[-1][1])
    if type(final).__name__ not in CATBOOST:
        return set()
    names = catboost_feature_names(final) or [f"x{j}" for j in range(_n_features_in(final))]
    return {names[j] for j in catboost_categorical(final)}


def _list_keys(sample):
    """The keys a DictVectorizer's sample gives lists of strings (0.22): the
    file makes them hashed features, which take a list. scikit-learn writes
    a list's strings and a string the same way ("key=value"), so only the
    sample can tell them apart."""
    if not (isinstance(sample, (list, tuple, np.ndarray)) and np.ndim(sample) == 1):
        return set()
    keys = set()
    for row in sample:
        if isinstance(row, collections.abc.Mapping):
            keys.update(str(k) for k, v in row.items() if _is_string_list(v))
    return keys


def _is_string_list(v):
    # A non-Mapping iterable, as DictVectorizer reads one (not a string).
    return isinstance(v, collections.abc.Iterable) and not isinstance(v, (str, bytes, collections.abc.Mapping))


def _input_schema(estimator, steps, text_feature, hashed_feature="features", list_keys=frozenset()):
    """The input features, and the indices of input columns no step reads
    (columns a leading ColumnTransformer drops), which the file leaves out."""
    names = _feature_names_in(estimator)
    optional = type(steps[0]).__name__ == "DictVectorizer"
    if optional:
        names = dict_keys(steps[0])[0]  # its rows are dicts: each key a feature a row may leave out
    if names is None and input_kinds(steps[0]) == ["text"]:
        names = [text_feature]  # a vectorizer first: the input is a list of strings
    if names is None and input_kinds(steps[0]) == ["hashed"]:
        names = [hashed_feature]  # FeatureHasher first: the input is a list of dicts or lists
    if names is None:
        n = _n_features_in(estimator)
        if n is None and type(steps[0]).__name__ == "IsotonicRegression":
            n = 1  # fitted on one column, which it doesn't record
        if n is None:
            raise ExportError(
                "can't tell the model's input columns: it has no n_features_in_ (an IsotonicRegression inside a "
                "wrapper doesn't record it; export it on its own)", reason="not_recorded"
            )
        names = [f"x{i}" for i in range(n)]
    # The first step decides what each column holds: strings for a column an
    # encoder (or a string imputer) reads first, nothing for one a
    # ColumnTransformer drops, numbers otherwise.
    kinds = input_kinds(steps[0], steps[1:]) or ["number"] * len(names)
    kinds = ["number" if k == "either" else k for k in kinds]  # read as numbers when nothing says strings
    if len(kinds) != len(names):
        raise ExportError(
            f"the model has {len(names)} input columns but its first step reads {len(kinds)}",
            reason="invalid",
        )
    categories = input_categories(steps) or [None] * len(names)
    features = []
    for name, kind, cats in zip(names, kinds, categories):
        if kind == "unused":
            continue
        if kind == "category" and optional and str(name) in list_keys:
            kind, cats = "hashed", None  # a DictVectorizer key that holds lists
        feature = {"name": str(name), "type": kind}
        if kind == "category" and cats:
            feature["categories"] = list(cats)
        if optional:
            feature["optional"] = True
        features.append(feature)
    dropped = [j for j, kind in enumerate(kinds) if kind == "unused"]
    return {"features": features}, dropped


def _renumber_columns(step_doc, dropped):
    """Renumbers the column indices of a leading ColumnTransformer or
    feature selector for an input without the `dropped` columns."""
    if not dropped:
        return
    gone = set(dropped)
    if "support" in step_doc:
        lists = [step_doc["support"]]
    else:
        lists = [t["columns"] for t in step_doc["transformers"]]
    index = {}
    for j in range(max(c for cols in lists for c in cols) + 1):
        if j not in gone:
            index[j] = len(index)
    for cols in lists:
        cols[:] = [index[c] for c in cols]


def _task(final):
    if type(final).__name__ == "FeatureAgglomeration":
        return "transform"  # a clusterer of columns: its transform pools them
    if type(final).__name__ in ("GaussianMixture", "BayesianGaussianMixture"):
        return "clustering"  # density models whose predict is a component
    if type(final).__name__ == "KernelDensity":
        return "density"
    if type(final).__name__ in ("EmpiricalCovariance", "ShrunkCovariance", "LedoitWolf", "OAS", "MinCovDet",
                                "GraphicalLasso", "GraphicalLassoCV"):
        return "covariance"
    if type(final).__name__ in ("XGBRanker", "LGBMRanker", "CatBoostRanker"):
        return "regression"  # predict: a score per row (0.22)
    if is_classifier(final):
        return "classification"
    if is_regressor(final):
        return "regression"
    if is_outlier_detector(final):
        return "anomaly_detection"
    if is_clusterer(final):
        return "clustering"
    if type(final).__name__ == "NearestNeighbors":
        return "neighbors"
    if hasattr(final, "transform"):
        return "transform"
    raise ExportError(
        f"{type(final).__name__} is not a classifier, regressor, outlier detector, clusterer or transformer",
        reason="invalid",
    )


def _is_frame(X, pd):
    return pd is not None and isinstance(X, (pd.DataFrame, pd.Series))


def _hashed_value(value, name, depth=0):
    """A FeatureHasher sample (a dict of names to numbers or strings, a list
    of names, or a list of (name, value) pairs) as JSON: NaN as null, and an
    infinity, which strict JSON can't hold, refused."""
    if depth > 8:
        raise ExportError(f"sample column {name!r} is nested too deeply", reason="limit")
    if isinstance(value, collections.abc.Mapping):
        out = {}
        for k, v in value.items():
            if not isinstance(k, str):
                raise ExportError(
                    f"sample column {name!r} has a feature name that isn't a string: {k!r}",
                    reason="invalid",
                )
            out[k] = _hashed_value(v, name, depth + 1)
        return out
    if isinstance(value, (list, tuple, np.ndarray)):
        return [_hashed_value(v, name, depth + 1) for v in (value.tolist() if isinstance(value, np.ndarray) else value)]
    return _plain(value)


def _plain(value):
    """numpy scalars and arrays -> JSON-friendly Python values.

    The file is strict JSON, so an app can import it: NaN is written as null
    (docs/model-format.md, "Numbers"), and infinities are refused.
    """
    if isinstance(value, np.ndarray):
        return [_plain(v) for v in value.tolist()]
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and math.isnan(value):
        return None
    if value is None or type(value).__name__ in ("NAType", "NaTType"):
        return None  # pandas' missing values
    if isinstance(value, float) and math.isinf(value):
        raise ExportError("can't write an infinite value to a model file", reason="limit")
    if isinstance(value, (str, bool, numbers.Number)) or value is None:
        return value
    raise ExportError(f"can't write a value of type {type(value).__name__} to a model file", reason="invalid")


# What the runtime computes for XGBoost and LightGBM. Neither wrapper has a
# decision_function or (LightGBM) an apply: the runtime's are the raw scores
# (output_margin=True, raw_score=True) and the leaf each tree reaches
# (XGBoost's apply, LightGBM's pred_leaf=True), and the sample is computed
# that way (_booster_output).
_BOOSTER_METHODS = {
    "XGBClassifier": ("predict", "predict_proba", "decision_function", "apply"),
    "XGBRegressor": ("predict", "decision_function", "apply"),
    "XGBRFClassifier": ("predict", "predict_proba", "decision_function", "apply"),
    "XGBRFRegressor": ("predict", "decision_function", "apply"),
    "LGBMClassifier": ("predict", "predict_proba", "decision_function", "apply"),
    "LGBMRegressor": ("predict", "decision_function", "apply"),
    # CatBoost: prediction_type="RawFormulaVal" and calc_leaf_indexes.
    "CatBoostClassifier": ("predict", "predict_proba", "decision_function", "apply"),
    "CatBoostRegressor": ("predict", "decision_function", "apply"),
    # Rankers (0.22): predict is already the raw score.
    "XGBRanker": ("predict", "decision_function", "apply"),
    "LGBMRanker": ("predict", "decision_function", "apply"),
    "CatBoostRanker": ("predict", "decision_function", "apply"),
}


def _booster_output(estimator, method, X):
    """decision_function or apply of a pipeline (or model) ending in an XGBoost
    or LightGBM model, or None for anything else."""
    final, Xt = _final_and_input(estimator, X)
    if type(final).__name__ in CATBOOST:
        if method == "apply":
            return np.asarray(final.calc_leaf_indexes(Xt), dtype=np.float64)
        if method == "decision_function":
            if type(final).__name__ == "CatBoostRanker":
                return final.predict(Xt)  # its predict is RawFormulaVal, and takes no prediction_type
            return final.predict(Xt, prediction_type="RawFormulaVal")
        if method == "predict" and type(final).__name__ == "CatBoostClassifier":
            if catboost_labels(final):
                return np.asarray(final.predict(Xt))  # multilabel (0.22): a row of labels
            return np.asarray(final.predict(Xt)).reshape(-1)  # a column for several classes
        return None
    if method not in ("decision_function", "apply"):
        return None
    if type(final).__name__ not in _BOOSTER_METHODS:
        return None
    if type(final).__name__.startswith("LGBM"):
        if method == "apply":
            return final.predict(Xt, pred_leaf=True)
        return final.predict(Xt, raw_score=True)
    if method == "apply":
        return final.apply(Xt)
    return final.predict(Xt, output_margin=True)


def _final_and_input(estimator, X):
    """The final step and X through the steps before it (a Pipeline doesn't
    pass kneighbors or radius_neighbors on, and a wrapper such as
    RANSACRegressor has only predict)."""
    final, Xt = unwrapped(estimator), X
    while hasattr(final, "steps"):  # pipelines, nested ones too
        if len(final.steps) > 1:
            Xt = final[:-1].transform(Xt)
        final = unwrapped(final.steps[-1][1])
    return final, Xt


def kneighbors_output(estimator, X):
    """kneighbors of a model ending in a k-neighbours step, after any
    preprocessing, as the runtime writes it: per row the k distances, then
    the k indices."""
    final, Xt = _final_and_input(estimator, X)
    distances, indices = final.kneighbors(Xt)
    return np.hstack([distances, indices.astype(np.float64)])


def radius_neighbors_output(estimator, X):
    """radius_neighbors (nearest first) of a model ending in a radius
    neighbours step or NearestNeighbors, as the runtime writes it: per row
    [count, its count distances, their indices], rows of their own length."""
    final, Xt = _final_and_input(estimator, X)
    distances, indices = final.radius_neighbors(Xt, sort_results=True)
    return [[float(len(d))] + [float(v) for v in d] + [float(i) for i in ix] for d, ix in zip(distances, indices)]


STAGED_METHODS = ("staged_predict", "staged_predict_proba", "staged_decision_function")


def staged_output(estimator, X, method):
    """A staged method (staged_predict, staged_predict_proba,
    staged_decision_function) of a model ending in gradient boosting, after
    any preprocessing, as the runtime writes it: per row, the values after
    each stage, one stage after another. staged_predict of a classifier
    gives labels."""
    final, Xt = _final_and_input(estimator, X)
    stages = [np.asarray(values).reshape(len(values), -1) for values in getattr(final, method)(Xt)]
    rows = []
    for r in range(stages[0].shape[0] if stages else 0):
        rows.append([v.item() if hasattr(v, "item") else v for stage in stages for v in stage[r]])
    return rows


def _lightgbm_name(column):
    """A column name as LightGBM keeps it: each space becomes an underscore."""
    return str(column).replace(" ", "_")


_NARROW_FLOATS = (np.dtype(np.float16), np.dtype(np.float32))


def _float64_sample(X, pd):
    """X with float32 (or other non-float64) float columns as float64: the
    runtime reads the sample's values as float64, so scikit-learn's outputs
    must be of those, not of float32 arithmetic (a StandardScaler keeps a
    float32 input's dtype)."""
    if pd is not None and isinstance(X, pd.DataFrame):
        narrow = [c for c in X.columns if isinstance(X[c].dtype, np.dtype) and X[c].dtype in _NARROW_FLOATS]
        return X.astype({c: np.float64 for c in narrow}) if narrow else X
    if isinstance(X, np.ndarray) and X.dtype in _NARROW_FLOATS:
        return X.astype(np.float64)
    return X


def _none_as_nan(X, pd):
    """X with None as NaN in its text columns. The app has one missing value
    (null), which the runtime reads as NaN, so the sample's outputs must be
    scikit-learn's for NaN. To scikit-learn a None in an object column is a
    value of its own: SimpleImputer leaves it, and an encoder calls it an
    unknown category. pandas 3 reads None as NaN already; pandas 2 (all there
    is on Python 3.10) and object arrays keep it."""
    if pd is not None and isinstance(X, pd.DataFrame):
        columns = [c for c in X.columns if X[c].dtype == object and any(v is None for v in X[c])]
        if not columns:
            return X
        X = X.copy()
        for c in columns:
            X[c] = X[c].map(lambda v: np.nan if v is None else v).astype(object)
        return X
    if isinstance(X, np.ndarray) and X.dtype == object and X.ndim == 2 and any(v is None for v in X.flat):
        X = X.copy()
        X[np.frompyfunc(lambda v: v is None, 1, 1)(X).astype(bool)] = np.nan
        return X
    return X


def _scored_sample(X, pd):
    """X as scikit-learn scores it for the sample's outputs: whole-number
    columns as float64. The app passes JavaScript numbers, which are
    doubles, and some of scikit-learn computes in the input's type: an
    integer input is truncated by AdditiveChi2Sampler and by the Gaussian
    mixtures' score_samples. The sample's inputs keep X's values."""
    if pd is not None and isinstance(X, pd.DataFrame):
        whole = [c for c in X.columns if isinstance(X[c].dtype, np.dtype) and X[c].dtype.kind in "iu"]
        return X.astype({c: np.float64 for c in whole}) if whole else X
    if isinstance(X, np.ndarray):
        return X.astype(np.float64) if X.dtype.kind in "iu" else X
    if isinstance(X, (list, tuple)) and X and all(isinstance(row, (list, tuple, np.ndarray)) for row in X):
        try:
            arr = np.asarray(X)
        except ValueError:  # rows of different lengths: scikit-learn says so
            return X
        return arr.astype(np.float64) if arr.dtype.kind in "iu" else X
    return X


def _fitted_on_float32(node):
    """Whether a written step, at any depth, was fitted on float32 data."""
    if isinstance(node, dict):
        if node.get("fit_dtype") == "float32" and "type" in node:
            return True
        return any(_fitted_on_float32(v) for v in node.values())
    if isinstance(node, list):
        return any(_fitted_on_float32(v) for v in node)
    return False


def _as_float32(X, pd):
    """X's number columns as float32 (other inputs, such as dicts, as they are)."""
    if pd is not None and isinstance(X, pd.DataFrame):
        numbers = [c for c in X.columns if isinstance(X[c].dtype, np.dtype) and X[c].dtype.kind in "fiu"]
        return X.astype({c: np.float32 for c in numbers}) if numbers else X
    if isinstance(X, np.ndarray) or (isinstance(X, (list, tuple)) and X and isinstance(X[0], (list, tuple, np.ndarray))):
        try:
            arr = np.asarray(X)
        except ValueError:
            return X
        return arr.astype(np.float32) if arr.dtype.kind in "fiu" else X
    return X


def _count_sketch_dead_columns(step):
    """A PolynomialCountSketch's output columns that are 0 for every input:
    those no sum of one hashed index per degree reaches."""
    n = int(step.n_components)
    reached = {0}
    for hashed in np.asarray(step.indexHash_):
        reached = {(r + int(h)) % n for r in reached for h in set(hashed.tolist())}
    return [j for j in range(n) if j not in reached]


def _check_count_sketch(estimator, X, methods):
    """Refuses a pipeline whose steps after a PolynomialCountSketch read its
    always-zero columns' rounding noise. scikit-learn computes the sketch by
    FFT, which leaves about 1e-16 there, not 0, and a step fitted on that
    (a scaler dividing by its spread, a tree splitting on its sign) gives
    outputs no other implementation can repeat. Checked on the sample: the
    steps after the sketch must give the same outputs with those columns 0."""
    steps = getattr(estimator, "steps", None)
    if not steps:
        return
    for i, (_, step) in enumerate(steps[:-1]):
        if type(step).__name__ != "PolynomialCountSketch":
            continue
        dead = _count_sketch_dead_columns(step)
        if not dead:
            continue
        noisy = np.asarray(estimator[: i + 1].transform(X), dtype=np.float64)
        clean = noisy.copy()
        clean[:, dead] = 0.0
        rest = estimator[i + 1:]
        for m in methods:
            if not hasattr(rest, m):
                continue
            a, b = getattr(rest, m)(noisy), getattr(rest, m)(clean)
            a = a.toarray() if hasattr(a, "toarray") else np.asarray(a)
            b = b.toarray() if hasattr(b, "toarray") else np.asarray(b)
            same = np.array_equal(a, b) if a.dtype.kind not in "fc" else np.allclose(
                a, b, rtol=1e-9, atol=1e-12, equal_nan=True)
            if not same:
                shown = ", ".join(str(j) for j in dead[:5]) + (", ..." if len(dead) > 5 else "")
                raise ExportError(
                    f"step {i} (PolynomialCountSketch): its output column{'s' if len(dead) > 1 else ''} {shown} "
                    f"{'are' if len(dead) > 1 else 'is'} 0 for every input (no hashed index reaches "
                    f"{'them' if len(dead) > 1 else 'it'}), but scikit-learn leaves rounding noise of about 1e-16 "
                    f"there, and the steps after it were fitted on that noise: their {m} changes when the noise "
                    "is removed, so the runtime can't repeat it. Refit with fewer n_components (or another "
                    "random_state) so every column is used", reason="unmatchable"
                )


def _sample(estimator, X, methods, feature_names, features, float32=False):
    try:
        import pandas as pd
    except ImportError:  # pragma: no cover - pandas is optional
        pd = None
    # A step fitted on float32 data: the rows as float32, the inputs written
    # and the ones scored (its owner scores float32 rows, and scikit-learn
    # computes in float32; KMeans refuses float64 rows).
    X = _as_float32(X, pd) if float32 else _float64_sample(X, pd)
    X = _none_as_nan(X, pd)
    if pd is not None and isinstance(X, pd.DataFrame):
        names = _feature_names_in(estimator)
        if (
            type(estimator).__name__ in ("LGBMClassifier", "LGBMRegressor", "LGBMRanker")
            and names is not None
            and len(names) == X.shape[1]
            and [_lightgbm_name(c) for c in X.columns] == [str(n) for n in names]
        ):
            # LightGBM fitted on a DataFrame keeps its own column names
            # (spaces as underscores); the sample has the originals.
            X = X.set_axis([str(n) for n in names], axis=1)
        if names is None:
            # Fitted on an array: the model's features are x0, x1, ... by
            # position, whatever the DataFrame calls its columns.
            if X.shape[1] != len(feature_names):
                raise ExportError(f"sample must have {len(feature_names)} columns", reason="invalid")
            rows = [dict(zip(feature_names, row)) for row in X.to_numpy(dtype=object)]
        else:
            absent = [n for n in feature_names if n not in {str(c) for c in X.columns}]
            if absent:
                raise ExportError(f"sample has no column {absent[0]!r}, which the model takes", reason="invalid")
            rows = X.to_dict(orient="records")
    elif (
        len(features) == 1
        and features[0]["type"] == "hashed"
        and not features[0].get("optional")  # not a DictVectorizer's one list key
        and not _is_frame(X, pd)
    ):
        rows = [{features[0]["name"]: x} for x in X]  # FeatureHasher's samples, as it takes them
    elif (
        isinstance(X, (list, tuple, np.ndarray))
        and np.ndim(X) == 1
        and len(X)
        and all(isinstance(r, collections.abc.Mapping) for r in X)
    ):
        # A DictVectorizer's dicts: a key a row leaves out stays out.
        kinds = {f["name"]: f["type"] for f in features}
        rows = []
        for r, row in enumerate(X):
            for k, v in row.items():
                kind = kinds.get(str(k))
                if kind == "number" and not (v is None or isinstance(v, numbers.Number)):
                    raise ExportError(
                        f"sample row {r}: key {k!r} holds numbers, but this row gives {v!r}",
                        reason="invalid",
                    )
                if kind == "category" and not isinstance(v, str):
                    raise ExportError(
                        f"sample row {r}: key {k!r} holds strings, but this row gives {v!r}",
                        reason="invalid",
                    )
            # A list key's string is a list of one (scikit-learn counts both
            # the same); its strings must be strings, as DictVectorizer's.
            out = {}
            for k, v in row.items():
                if kinds.get(str(k)) == "hashed":
                    v = [v] if isinstance(v, str) else v
                    if v is not None and (not _is_string_list(v) or not all(isinstance(s, str) for s in v)):
                        raise ExportError(
                            f"sample row {r}: key {k!r} holds lists of strings, but this row gives {v!r}",
                            reason="invalid",
                        )
                    v = None if v is None else list(v)
                out[str(k)] = v
            rows.append(out)
    elif len(features) == 1 and features[0]["type"] == "text" and np.asarray(X, dtype=object).ndim == 1:
        rows = [{features[0]["name"]: text} for text in X]  # a list of texts, as the vectorizer takes
    else:
        arr = np.asarray(X, dtype=object)
        names = _feature_names_in(estimator)
        if names is None:
            names = [f"x{i}" for i in range(_n_features_in(estimator, len(feature_names)))]
        if arr.ndim != 2 or arr.shape[1] != len(names):
            raise ExportError(f"sample must have {len(names)} columns", reason="invalid")
        rows = [dict(zip([str(n) for n in names], row)) for row in arr]
    keep = set(feature_names)
    numeric = {f["name"] for f in features if f["type"] == "number"}
    hashed = {f["name"] for f in features if f["type"] == "hashed"}
    # CatBoost hashes a whole number category as its digits: a string in the app.
    digits = _catboost_categories(estimator)

    def cell(name, v):
        if name in hashed:
            return _hashed_value(v, name)
        if name in digits and isinstance(v, (numbers.Integral, np.integer)) and not isinstance(v, (bool, np.bool_)):
            return str(int(v))
        # A boolean column (pd.get_dummies writes them) is 0 and 1 to
        # scikit-learn; the file has numbers.
        if name in numeric and isinstance(v, (bool, np.bool_)):
            return int(v)
        if name in numeric and isinstance(v, (str, np.str_)):
            # scikit-learn takes number-like strings, and a Dummy model takes
            # any; the runtime refuses a file whose numbers are strings.
            raise ExportError(
                f"sample column {name!r} holds a string ({str(v)!r}), but the model reads it as a number, so the app "
                "must pass a number there. Fit the model on numeric columns (a Dummy model ignores its columns' "
                "values, so drop or encode its string columns)", reason="invalid"
            )
        return _plain(v)

    inputs = [{str(k): cell(str(k), v) for k, v in row.items() if str(k) in keep} for row in rows]
    # A CatBoost model takes a whole-number category column as it is (not as floats).
    scored = X if digits else _scored_sample(X, pd)
    if float32:
        scored = _as_float32(scored, pd)  # whole-number columns too
    _check_count_sketch(estimator, scored, methods)
    outputs = {}
    for m in methods:
        out = _booster_output(estimator, m, scored)
        if out is None and m == "kneighbors":
            out = kneighbors_output(estimator, scored)
        if out is None and _row_by_row(estimator):
            out = _each_row(estimator, m, scored)
        if out is None and m == "mahalanobis" and not hasattr(estimator, m):
            *front, last = estimator.steps if hasattr(estimator, "steps") else [(None, estimator)]
            Z = scored
            for _, t in front:
                if t is not None and t != "passthrough":
                    Z = t.transform(Z)
            out = last[1].mahalanobis(Z)
        if out is None and _gpc_factor_needs_cleaning(estimator):
            out = getattr(_clean_gpc(estimator), m)(scored)  # one-vs-rest predict takes predict_proba too
        if out is None:
            out = getattr(estimator, m)(scored)
        if hasattr(out, "toarray"):  # a sparse transform output
            out = out.toarray()
        if isinstance(out, list):  # predict_proba of several outputs: each output's, side by side
            out = np.hstack([np.asarray(o, dtype=float) for o in out])
        # MissingIndicator's mask: 0 and 1 in the file. predict's booleans
        # are class labels (0.22), kept as they are.
        if np.asarray(out).dtype == bool and m != "predict":
            out = np.asarray(out, dtype=float)
        outputs[m] = _plain(np.asarray(out))
    return {"inputs": inputs, "outputs": outputs}


def _gpc_models(estimator):
    """Every fitted binary Gaussian process classifier (the Laplace models)
    in `estimator`: a GaussianProcessClassifier's own, wherever it sits (the
    last step, or inside a wrapper such as OneVsRestClassifier or a
    BaggingClassifier)."""
    found, seen = [], set()

    def walk(node):
        if id(node) in seen:
            return
        seen.add(id(node))
        if isinstance(node, (list, tuple)):
            for item in node:
                walk(item)
        elif isinstance(node, dict):
            for item in node.values():
                walk(item)
        elif isinstance(node, np.ndarray):
            if node.dtype == object:  # an array of fitted estimators
                for item in node.ravel():
                    walk(item)
        elif type(node).__module__.startswith("sklearn.") and hasattr(node, "__dict__"):
            if type(node).__name__ == "_BinaryGaussianProcessClassifierLaplace" and hasattr(node, "L_"):
                found.append(node)
            for item in vars(node).values():
                walk(item)

    walk(estimator)
    return found


def _gpc_factor_needs_cleaning(estimator):
    """GaussianProcessClassifier.predict_proba solves with the whole of L_
    (scipy.linalg.solve), but only its lower triangle is the Cholesky factor:
    SciPy 1.18's cholesky(lower=True) leaves other values above the diagonal
    from 33 rows up, and they change scikit-learn's probabilities (often to
    NaN), and one-vs-rest predict, which compares them. The runtime solves
    with the lower triangle, so the sample is scikit-learn's output from a
    copy whose L_ has zeros there."""
    return any(np.any(np.triu(np.asarray(e.L_), 1)) for e in _gpc_models(estimator))


def _clean_gpc(estimator):
    import copy

    clean = copy.deepcopy(estimator)
    for e in _gpc_models(clean):
        e.L_ = np.tril(e.L_)
    return clean


# Steps whose transform scikit-learn computes on the whole batch at once (its
# start and its stopping test take every row). The runtime gives each row's
# answer alone, so the sample's outputs are scikit-learn's for one row at a
# time.
ROW_BY_ROW = ("NMF", "MiniBatchNMF")


def _row_by_row(estimator):
    if type(estimator).__name__ in ROW_BY_ROW:
        return True
    try:
        params = estimator.get_params(deep=True).values()
    except Exception:  # not a scikit-learn estimator
        return False
    # Nested steps' types (a ColumnTransformer's fitted copies have the same).
    return any(type(v).__name__ in ROW_BY_ROW for v in params)


def _each_row(estimator, method, X):
    """scikit-learn's `method` for each row of X alone, stacked."""
    n = X.shape[0] if hasattr(X, "shape") else len(X)
    rows = []
    for i in range(n):
        one = X.iloc[[i]] if hasattr(X, "iloc") else X[i:i + 1]
        out = getattr(estimator, method)(one)
        if hasattr(out, "toarray"):
            out = out.toarray()
        rows.append(np.asarray(out))
    return np.concatenate(rows) if rows else None


def _new_options(node):
    """Whether a step uses a 0.22 option that older runtimes would ignore
    (OPTIONS_SCHEMA_VERSION): a text analyzer other than "word",
    strip_accents, a CatBoost classifier's probability_threshold, a step
    fitted on float32 data ("fit_dtype": its sample's tolerance), a
    DummyClassifier's "decision" (a constant member), a BaggingRegressor's
    "targets", "outlier_zeros", or Minkowski's weights "w"."""
    if isinstance(node, dict):
        if node.get("fit_dtype") == "float32" and "type" in node:
            return True
        if "ngram_range" in node and (node.get("analyzer") in ("char", "char_wb") or node.get("strip_accents")):
            return True
        if node.get("type") == "CatBoostClassifier" and "probability_threshold" in node:
            return True
        if node.get("type") == "DummyClassifier" and "decision" in node:
            return True  # a constant one-vs-rest or output-code member
        if node.get("type") == "BaggingRegressor" and node.get("targets", 1) > 1:
            return True  # several targets
        if node.get("type") == "RadiusNeighborsClassifier" and node.get("outlier_zeros"):
            return True  # an outlier_label outside an ensemble's classes
        if node.get("metric") == "minkowski" and "w" in node:
            return True  # a weighted Minkowski distance
        if str(node.get("type", "")).startswith("XGB") and "missing" in node:
            return True  # XGBoost's missing value
        if node.get("type") == "TransformedTargetRegressor" and "transformer" in node:
            return True  # a target transformer run as steps
        return any(_new_options(v) for v in node.values())
    if isinstance(node, list):
        return any(_new_options(v) for v in node)
    return False


def _unsorted_quantiles(node):
    """Whether an XGBoost model anywhere in the steps carries
    "sorted_quantiles" (QUANTILES_SCHEMA_VERSION): quantiles as an XGBoost
    before 3.4 predicts them, which a runtime before 0.23 would sort."""
    if isinstance(node, dict):
        if str(node.get("type", "")).startswith("XGB") and "sorted_quantiles" in node:
            return True
        return any(_unsorted_quantiles(v) for v in node.values())
    if isinstance(node, list):
        return any(_unsorted_quantiles(v) for v in node)
    return False


def _weighted_columns(node):
    """Whether a ColumnTransformer anywhere in the steps weights a branch."""
    if isinstance(node, dict):
        if node.get("type") == "ColumnTransformer" and any("weight" in t for t in node["transformers"]):
            return True
        return any(_weighted_columns(v) for v in node.values())
    if isinstance(node, list):
        return any(_weighted_columns(v) for v in node)
    return False


MULTILABEL = ("OneVsRestClassifier", "MLPClassifier", "RidgeClassifier", "RidgeClassifierCV")


def _xgb_targets(final):
    """An XGBoost model's num_target: its outputs, one per target (or label)."""
    import json

    if not type(final).__name__.startswith("XGB"):
        return 1
    config = json.loads(final.get_booster().save_config())
    return int(config["learner"]["learner_model_param"].get("num_target", "1"))


def _multilabel(final):
    """A OneVsRestClassifier, MLPClassifier or RidgeClassifier fitted on a 0/1
    indicator per label (from 0.20, an XGBClassifier too)."""
    if type(final).__name__ in ("XGBClassifier", "XGBRFClassifier"):
        return _xgb_targets(final) > 1
    if type(final).__name__ == "CatBoostClassifier":
        return catboost_labels(final) > 0
    binarizer = getattr(final, "label_binarizer_", None) or getattr(final, "_label_binarizer", None)
    return type(final).__name__ in MULTILABEL and getattr(
        binarizer, "y_type_", None
    ) == "multilabel-indicator"


def _classes_per_output(final):
    """Each output's classes_ of a classifier with several outputs."""
    if _multilabel(final):  # an indicator per label
        name = type(final).__name__
        labels = (_xgb_targets(final) if name.startswith("XGB")
                  else catboost_labels(final) if name == "CatBoostClassifier" else len(final.classes_))
        return [np.array([0, 1])] * labels
    if type(final).__name__ == "MultiOutputClassifier":
        return [_unfrozen(e).classes_ for e in final.estimators_]
    if type(final).__name__ == "ClassifierChain":  # classes_ is in chain order
        classes = [None] * len(final.order_)
        for i, k in enumerate(final.order_):
            classes[k] = _unfrozen(final.estimators_[i]).classes_
        return classes
    return list(final.classes_)


# Classifiers whose predict_proba, fitted on one class, isn't one column of 1:
# two columns (HistGradientBoosting's sigmoid, MLP's logistic output), or an
# error (LinearDiscriminantAnalysis).
_ONE_CLASS_NO_PROBA = ("HistGradientBoostingClassifier", "MLPClassifier", "LinearDiscriminantAnalysis")


def _with_outlier_label(final, classes, label):
    """classes, then a RadiusNeighborsClassifier's outlier_label that isn't
    one of them, which must be of their type (the app couldn't tell them
    apart otherwise)."""

    def kind(c):
        return bool if isinstance(c, bool) else str if isinstance(c, str) else float

    if kind(label) != kind(classes[0]):
        raise ExportError(
            f"{type(final).__name__}(outlier_label={label!r}) must be of the classes' type (strings, numbers or "
            "booleans)",
            reason="invalid",
        )
    return classes + [label]


def _one_class(final):
    """Whether the model's last step is a classifier fitted on one class
    (with one output), which predicts that class for every row."""
    classes = getattr(final, "classes_", None)
    # classes_ first: is_classifier() raises for an object that isn't an estimator.
    if classes is None or isinstance(classes, list) or not is_classifier(final):
        return False
    classes = np.asarray(classes)
    return classes.ndim == 1 and len(classes) == 1


def _constant_classifier(step):
    """A classifier fitted on one class (0.22), written as the
    DummyClassifier it amounts to: every runtime runs that step, and its
    predict and predict_proba are scikit-learn's (the class, and 1)."""
    return {"type": "DummyClassifier", "proba": [1.0], "predict": 0}


def _class_labels(classes, what):
    """Class labels as the file holds them: strings, numbers, or booleans
    (0.22, schema_version 5: the app gets true and false), never mixed with
    the others."""
    classes = _plain(np.asarray(classes))
    if not all(isinstance(c, (str, numbers.Number)) for c in classes):
        raise ExportError(f"{what} must be strings, numbers or booleans (got {classes!r})", reason="invalid")
    booleans = sum(isinstance(c, bool) for c in classes)
    if booleans not in (0, len(classes)):
        raise ExportError(
            f"{what} mixes booleans with other labels (got {classes!r}); the app couldn't tell True from 1",
            reason="invalid",
        )
    return classes


def _output_classes(final, k, classes):
    return _class_labels(classes, f"{type(final).__name__}: output {k}'s classes")


def _boolean_labels(output):
    """Whether the output's classes are booleans (OPTIONS_SCHEMA_VERSION)."""
    classes = output.get("classes") or []
    flat = [c for per in classes for c in per] if classes and isinstance(classes[0], list) else classes
    return any(isinstance(c, bool) for c in flat)


def _metadata(metadata):
    """A copy of `metadata` as plain JSON: an object with string keys, made of
    strings, finite numbers, booleans, None, lists and objects. Anything else
    (NaN, a datetime, a numpy array) is refused rather than changed."""
    if not isinstance(metadata, dict):
        raise ExportError(f"metadata must be a dict, not {type(metadata).__name__}", reason="invalid")
    try:
        text = json.dumps(metadata, allow_nan=False)
    except (TypeError, ValueError) as e:
        raise ExportError(
            f"metadata must be plain JSON (strings, finite numbers, booleans, None, lists, dicts): {e}",
            reason="invalid",
        ) from e
    copy = json.loads(text)
    if copy != metadata:
        raise ExportError("metadata must have string keys and lists, not tuples or other keys", reason="invalid")
    return copy


def build_document(
    estimator: Any,
    *,
    sample: Any = None,
    metadata: Mapping[str, Any] | None = None,
    text_feature: str = "text",
    packed: bool = False,
    target_encoder: Any = None,
    hashed_feature: str = "features",
) -> dict[str, Any]:
    """Returns the .lk.json document for a fitted estimator or Pipeline, as a dict.

    `metadata` is an optional dict of your own fields (a model version, the
    training date, metrics), written as the file's "metadata" and read in the
    app as `model.metadata`.

    `text_feature` names the input of a pipeline that starts with a text
    vectorizer and was fitted on a list of strings: rows in the app hold the
    text under this name (`{text: "..."}` by default). A vectorizer inside a
    ColumnTransformer reads a named DataFrame column instead.

    `hashed_feature` names the input of a pipeline that starts with a
    FeatureHasher: rows in the app hold each sample (a dict, a list of names,
    or a list of [name, value] pairs) under this name
    (`{features: {...}}` by default).

    `packed=True` writes the steps' long lists of numbers (coefficients,
    tree nodes, stored training points) as base64 of their binary values:
    the file is about half the size and loads faster, but needs
    react-native-learnkit 0.8 or later (schema_version 2). A file with
    nothing to pack stays at schema_version 1.

    `target_encoder` is the fitted LabelEncoder, LabelBinarizer or
    MultiLabelBinarizer that encoded the labels the classifier was fitted
    on, so the file names the original labels: `classes` (and `predict`) in
    the app are the labels the encoder was fitted on. A LabelEncoder (or a
    binary LabelBinarizer) relabels the classes; for a classifier with
    several outputs, pass a list with one per output (None leaves one as it
    is). A MultiLabelBinarizer, or a LabelBinarizer of more than two classes,
    writes a 0/1 column per label: the model is then multilabel, and the
    file names each output (`outputNames` in the app).

    Raises UnsupportedStepError naming the first step the runtime can't run,
    and ExportError for anything else that would stop the app from
    reproducing the model.
    """
    if isinstance(estimator, type):
        raise ExportError(
            f"export() takes a fitted model, not the class {estimator.__name__}: fit an instance and pass that",
            reason="invalid",
        )
    if _requires_fit(estimator):
        try:
            check_is_fitted(estimator)
        except NotFittedError as e:
            raise ExportError(f"the model is not fitted: {e}", reason="invalid") from e
        except TypeError:
            # Not a scikit-learn estimator at all: refused by name below, as
            # any step the exporter doesn't know (UnsupportedStepError).
            pass

    _check_sklearn_version(sklearn.__version__)
    steps = with_final_estimator(_steps_of(estimator))
    if not steps:
        raise ExportError("the pipeline has no steps", reason="invalid")
    exported = []
    one_class = _one_class(steps[-1])
    for index, step in enumerate(steps):
        fn = exporter_for(step)
        if fn is None:
            raise UnsupportedStepError(index, step)
        exported.append(_constant_classifier(step) if one_class and index == len(steps) - 1 else fn(step))
    for index, step in enumerate(steps[:-1]):
        # The runtime runs every step but the last as a transformer (a
        # selector such as RFE has its estimator's predict too, but is
        # written as the columns it keeps).
        name = type(step).__name__
        kind = "transform" if name in SELECTORS or name in TRANSFORMING_ESTIMATORS else _task(step)
        if name == "LinearDiscriminantAnalysis" and exported[index]["transform"] is None:
            raise ExportError(
                f"step {index} (LinearDiscriminantAnalysis) has no transform with solver='lsqr'",
                reason="invalid",
            )
        if kind != "transform":
            raise ExportError(
                f"step {index} ({type(step).__name__}) is a {kind.replace('_', ' ')} model in the middle of the "
                "pipeline; the runtime runs only transformers before the final step", reason="invalid"
            )

    lists = _list_keys(sample) if type(steps[0]).__name__ == "DictVectorizer" else set()
    input_schema, dropped = _input_schema(estimator, steps, text_feature, hashed_feature, lists)
    if dropped:
        _renumber_columns(exported[0], dropped)

    final = steps[-1]
    task = _task(final)
    methods = [m for m in METHODS if m != "kneighbors" and hasattr(estimator, m)]
    if task == "covariance" or type(final).__name__ == "EllipticEnvelope":
        # A Pipeline has no mahalanobis; its last step does (0.19).
        methods = [m for m in METHODS if m == "mahalanobis" or (task != "covariance" and m in methods)]
    if final is not unwrapped(estimator) and not hasattr(final, "transform"):
        # An RFE that ends the model has transform; the file's last step,
        # its estimator_, doesn't.
        methods = [m for m in methods if m != "transform" or not _ends_in_rfe(estimator)]
    if task == "neighbors":
        methods = ["kneighbors"]
    if task == "transform":
        # A pipeline of transformers runs transform, and from 0.22 a last
        # PCA's or FactorAnalysis's score_samples and score, which the
        # runtime derives from the step's field (so the file can't list them).
        methods = ["transform"]
        gaussian = score_samples_field(final)
        if gaussian is not None:
            exported[-1]["score_samples"] = gaussian
    if exported[-1]["type"] == "LinearDiscriminantAnalysis" and exported[-1]["transform"] is None:
        methods.remove("transform")  # solver="lsqr" has none
    if type(final).__name__ in _BOOSTER_METHODS:
        methods = list(_BOOSTER_METHODS[type(final).__name__])
        if "trees" in exported[-1].get("model", {}):
            # CatBoost's non-symmetric trees (grow_policy Depthwise or
            # Lossguide): its JSON model doesn't keep the leaves' numbers.
            methods.remove("apply")
        booster = exported[-1].get("booster")
        learner = booster.get("learner", {}) if isinstance(booster, dict) else {}
        if learner.get("gradient_booster", {}).get("name") == "gblinear":
            methods.remove("apply")  # no trees
        if learner.get("objective", {}).get("name") == "binary:logitraw":
            # XGBClassifier's predict_proba is [1 - margin, margin] here,
            # which XGBoost itself calls unsupported: not offered.
            methods.remove("predict_proba")
    if one_class:
        # Written as the constant classifier it is: predict, and predict_proba
        # where scikit-learn gives one column of 1 and has predict_log_proba
        # too (the runtime derives it from the DummyClassifier: 0).
        proba = type(final).__name__ not in _ONE_CLASS_NO_PROBA and hasattr(final, "predict_log_proba")
        methods = [m for m in methods if m in ("predict", "score") or (proba and m in ("predict_proba",))]
    if type(final).__name__ == "GaussianProcessClassifier" and exported[-1]["type"] == "OneVsOneClassifier":
        # multi_class="one_vs_one" (0.22): scikit-learn's predict_proba
        # refuses it, and it has no decision_function.
        methods = [m for m in methods if m in ("predict", "score")]
    if type(final).__name__ == "VotingClassifier" and final.voting == "soft" and not final.flatten_transform:
        methods.remove("transform")  # one 2-D array per member, not rows
    targets = 1
    if exported[-1]["type"] in ("MultiOutputRegressor", "RegressorChain"):
        targets = len(exported[-1]["estimators"])
    elif exported[-1]["type"] in ("PLSRegression", "PLSCanonical", "CCA"):
        targets = len(exported[-1]["predict"]["maps"][0]["weights"])
    elif exported[-1]["type"] == "KernelRidge" and np.ndim(final.dual_coef_) == 2:
        targets = len(exported[-1]["dual_coef"][0])
    elif exported[-1]["type"] == "GaussianProcessRegressor" and np.ndim(final.alpha_) == 2:
        targets = len(exported[-1]["alpha"][0])
    elif exported[-1]["type"] in ("TransformedTargetRegressor", "BaggingRegressor"):
        targets = exported[-1].get("targets", 1)  # 0.22: several target columns
    elif exported[-1]["type"] == "MLPRegressor":
        targets = len(exported[-1]["layers"][-1]["intercept"])  # one output unit per target
    elif exported[-1]["type"] in ("XGBRegressor", "XGBRFRegressor"):
        targets = _xgb_targets(final)  # 0.20: one output per target
    elif exported[-1]["type"] == "CatBoostRegressor":
        targets = len(exported[-1]["model"]["scale_and_bias"][1])  # MultiRMSE: one output per target
    if targets > 1 and type(final).__name__ not in _BOOSTER_METHODS:
        # The runtime predicts several targets; apply etc. stay single-target,
        # but for XGBoost (its margins and leaves).
        methods = ["predict"]
    multi_output = exported[-1]["type"] in ("MultiOutputClassifier", "ClassifierChain") or _multilabel(final)
    if multi_output:
        # A label per output; trees, forests and k-neighbours fitted on several
        # class columns are written as one copy per output, without their
        # other methods.
        methods = [m for m in methods if m in ("predict", "predict_proba", "decision_function")]
    output = {"task": task, "methods": methods}
    if targets > 1:
        output["targets"] = targets
    if multi_output:
        output["classes"] = [_output_classes(final, k, c) for k, c in enumerate(_classes_per_output(final))]
        # A RadiusNeighborsClassifier's outlier_label outside an output's
        # classes (0.22): predict gives it, after that output's classes.
        for k, member in enumerate(exported[-1].get("estimators", [])):
            last = member["steps"][-1] if member.get("steps") else {}
            if "outlier_label" in last:
                output["classes"][k] = _with_outlier_label(final, output["classes"][k], last["outlier_label"])
                methods[:] = [m for m in methods if m not in ("predict_proba", "predict_log_proba")]
    elif task == "classification":
        classes = _class_labels(final.classes_, f"{type(final).__name__}.classes_")
        if "outlier_label" in exported[-1]:
            # A RadiusNeighborsClassifier's outlier_label that isn't a class
            # (0.22): predict gives it, after the classes.
            classes = _with_outlier_label(final, classes, exported[-1]["outlier_label"])
            methods[:] = [m for m in methods if m not in ("predict_proba", "predict_log_proba")]
        output["classes"] = classes

    packed_count = 0
    if packed:
        exported, packed_count = pack_arrays(exported)

    doc = {
        "format": FORMAT,
        "schema_version": QUANTILES_SCHEMA_VERSION
        if _unsorted_quantiles(exported)
        else OPTIONS_SCHEMA_VERSION
        if _new_options(exported) or _boolean_labels(output)
        else WEIGHTS_SCHEMA_VERSION
        if _weighted_columns(exported)
        else MULTI_OUTPUT_SCHEMA_VERSION
        if multi_output
        else PACKED_SCHEMA_VERSION
        if packed_count
        else PLAIN_SCHEMA_VERSION,
        "exporter_version": _exporter_version(),
        "sklearn_version": sklearn.__version__,
    }
    if metadata is not None:
        doc["metadata"] = _metadata(metadata)
    doc |= {
        "input": input_schema,
        "steps": exported,
        "output": output,
    }
    if sample is not None:
        names = [f["name"] for f in doc["input"]["features"]]
        doc["sample"] = _sample(estimator, sample, methods, names, doc["input"]["features"],
                                float32=_fitted_on_float32(doc["steps"]))
    if target_encoder is not None:
        decode(doc["output"], doc.get("sample"), target_encoder)
    return doc


def export(
    estimator: Any,
    path: str | os.PathLike[str] | None = None,
    *,
    sample: Any = None,
    metadata: Mapping[str, Any] | None = None,
    text_feature: str = "text",
    packed: bool = False,
    target_encoder: Any = None,
    binary: bool | None = None,
    hashed_feature: str = "features",
) -> dict[str, Any]:
    """Writes a fitted estimator or Pipeline to `path` as .lk.json, or as a
    binary file (.lkb).

    `sample` is optional input rows (a DataFrame or 2-D array). Their inputs
    and scikit-learn's outputs are embedded so the app can check, on the
    device, that it reproduces them (`model.selfTest()`).

    `metadata` is an optional dict of your own fields, read in the app as
    `model.metadata` (see build_document).

    `text_feature` names the text input of a pipeline that starts with a
    vectorizer (see build_document). Its sample is a list of strings.
    `hashed_feature` names the input of one that starts with a FeatureHasher;
    its sample is a list of what FeatureHasher takes.

    `packed=True` writes long lists of numbers as base64, for a smaller file
    that loads faster in react-native-learnkit 0.8 or later (see
    build_document).

    `target_encoder` is the LabelEncoder, LabelBinarizer or
    MultiLabelBinarizer that encoded y, so the app gets the original labels
    (see build_document).

    `binary=True`, or a `path` ending in .lkb, writes a binary file: the
    document as a JSON header, its lists of numbers raw after it (see
    to_binary). It loads several times faster than JSON for a large model,
    such as a big forest, in react-native-learnkit 0.19 or later; the app
    loads it from a file or bytes, not as an imported object.

    Returns the document as a dict; with `path=None` nothing is written. To
    check the file in the app, publish `file_sha256(path)` with it and pass
    that to `loadModelFromFile(path, { sha256 })`.
    """
    doc = build_document(
        estimator,
        sample=sample,
        metadata=metadata,
        text_feature=text_feature,
        packed=packed,
        target_encoder=target_encoder,
        hashed_feature=hashed_feature,
    )
    if binary is None:
        binary = path is not None and str(path).endswith(".lkb")
    if binary and path is not None:
        with open(path, "wb") as f:
            f.write(to_binary(doc))
    elif path is not None:
        with open(path, "w", encoding="utf-8") as f:
            # Python's float repr is the shortest string that reads back to
            # the same double, so the runtime sees exactly the fitted values.
            # allow_nan=False keeps the file strict JSON (NaN is null).
            json.dump(doc, f, separators=(",", ":"), allow_nan=False)
    return doc


def file_sha256(path: str | os.PathLike[str]) -> str:
    """The SHA-256 of the file at `path`, as 64 lowercase hex digits: what
    the app passes as `sha256` to check that it loads exactly this file."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()
