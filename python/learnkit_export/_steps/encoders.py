"""Encoders and DictVectorizer (cpp/Encoders.cpp)."""

import warnings
import numpy as np
import scipy.sparse as sp
from ..errors import ExportError
from ._base import _category_value, _float, _floats, _is_nan, output_dtype, register
from .inputs import dict_keys


@register("DictVectorizer")
def _dict_vectorizer(step):
    _, _, _, columns = dict_keys(step)
    return {
        "type": "DictVectorizer",
        "separator": step.separator,
        "columns": [{"feature": k, "value": value} for k, value in columns],
        # A sparse matrix: the scalers after it then multiply by 1 / scale_.
        "sparse": bool(step.sparse),
        **output_dtype(step, "DictVectorizer"),
    }


# ---------------------------------------------------------------------------
# Encoders
# ---------------------------------------------------------------------------

_UNKNOWN_STRING = "\x00learnkit:unknown"


def _probe(step, columns):
    """Runs step.transform on rows built from `columns` (one list of values per
    input column, padded with its first value) and returns a dense array."""
    n = max(len(c) for c in columns)
    cols = [list(c) + [c[0]] * (n - len(c)) for c in columns]
    names = getattr(step, "feature_names_in_", None)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if names is not None:
            import pandas as pd

            X = pd.DataFrame({name: pd.Series(c, dtype=object if _has_strings(c) else None) for name, c in zip(names, cols)})
        else:
            X = np.array(cols, dtype=object).T
            if not any(_has_strings(c) for c in cols):
                X = X.astype(np.float64)
        out = step.transform(X)
    return out.toarray() if sp.issparse(out) else np.asarray(out, dtype=np.float64)


def _has_strings(values):
    return any(isinstance(v, (str, np.str_)) for v in values)


def _unknown_value(categories):
    """A value of the column's type that isn't one of its categories."""
    if _has_strings(categories):
        return _UNKNOWN_STRING
    finite = [float(v) for v in categories if v is not None and not _is_nan(v)]
    if not finite:
        return 0.0
    # Past 2**53, max + 1 is max itself: the next double up is still unknown
    # (and below the smallest one, where max is infinite).
    for v in (max(finite) + 1.0, float(np.nextafter(max(finite), np.inf)), float(np.nextafter(min(finite), -np.inf))):
        if np.isfinite(v) and v not in finite:
            return v
    return 0.0 if 0.0 not in finite else 0.5


def _categories(step):
    name = type(step).__name__
    return [[_category_value(v, f"{name}.categories_[{j}]") for v in cats] for j, cats in enumerate(step.categories_)]


def _check_missing_categories(step):
    for j, cats in enumerate(step.categories_):
        missing = [v for v in cats if v is None or _is_nan(v)]
        if len(missing) > 1:
            raise ExportError(
                f"{type(step).__name__}.categories_[{j}] has both None and NaN as categories; the app reads both "
                "as null",
                reason="limit",
            )


@register("OneHotEncoder")
def _one_hot_encoder(step):
    # Learn what transform does for each category, and for an unknown value,
    # from transform itself: drop, infrequent categories and handle_unknown
    # then need no special cases.
    _check_missing_categories(step)
    raw = [list(c) for c in step.categories_]
    widths = [int(w) for w in step._n_features_outs]
    starts = np.concatenate([[0], np.cumsum(widths)])
    out = _probe(step, raw)

    def hot(row, j):
        block = row[starts[j] : starts[j + 1]]
        ones = np.flatnonzero(block)
        return int(ones[0]) if len(ones) else None

    columns = [[hot(out[k], j) for k in range(len(raw[j]))] for j in range(len(raw))]
    unknown_error = step.handle_unknown == "error"
    unknown = [None] * len(raw)
    if not unknown_error:
        probe = _probe(step, [[_unknown_value(c)] for c in raw])
        unknown = [hot(probe[0], j) for j in range(len(raw))]
    return {
        "type": "OneHotEncoder",
        "categories": _categories(step),
        "widths": widths,
        "columns": columns,
        "unknown": unknown,
        "unknown_error": unknown_error,
    }


@register("OrdinalEncoder")
def _ordinal_encoder(step):
    _check_missing_categories(step)
    raw = [list(c) for c in step.categories_]
    out = _probe(step, raw)
    codes = [[_float(out[k, j], "OrdinalEncoder code") for k in range(len(raw[j]))] for j in range(len(raw))]
    unknown_error = step.handle_unknown == "error"
    unknown_value = None
    if not unknown_error:
        unknown_value = _float(step.unknown_value, "OrdinalEncoder.unknown_value")
    return {
        "type": "OrdinalEncoder",
        "categories": _categories(step),
        "codes": codes,
        "unknown_error": unknown_error,
        "unknown_value": unknown_value,
    }


@register("TargetEncoder")
def _target_encoder(step):
    # transform (not fit_transform, which cross-fits): category k of column j
    # becomes encodings_, one value per class for a multiclass target; any
    # other value becomes target_mean_. Read back from transform itself.
    _check_missing_categories(step)
    raw = [list(c) for c in step.categories_]
    out = _probe(step, raw)
    unknown = _floats(np.atleast_1d(step.target_mean_), "TargetEncoder.target_mean_")
    k = len(unknown)
    encodings = [
        [_floats(out[c, j * k : (j + 1) * k], f"TargetEncoder.encodings_[{j}]") for c in range(len(raw[j]))]
        for j in range(len(raw))
    ]
    return {"type": "TargetEncoder", "categories": _categories(step), "encodings": encodings, "unknown": unknown}
