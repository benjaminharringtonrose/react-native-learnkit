"""The step registry (`register`, `exporter_for`, `supported_steps`), the scikit-learn version, and the
value helpers every exporter uses: NaN as null, infinities refused, float64 checks."""

import functools
import math
import numbers
import re
import numpy as np
import scipy.sparse as sp
from ..errors import ExportError


def sklearn_version():
    import sklearn

    return sklearn.__version__


def _sklearn_before(major, minor):
    """Whether the installed scikit-learn is older than major.minor."""
    m = re.match(r"(\d+)\.(\d+)", sklearn_version())
    return bool(m) and (int(m.group(1)), int(m.group(2))) < (major, minor)

_EXPORTERS = {}


# The fitted arrays that hold a model's parameters in its training data's
# type: a float32 one means the model was fitted on float32 data. Not the
# neighbours' points: scikit-learn computes their distances in float64.
_FITTED_ARRAYS = ("coef_", "coefs_", "cluster_centers_", "subcluster_centers_", "components_", "means_")


def fitted_on_float32(step):
    """Whether a step (a clusterer, linear model, MLP, decomposition,
    mixture, LDA or QDA) was fitted on float32 data (0.22): its parameters
    are float32, and scikit-learn computes in float32."""
    for attribute in _FITTED_ARRAYS:
        values = getattr(step, attribute, None)
        if values is None:
            continue
        arrays = values if isinstance(values, list) else [values]
        if any(getattr(a, "dtype", None) == np.float32 for a in arrays):
            return True
    return False


def output_dtype(step, name):
    """A vectorizer's float dtype (0.22): float64 (or an integer type) needs
    nothing; float32 writes "fit_dtype": "float32", since scikit-learn writes
    its output in float32 (and computes TF-IDF and the norms in float32), so
    the sample is held to float32's precision. Other float types (float16)
    round more than float32's tolerance allows."""
    dtype = np.dtype(step.dtype)
    if not np.issubdtype(dtype, np.floating) or dtype == np.float64:
        return {}
    if dtype == np.float32:
        return {"fit_dtype": "float32"}
    raise ExportError(
        f"{name}(dtype={dtype.name}) is not supported: {dtype.name} rounds more than the runtime's tolerance "
        "allows (use float32 or float64)", reason="unmatchable")


def register(*cls_names):
    def wrap(fn):
        # A step fitted on float32 data says "fit_dtype": "float32": scikit-learn
        # scores float32 rows in float32, so its sample is held to float32's
        # precision (the runtime computes in float64 from the same values).
        @functools.wraps(fn)
        def exporter(step, *args, **kwargs):
            doc = fn(step, *args, **kwargs)
            if isinstance(doc, dict) and "type" in doc and fitted_on_float32(step):
                doc = {**doc, "fit_dtype": "float32"}
            return doc

        for name in cls_names:
            _EXPORTERS[name] = exporter
        return exporter

    return wrap


def exporter_for(step):
    return _EXPORTERS.get(type(step).__name__)


def supported_steps() -> list[str]:
    """The class names the exporter can write, sorted: scikit-learn's, and
    XGBoost's, LightGBM's and CatBoost's estimators."""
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
        raise ExportError(f"{what} must be numeric (got dtype {arr.dtype})", reason="invalid")
    arr = arr.astype(np.float64)
    if np.isinf(arr).any():
        raise ExportError(f"{what} has infinite values, which a model file can't hold", reason="limit")
    return [None if math.isnan(v) else v for v in arr.reshape(-1).tolist()]


def _optional_floats(values, what):
    return None if values is None else _floats(values, what)


def _float(value, what):
    if isinstance(value, np.ndarray):
        if value.size != 1:
            raise ExportError(f"{what} must be a single number", reason="invalid")
        value = value.reshape(-1)[0]
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (numbers.Real, np.number)):
        raise ExportError(f"{what} must be a number (got {value!r})", reason="invalid")
    value = float(value)
    if math.isinf(value):
        raise ExportError(f"{what} is infinite, which a model file can't hold", reason="limit")
    return None if math.isnan(value) else value


def _category_value(value, what):
    """A category as the file holds it: a string, a number, or None for a
    missing value (NaN or None). A boolean is 0 or 1 (0.22), as numpy
    compares it, and the app passes true, false, 0 or 1."""
    if value is None or _is_nan(value):
        return None
    if isinstance(value, (str, np.str_)):
        return str(value)
    if isinstance(value, (bool, np.bool_)):
        return 1.0 if value else 0.0
    if isinstance(value, (numbers.Real, np.number)):
        return _float(value, what)
    raise ExportError(f"{what} must be a string or a number (got {type(value).__name__})", reason="invalid")


def _column_kind(values, what):
    """'category' for a column of strings, 'number' for numbers."""
    kinds = set()
    for v in values:
        v = _category_value(v, what)
        if v is not None:
            kinds.add("category" if isinstance(v, str) else "number")
    if len(kinds) > 1:
        raise ExportError(f"{what} mixes strings and numbers; use one type per column", reason="invalid")
    return kinds.pop() if kinds else "number"


def _matrix(values, what, name):
    """A matrix as rows (float32 values are exact as float64: a step fitted
    on float32 data is marked by register)."""
    arr = values.toarray() if sp.issparse(values) else np.asarray(values)
    return [_floats(row, what) for row in np.atleast_2d(arr)]


# ---------------------------------------------------------------------------
# SimpleImputer
# ---------------------------------------------------------------------------


def _is_nan(value):
    try:
        return value is not None and math.isnan(value)
    except TypeError:
        return False


# ---------------------------------------------------------------------------
# Linear models
# ---------------------------------------------------------------------------


def _float64_coef(step, coef):
    """A linear model's coefficients. Fitted on float32 data (0.22) they are
    float32, exact as float64, and register marks the step."""
    return coef


def _refuse_float32(step, values, why):
    """Refuses float32 values where scikit-learn's float32 arithmetic isn't
    within float32's precision of the runtime's (`why` says what it does)."""
    if np.issubdtype(values.dtype, np.floating) and values.dtype != np.float64:
        name = type(step).__name__
        raise ExportError(f"{name} was fitted on {values.dtype} data; {why}, which the runtime doesn't: fit it on "
                          "float64", reason="unmatchable")
