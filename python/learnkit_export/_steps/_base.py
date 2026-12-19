"""The step registry (`register`, `exporter_for`, `supported_steps`), the scikit-learn version, and the
value helpers every exporter uses: NaN as null, infinities refused, float64 checks."""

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


def _category_value(value, what):
    """A category as the file holds it: a string, a number, or None for a
    missing value (NaN or None)."""
    if value is None or _is_nan(value):
        return None
    if isinstance(value, (str, np.str_)):
        return str(value)
    if isinstance(value, (bool, np.bool_)):
        raise ExportError(f"{what} is a boolean ({value!r}); encode booleans as strings or 0/1")
    if isinstance(value, (numbers.Real, np.number)):
        return _float(value, what)
    raise ExportError(f"{what} must be a string or a number (got {type(value).__name__})")


def _column_kind(values, what):
    """'category' for a column of strings, 'number' for numbers."""
    kinds = set()
    for v in values:
        v = _category_value(v, what)
        if v is not None:
            kinds.add("category" if isinstance(v, str) else "number")
    if len(kinds) > 1:
        raise ExportError(f"{what} mixes strings and numbers; use one type per column")
    return kinds.pop() if kinds else "number"


def _matrix(values, what, name):
    """A float64 matrix as rows, refusing a fit computed in float32 (where
    scikit-learn then projects in float32, which the runtime doesn't repeat)."""
    arr = values.toarray() if sp.issparse(values) else np.asarray(values)
    if np.issubdtype(arr.dtype, np.floating) and arr.dtype != np.float64:
        raise ExportError(
            f"{name} was fitted on {arr.dtype} data; scikit-learn then projects in {arr.dtype}, which the runtime "
            "doesn't repeat. Fit it on float64 data"
        )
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
    """Refuses a linear model fitted on float32 data: its coef_ stays float32
    and scikit-learn computes its outputs in float32, which the runtime
    (float64) doesn't repeat."""
    if np.issubdtype(coef.dtype, np.floating) and coef.dtype != np.float64:
        name = type(step).__name__
        raise ExportError(
            f"{name} was fitted on {coef.dtype} data; scikit-learn then computes in {coef.dtype}, which the runtime "
            "doesn't: fit it on float64 (a float32 encoder or vectorizer before it gives float32 data)"
        )
    return coef
