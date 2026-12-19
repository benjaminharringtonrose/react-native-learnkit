"""Row-wise preprocessing and feature selection (cpp/Preprocessing.cpp)."""

import numpy as np
from ..errors import ExportError
from ._base import _float, _floats, _optional_floats, _refuse_float32, register, sklearn_version


# ---------------------------------------------------------------------------
# Row-wise preprocessing and feature selection
# ---------------------------------------------------------------------------


@register("Binarizer")
def _binarizer(step):
    # transform: x = 1 if x > threshold else 0
    return {"type": "Binarizer", "threshold": _float(step.threshold, "Binarizer.threshold")}


@register("Normalizer")
def _normalizer(step):
    # transform: x = x / norm(x) per row; "max" is exact, "l1" and "l2" match
    # within the parity tolerance (numpy's sum order depends on the machine).
    if step.norm not in ("l1", "l2", "max"):
        raise ExportError(f"Normalizer(norm={step.norm!r}) is not supported; use 'l1', 'l2' or 'max'", reason="invalid")
    return {"type": "Normalizer", "norm": step.norm}


@register("KBinsDiscretizer")
def _kbins_discretizer(step):
    # transform: bin = the number of inner edges (bin_edges_[j][1:-1]) <= x,
    # written as the bin or as a one-hot block of n_bins_[j] columns.
    encode = "ordinal" if step.encode == "ordinal" else "onehot"
    dtype = getattr(step, "dtype", None)
    if dtype not in (None, np.float64, np.float32):
        raise ExportError(
            f"KBinsDiscretizer(dtype={dtype!r}) is not supported; use None, np.float64 or np.float32",
            reason="invalid",
        )
    return {
        "type": "KBinsDiscretizer",
        "bin_edges": [_floats(e, f"KBinsDiscretizer.bin_edges_[{j}]") for j, e in enumerate(step.bin_edges_)],
        "encode": encode,
        "float32": dtype is np.float32,
    }


def _polynomial_terms(step):
    """sklearn's PolynomialFeatures.transform, column by column: [-1, -1]
    for the bias, [-1, j] for input column j, [k, j] for term k times input
    column j. Mirrors the loop in sklearn/preprocessing/_polynomial.py."""
    n = step.n_features_in_
    degree = step.degree
    min_degree, max_degree = degree if isinstance(degree, tuple) else (0, degree)
    terms = [[-1, -1]] if step.include_bias else []
    if max_degree >= 1:
        index = list(range(len(terms), len(terms) + n))
        terms += [[-1, j] for j in range(n)]
        index.append(len(terms))
        for _ in range(2, max_degree + 1):
            new_index = []
            end = index[-1]
            for f in range(n):
                start = index[f]
                new_index.append(len(terms))
                if step.interaction_only:
                    start += index[f + 1] - index[f]
                if end - start <= 0:
                    break
                terms += [[c, f] for c in range(start, end)]
            new_index.append(len(terms))
            index = new_index
    full = len(terms)
    n_out = step.n_output_features_
    if min_degree > 1:
        output = ([0] if step.include_bias else []) + list(range(full - n_out + (1 if step.include_bias else 0), full))
    else:
        output = list(range(full))
    return terms, output


@register("PolynomialFeatures")
def _polynomial_features(step):
    terms, output = _polynomial_terms(step)
    # The order must be sklearn's: check the terms' exponents against powers_.
    n = step.n_features_in_
    powers = []
    for k, j in terms:
        p = np.zeros(n, dtype=int) if k < 0 else powers[k].copy()
        if j >= 0:
            p[j] += 1
        powers.append(p)
    got = np.array([powers[o] for o in output]).reshape(len(output), n)
    if got.shape != step.powers_.shape or not np.array_equal(got, step.powers_):
        raise ExportError(
            f"PolynomialFeatures in scikit-learn {sklearn_version()} orders its terms in a way this exporter "
            "doesn't know; please report it", reason="unmatchable"
        )
    return {"type": "PolynomialFeatures", "terms": terms, "output": output}


@register("PowerTransformer")
def _power_transformer(step):
    # transform: scipy's Yeo-Johnson or Box-Cox with lambdas_, then the
    # internal StandardScaler when standardize=True.
    scaler = step._scaler if step.standardize else None
    _refuse_float32(step, np.asarray(step.lambdas_), "scipy then computes in float32 with float32 lambdas")
    return {
        "type": "PowerTransformer",
        "method": step.method,
        "lambdas": _floats(step.lambdas_, "PowerTransformer.lambdas_"),
        "mean": _optional_floats(None if scaler is None else scaler.mean_, "PowerTransformer mean"),
        "scale": _optional_floats(None if scaler is None else scaler.scale_, "PowerTransformer scale"),
    }


# Estimators that the runtime runs as a transformer (their transform) when
# they aren't the final step.
TRANSFORMING_ESTIMATORS = ("LinearDiscriminantAnalysis",)


SELECTORS = (
    "VarianceThreshold",
    "SelectKBest",
    "SelectPercentile",
    "SelectFpr",
    "SelectFdr",
    "SelectFwe",
    "GenericUnivariateSelect",
    "SelectFromModel",
    "RFE",
    "RFECV",
    "SequentialFeatureSelector",
)


def selector_support(step):
    """The input columns a fitted feature selector keeps, in order."""
    name = type(step).__name__
    support = [int(j) for j in step.get_support(indices=True)]
    if not support:
        raise ExportError(f"{name} keeps no columns; scikit-learn would output an empty array", reason="invalid")
    return support


@register(*SELECTORS)
def _feature_selector(step):
    # Every fitted selector is the list of columns it keeps. allow_nan is the
    # selector's tag: when it is set, sklearn doesn't check the input is
    # finite (VarianceThreshold, or SelectFromModel around a model that
    # takes NaN).
    from sklearn.utils import get_tags

    return {
        "type": type(step).__name__,
        "support": selector_support(step),
        "allow_nan": bool(get_tags(step).input_tags.allow_nan),
    }


@register("QuantileTransformer")
def _quantile_transformer(step):
    # quantiles_ is (n_quantiles, n_features): written per column.
    quantiles = np.asarray(step.quantiles_, dtype=np.float64)
    return {
        "type": "QuantileTransformer",
        "output_distribution": step.output_distribution,
        "references": _floats(step.references_, "QuantileTransformer.references_"),
        "quantiles": [_floats(quantiles[:, j], f"QuantileTransformer.quantiles_[:, {j}]") for j in range(quantiles.shape[1])],
    }


@register("SplineTransformer")
def _spline_transformer(step):
    # Each column's B-splines as scipy holds them: knots, degree and the
    # coefficients. For "constant" and "linear" extrapolation, scipy's values
    # (and slopes) at the ends, which transform extends past them.
    # transform's `degree += 1` (for degree <= 1, "linear") carries on to the
    # next columns: each column's range and extension follow it.
    flat = np.asarray(getattr(step, "_unique_knot_mask", np.zeros(len(step.bsplines_), dtype=bool)))
    splines = []
    degree = step.degree
    for j, spl in enumerate(step.bsplines_):
        doc = {
            "knots": _floats(spl.t, f"SplineTransformer.bsplines_[{j}].t"),
            "coef": [_floats(row, f"SplineTransformer.bsplines_[{j}].c") for row in np.asarray(spl.c)],
            "flat": bool(flat[j]),
        }
        if step.extrapolation in ("constant", "linear") and not flat[j]:
            doc["lo"], doc["hi"] = int(degree), int(len(spl.t) - degree - 1)
            xmin, xmax = spl.t[doc["lo"]], spl.t[doc["hi"]]
            doc["f_min"] = _floats(spl(xmin), "SplineTransformer f_min")
            doc["f_max"] = _floats(spl(xmax), "SplineTransformer f_max")
            if step.extrapolation == "linear":
                doc["fp_min"] = _floats(spl(xmin, nu=1), "SplineTransformer fp_min")
                doc["fp_max"] = _floats(spl(xmax, nu=1), "SplineTransformer fp_max")
                if degree <= 1:
                    degree += 1
                doc["extend"] = int(degree)
        splines.append(doc)
    return {
        "type": "SplineTransformer",
        "degree": int(step.degree),
        "n_splines": int(np.asarray(step.bsplines_[0].c).shape[1]),
        "extrapolation": step.extrapolation,
        "include_bias": bool(step.include_bias),
        "handle_missing": getattr(step, "handle_missing", "error"),
        "splines": splines,
    }


# The element-wise numpy functions a FunctionTransformer may use, by the
# name the file gives them (cpp/Preprocessing.cpp, unaryNames()).
NUMPY_FUNCTIONS = {
    np.exp: "exp", np.expm1: "expm1", np.exp2: "exp2", np.log: "log", np.log1p: "log1p", np.log2: "log2",
    np.log10: "log10", np.sqrt: "sqrt", np.cbrt: "cbrt", np.square: "square", np.abs: "abs",
    np.negative: "negative", np.sign: "sign", np.floor: "floor", np.ceil: "ceil", np.trunc: "trunc",
    np.rint: "rint", np.sinh: "sinh", np.cosh: "cosh", np.tanh: "tanh", np.sin: "sin", np.cos: "cos",
    np.tan: "tan", np.arcsinh: "arcsinh", np.arctan: "arctan",
    # 0.22. np.degrees and np.radians are rad2deg and deg2rad by other names.
    np.arcsin: "arcsin", np.arccos: "arccos", np.arccosh: "arccosh", np.arctanh: "arctanh",
    np.reciprocal: "reciprocal", np.positive: "positive", np.fabs: "fabs", np.deg2rad: "deg2rad",
    np.radians: "deg2rad", np.rad2deg: "rad2deg", np.degrees: "rad2deg",
}


def _scipy_functions():
    """scipy.special's expit and logit (0.22), when scipy is installed (it
    is, with scikit-learn)."""
    try:
        from scipy import special
    except ImportError:
        return {}
    return {special.expit: "expit", special.logit: "logit"}


def _numpy_function(fn, what):
    if fn is None:
        return None
    for f, name in (*NUMPY_FUNCTIONS.items(), *_scipy_functions().items()):
        if fn is f:
            return name
    raise ExportError(
        f"{what} {getattr(fn, '__name__', fn)!r} is Python code the runtime can't run; supported: None, an "
        "element-wise numpy function (" + ", ".join(f"np.{v}" for v in dict.fromkeys(NUMPY_FUNCTIONS.values()))
        + ") or scipy.special.expit or logit", reason="python_code"
    )


@register("FunctionTransformer")
def _function_transformer(step):
    # Only identity FunctionTransformers are dropped before this (is_identity).
    if step.kw_args or step.inv_kw_args:
        raise ExportError("FunctionTransformer with kw_args or inv_kw_args isn't supported", reason="python_code")
    return {
        "type": "FunctionTransformer",
        "func": _numpy_function(step.func, "FunctionTransformer func"),
        "inverse_func": _numpy_function(step.inverse_func, "FunctionTransformer inverse_func"),
    }
