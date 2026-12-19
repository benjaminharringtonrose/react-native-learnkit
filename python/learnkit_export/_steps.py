"""Registry of step exporters, keyed by scikit-learn class name.

Each exporter takes the fitted step and returns the JSON object that the C++
runtime reads for it: {"type": <class name>, ...fitted parameters}. The
parameters of each step are specified in docs/model-format.md.

The C++ side keeps its own registry (stepKinds() / supportedSteps() in
cpp/Model.cpp); the two must list the same names.
"""

import copy
import math
import numbers
import re
import unicodedata
import warnings

import numpy as np
import scipy.sparse as sp

from ._format import UNICODE_VERSIONS
from .errors import ExportError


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


# ---------------------------------------------------------------------------
# Input kinds: what each input column of a step holds. The first step that
# reads a column decides the type of the input feature ("number",
# "category", or "unused" for a column a ColumnTransformer drops).
# ---------------------------------------------------------------------------


def dict_keys(step):
    """A fitted DictVectorizer's keys, as the model's input features: (keys,
    kinds, categories, columns), with columns (key index, string or None)
    per output column. A feature name holding the separator is a key's
    string ("key=value", split at the first separator); any other is a key's
    number. scikit-learn writes both the same way, so a key that holds the
    separator can't be told apart and is refused where it shows."""
    sep = step.separator
    if not isinstance(sep, str) or not sep:
        raise ExportError("DictVectorizer.separator must be a non-empty string")
    if np.dtype(step.dtype) != np.float64:
        raise ExportError(
            f"DictVectorizer(dtype={np.dtype(step.dtype).name}) is not supported: the runtime writes float64 (use the "
            "default dtype)"
        )
    by_column = sorted(step.vocabulary_.items(), key=lambda kv: kv[1])
    if [c for _, c in by_column] != list(range(len(by_column))):
        raise ExportError("DictVectorizer.vocabulary_ doesn't number its columns 0 to n - 1")
    keys, kinds, categories, columns, index = [], [], [], [], {}
    for name, _ in by_column:
        if not isinstance(name, str):
            raise ExportError(f"DictVectorizer key {name!r} is not a string; the runtime's rows are keyed by strings")
        key, value = (name.split(sep, 1) + [None])[:2] if sep in name else (name, None)
        kind = "number" if value is None else "category"
        if key not in index:
            index[key] = len(keys)
            keys.append(key)
            kinds.append(kind)
            categories.append([])
        k = index[key]
        if kinds[k] != kind:
            raise ExportError(
                f"DictVectorizer key {key!r} held numbers and strings in fitting; the runtime takes one type per key "
                f"(or the key holds the separator {sep!r})"
            )
        if value is not None:
            categories[k].append(value)
        columns.append((k, value))
    return keys, kinds, categories, columns


@register("DictVectorizer")
def _dict_vectorizer(step):
    _, _, _, columns = dict_keys(step)
    return {
        "type": "DictVectorizer",
        "separator": step.separator,
        "columns": [{"feature": k, "value": value} for k, value in columns],
        # A sparse matrix: the scalers after it then multiply by 1 / scale_.
        "sparse": bool(step.sparse),
    }


def input_kinds(step, after=()):
    """The kinds of `step`'s input columns, or None to read them all as numbers.
    `after` is the steps that follow it, which decide what a column a
    ColumnTransformer passes through holds."""
    name = type(step).__name__
    if name in VECTORIZERS:
        return ["text"]
    if name == "FeatureHasher":
        return ["hashed"]
    if name == "DictVectorizer":
        return dict_keys(step)[1]
    if name in ("CatBoostClassifier", "CatBoostRegressor"):
        # A categorical feature is a string in the app: CatBoost hashes its
        # text (a whole number as its digits).
        categorical = set(catboost_categorical(step))
        if not categorical:
            return None
        return ["category" if j in categorical else "number" for j in range(len(step.feature_names_))]
    if name in ("OneHotEncoder", "OrdinalEncoder", "TargetEncoder"):
        return [_column_kind(c, f"{name}.categories_[{j}]") for j, c in enumerate(step.categories_)]
    if name == "SimpleImputer":
        stats = np.asarray(step.statistics_)
        if stats.dtype != object:
            return None
        return [_column_kind([v], f"SimpleImputer.statistics_[{j}]") for j, v in enumerate(stats)]
    if name in SELECTORS:
        # A leading selector's dropped columns are left out of the file, so
        # an app needn't supply them.
        kinds = ["unused"] * step.n_features_in_
        for c in selector_support(step):
            kinds[c] = "number"
        return kinds
    if name in ENSEMBLES:
        # Every member reads every column; a column is a category if any
        # member's first step reads it as one.
        if not hasattr(step, "n_features_in_"):
            return None  # members that don't record it (IsotonicRegression): the export says so
        kinds = ["number"] * step.n_features_in_
        for _, member in ensemble_members(step):
            steps = flatten(member)
            inner = input_kinds(steps[0]) if steps else None
            for j, k in enumerate(inner or []):
                if k == "category":
                    kinds[j] = "category"
        return kinds
    if name == "FeatureUnion":
        # Every branch reads every column; a column is a category or text
        # if a branch's first step reads it so, and must not be read as
        # another kind by another. A column a branch leaves unused (its
        # ColumnTransformer drops it) says nothing.
        branches = [(b, input_kinds(s[0], s[1:]) if s else None) for b, s in _feature_union_branches(step)]
        if any(inner == ["text"] for _, inner in branches):
            # Text vectorizers (scikit-learn gives this union no
            # n_features_in_): every branch reads the one text column.
            for branch, inner in branches:
                if inner != ["text"]:
                    raise ExportError(
                        f"FeatureUnion: {branch!r} doesn't read text, but other transformers do; the runtime "
                        "takes one type per column"
                    )
            return ["text"]
        read = [None] * step.n_features_in_
        for branch, inner in branches:
            for c in range(step.n_features_in_):
                if inner is not None and inner[c] == "unused":
                    continue
                kind = inner[c] if inner is not None else "number"
                if read[c] is not None and read[c][0] != kind:
                    raise ExportError(
                        f"FeatureUnion: column {c} is read as {read[c][0]} by {read[c][1]!r} and as {kind} by "
                        f"{branch!r}; the runtime takes one type per column"
                    )
                read[c] = (kind, branch)
        return [r[0] if r else "number" for r in read]
    if name == "ColumnTransformer":
        # Each column as its branches read it: one that passes it through
        # gives it the kind the next step reads its output column as. Two
        # branches that read one column as different kinds can't both run.
        after = list(after)
        downstream = input_kinds(after[0], after[1:]) if after else None
        read = [None] * step.n_features_in_  # (kind, branch) per column, None where no branch says
        used = [False] * step.n_features_in_
        for branch, steps, columns in _column_transformer_branches(step):
            inner = input_kinds(steps[0], steps[1:]) if steps else None
            start = step.output_indices_[branch].start
            for k, c in enumerate(columns):
                used[c] = True
                if steps:
                    # A selector inside a branch still needs every branch column.
                    kind = inner[k] if inner and inner[k] != "unused" else "number"
                elif downstream and start + k < len(downstream) and downstream[start + k] in ("category", "text"):
                    kind = downstream[start + k]
                else:
                    continue  # passed through to numbers, or to a step that reads anything
                if read[c] is not None and read[c][0] != kind:
                    column = step.feature_names_in_[c] if hasattr(step, "feature_names_in_") else f"x{c}"
                    raise ExportError(
                        f"ColumnTransformer: column {str(column)!r} is read as {read[c][0]} by {read[c][1]!r} and "
                        f"as {kind} by {branch!r}; the runtime takes one type per column"
                    )
                read[c] = (kind, branch)
        # build_document leaves the unused columns out.
        return [("unused" if not used[c] else read[c][0] if read[c] else "number") for c in range(len(read))]
    pre = getattr(step, "_preprocessor", None)
    if pre is not None:
        return input_kinds(pre)
    return None


def input_categories(steps):
    """The category strings each input column of a chain of `steps` is known
    to take (an encoder's categories_, seen through the steps before it), or
    None per column where there are none. None for the whole chain when no
    encoder reads its columns. The file lists them so an app can offer them,
    as in a picker; the runtime doesn't need them."""
    if not steps:
        return None
    first, rest = steps[0], steps[1:]
    if type(first).__name__ == "DictVectorizer":
        return [cats or None for cats in dict_keys(first)[2]]
    name = type(first).__name__
    if name in ("OneHotEncoder", "OrdinalEncoder", "TargetEncoder"):
        out = []
        for j, cats in enumerate(first.categories_):
            values = [_category_value(c, f"{name}.categories_[{j}]") for c in cats]
            strings = [v for v in values if isinstance(v, str)]
            out.append(strings or None)
        return out
    if name == "SimpleImputer":
        later = input_categories(rest)
        if later is None:
            return None
        # Columns whose statistic is NaN are dropped unless keep_empty_features.
        keep = bool(getattr(first, "keep_empty_features", False))
        out, k = [], 0
        for v in np.asarray(first.statistics_, dtype=object):
            if keep or not _is_nan(v):
                out.append(later[k] if k < len(later) else None)
                k += 1
            else:
                out.append(None)
        return out
    if name in ENSEMBLES:
        out = [None] * first.n_features_in_
        for _, member in ensemble_members(first):
            inner = input_categories(flatten(member))
            for j, cats in enumerate(inner or []):
                if cats and out[j] is None:
                    out[j] = cats
        return out if any(out) else None
    if name == "FeatureUnion":
        if not hasattr(first, "n_features_in_"):
            return None  # text: no categories
        out = [None] * first.n_features_in_
        for _, branch in _feature_union_branches(first):
            for c, cats in enumerate(input_categories(branch) or []):
                if cats and out[c] is None:
                    out[c] = cats
        return out if any(out) else None
    if name == "ColumnTransformer":
        out = [None] * first.n_features_in_
        for _, branch, columns in _column_transformer_branches(first):
            inner = input_categories(branch)
            if inner:
                for k, c in enumerate(columns):
                    out[c] = inner[k]
        return out if any(out) else None
    pre = getattr(first, "_preprocessor", None)
    if pre is not None:
        return input_categories([pre])
    return None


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
        raise ExportError(f"Normalizer(norm={step.norm!r}) is not supported; use 'l1', 'l2' or 'max'")
    return {"type": "Normalizer", "norm": step.norm}


@register("KBinsDiscretizer")
def _kbins_discretizer(step):
    # transform: bin = the number of inner edges (bin_edges_[j][1:-1]) <= x,
    # written as the bin or as a one-hot block of n_bins_[j] columns.
    encode = "ordinal" if step.encode == "ordinal" else "onehot"
    dtype = getattr(step, "dtype", None)
    if dtype not in (None, np.float64, np.float32):
        raise ExportError(f"KBinsDiscretizer(dtype={dtype!r}) is not supported; use None, np.float64 or np.float32")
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
            "doesn't know; please report it"
        )
    return {"type": "PolynomialFeatures", "terms": terms, "output": output}


@register("PowerTransformer")
def _power_transformer(step):
    # transform: scipy's Yeo-Johnson or Box-Cox with lambdas_, then the
    # internal StandardScaler when standardize=True.
    scaler = step._scaler if step.standardize else None
    _float64_coef(step, np.asarray(step.lambdas_))  # scipy computes in float32 with float32 lambdas
    return {
        "type": "PowerTransformer",
        "method": step.method,
        "lambdas": _floats(step.lambdas_, "PowerTransformer.lambdas_"),
        "mean": _optional_floats(None if scaler is None else scaler.mean_, "PowerTransformer mean"),
        "scale": _optional_floats(None if scaler is None else scaler.scale_, "PowerTransformer scale"),
    }


def _components(step, name):
    comps = np.asarray(step.components_)
    if comps.dtype != np.float64:
        raise ExportError(
            f"{name} was fitted on {comps.dtype} data; scikit-learn then projects in {comps.dtype}, which the runtime "
            "doesn't repeat. Fit it on float64 data"
        )
    return [_floats(row, f"{name}.components_") for row in comps]


@register("PCA", "IncrementalPCA")
def _pca(step):
    # transform: x @ components_.T - mean_ @ components_.T, then / scale when
    # whiten. The offset is the product sklearn subtracts on every call.
    name = type(step).__name__
    comps = np.asarray(step.components_)
    offset = np.reshape(step.mean_, (1, -1)) @ comps.T
    scale = None
    if step.whiten:
        scale = np.sqrt(step.explained_variance_)
        scale[scale < np.finfo(scale.dtype).eps] = np.finfo(scale.dtype).eps
    return {
        "type": name,
        "components": _components(step, name),
        "offset": _floats(offset[0], f"{name} offset"),
        "scale": _optional_floats(scale, f"{name} scale"),
        # For inverse_transform (0.11): X @ components_ + mean_, the components
        # times sqrt(explained_variance_) first when whiten. Runtimes before
        # 0.11 ignore the fields.
        "mean": _floats(step.mean_, f"{name}.mean_"),
        "inverse_scale": _optional_floats(np.sqrt(step.explained_variance_) if step.whiten else None,
                                          f"{name} sqrt(explained_variance_)"),
    }


@register("TruncatedSVD")
def _truncated_svd(step):
    # transform: x @ components_.T
    return {"type": "TruncatedSVD", "components": _components(step, "TruncatedSVD")}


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


def _projection(name, maps, mean=None, scale=None, inverse=None):
    """The projection fields (docs/model-format.md, "Projections"): x - mean,
    / scale, then each (weights, offset) map in turn, weights one row per
    output; `inverse` the maps back, after which the runtime multiplies by
    scale and adds mean."""

    def write(ms):
        return [{"weights": _matrix(w, f"{name} weights", name),
                 "offset": _optional_floats(o, f"{name} offset")} for w, o in ms]

    doc = {
        "mean": _optional_floats(mean, f"{name} mean"),
        "scale": _optional_floats(scale, f"{name} scale"),
        "maps": write(maps),
    }
    if inverse is not None:
        doc["inverse"] = {"maps": write(inverse)}
    return doc


@register("FastICA")
def _fast_ica(step):
    # transform: (X - mean_) @ components_.T (mean only when whitened);
    # inverse_transform: X @ mixing_.T (+ mean_).
    mean = step.mean_ if step.whiten else None
    return {"type": "FastICA", **_projection("FastICA", [(step.components_, None)], mean=mean,
                                               inverse=[(step.mixing_, None)])}


@register("FactorAnalysis")
def _factor_analysis(step):
    # transform: ((X - mean_) @ Wpsi.T) @ cov_z, with Wpsi and cov_z as
    # FactorAnalysis.transform computes them on every call.
    from scipy import linalg

    comps = np.asarray(step.components_)
    _matrix(comps, "FactorAnalysis.components_", "FactorAnalysis")
    Wpsi = comps / step.noise_variance_
    cov_z = linalg.inv(np.eye(len(comps)) + np.dot(Wpsi, comps.T))
    return {"type": "FactorAnalysis", **_projection("FactorAnalysis", [(Wpsi, None), (cov_z.T, None)],
                                                      mean=step.mean_)}


@register("GaussianRandomProjection", "SparseRandomProjection")
def _random_projection(step):
    # transform: X @ components_.T; inverse_transform: X @ inverse_components_.T,
    # computed as scikit-learn does when it wasn't kept.
    name = type(step).__name__
    inverse = getattr(step, "inverse_components_", None)
    if inverse is None:
        inverse = step._compute_inverse_components()
    return {"type": name, **_projection(name, [(step.components_, None)], inverse=[(inverse, None)])}


@register("NeighborhoodComponentsAnalysis")
def _nca(step):
    # transform: X @ components_.T
    return {"type": "NeighborhoodComponentsAnalysis",
            **_projection("NeighborhoodComponentsAnalysis", [(step.components_, None)])}


@register("PLSSVD")
def _pls_svd(step):
    # transform: ((X - _x_mean) / _x_std) @ x_weights_
    return {"type": "PLSSVD", **_projection("PLSSVD", [(np.asarray(step.x_weights_).T, None)],
                                              mean=step._x_mean, scale=step._x_std)}


@register("PLSRegression", "PLSCanonical", "CCA")
def _pls(step):
    # predict: (X - _x_mean) @ coef_.T + intercept_; transform:
    # ((X - _x_mean) / _x_std) @ x_rotations_. (A PLS model can't come
    # before another step: its fit_transform returns x and y scores.)
    name = type(step).__name__
    coef = np.atleast_2d(step.coef_)
    return {
        "type": name,
        "predict": _projection(name, [(coef, np.broadcast_to(step.intercept_, (coef.shape[0],)))],
                               mean=step._x_mean),
        "transform": _projection(name, [(np.asarray(step.x_rotations_).T, None)], mean=step._x_mean,
                                 scale=step._x_std),
    }


@register("LinearDiscriminantAnalysis")
def _lda(step):
    # decision_function: X @ coef_.T + intercept_; predict_proba: expit for
    # two classes ([1 - p, p]), softmax for more; transform: (X - xbar_) @
    # scalings_ ("svd") or X @ scalings_ ("eigen"), its first
    # _max_components columns; "lsqr" has none.
    doc = _classifier(step, "logistic" if len(step.classes_) == 2 else "softmax")
    doc["transform"] = None
    if step.solver in ("svd", "eigen"):
        scalings = np.asarray(step.scalings_)[:, : step._max_components]
        mean = step.xbar_ if step.solver == "svd" else None
        doc["transform"] = _projection("LinearDiscriminantAnalysis", [(scalings.T, None)], mean=mean)
    return doc


@register("BernoulliRBM")
def _bernoulli_rbm(step):
    # transform: expit(X @ components_.T + intercept_hidden_)
    doc = _projection("BernoulliRBM", [(step.components_, step.intercept_hidden_)])
    return {"type": "BernoulliRBM", **doc, "activation": "logistic"}


KERNELS = ("linear", "poly", "rbf", "sigmoid", "cosine", "laplacian")


def _kernel(name, kernel, gamma, degree, coef0, points):
    if not isinstance(kernel, str) or kernel not in KERNELS:
        raise ExportError(
            f"{name}(kernel={kernel!r}) is not supported; use one of {', '.join(KERNELS)} (callable and precomputed "
            "kernels can't be written to a file)"
        )
    if sp.issparse(points):
        raise ExportError(f"{name} was fitted on sparse data; the runtime takes dense rows")
    return {
        "kernel": kernel,
        "gamma": _float(gamma, f"{name} gamma"),
        "degree": _float(degree, f"{name} degree"),
        "coef0": _float(coef0, f"{name} coef0"),
        "points": _matrix(points, f"{name} points", name),
    }


@register("KernelPCA")
def _kernel_pca(step):
    # transform: K = kernel(X, X_fit_), centred by KernelCenterer (K -
    # K_fit_rows_ - mean(K) + K_fit_all_), @ eigenvectors_ / sqrt(eigenvalues_)
    # (0 where an eigenvalue is 0). inverse_transform, when fitted:
    # kernel(X, X_transformed_fit_) @ dual_coef_.
    params = (step.kernel, step.gamma_, step.degree, step.coef0)
    non_zeros = np.flatnonzero(step.eigenvalues_)
    scaled = np.zeros_like(step.eigenvectors_)
    scaled[:, non_zeros] = step.eigenvectors_[:, non_zeros] / np.sqrt(step.eigenvalues_[non_zeros])
    doc = {
        "type": "KernelPCA",
        **_kernel("KernelPCA", *params, step.X_fit_),
        "center": {
            "fit_rows": _floats(step._centerer.K_fit_rows_, "KernelPCA K_fit_rows_"),
            "fit_all": _float(step._centerer.K_fit_all_, "KernelPCA K_fit_all_"),
        },
        "maps": [{"weights": _matrix(scaled.T, "KernelPCA eigenvectors_", "KernelPCA"), "offset": None}],
        "inverse": None,
    }
    if step.fit_inverse_transform:
        doc["inverse"] = {
            **_kernel("KernelPCA", *params, step.X_transformed_fit_),
            "maps": [{"weights": _matrix(np.asarray(step.dual_coef_).T, "KernelPCA.dual_coef_", "KernelPCA"),
                      "offset": None}],
        }
    return doc


@register("SparsePCA", "MiniBatchSparsePCA")
def _sparse_pca(step):
    # transform: ridge_regression(components_.T, (X - mean_).T, ridge_alpha,
    # solver="cholesky"), the same linear map for every row:
    # (C C^T + ridge_alpha I)^-1 C (X - mean_). inverse_transform:
    # X @ components_ + mean_.
    name = type(step).__name__
    C = np.asarray(step.components_, dtype=np.float64)
    if np.asarray(step.components_).dtype != np.float64:
        _matrix(step.components_, f"{name}.components_", name)  # refuses float32
    A = C @ C.T
    A.flat[:: len(A) + 1] += step.ridge_alpha
    weights = np.linalg.solve(A, C)
    return {"type": name, **_projection(name, [(weights, None)], mean=step.mean_,
                                          inverse=[(C.T, None)])}


def _nmf_regularization(step):
    # _compute_regularization's terms for W (n_features of them).
    n = step.n_features_in_
    return n * step.alpha_W * step.l1_ratio, n * step.alpha_W * (1.0 - step.l1_ratio)


@register("NMF", "MiniBatchNMF")
def _nmf(step):
    # transform: W for each row with H = components_ fixed, by the step's
    # solver from its start (zeros for cd; sqrt(mean(x) / k) for mu), up to
    # its iteration limit and stopping rule. inverse_transform: W @ H.
    from sklearn.decomposition._nmf import _beta_loss_to_float

    name = type(step).__name__
    l1, l2 = _nmf_regularization(step)
    doc = {
        "type": name,
        "components": _matrix(step.components_, f"{name}.components_", name),
        "beta_loss": _float(_beta_loss_to_float(step.beta_loss), f"{name}.beta_loss"),
        "tol": _float(step.tol, f"{name}.tol"),
        "max_iter": int(step._transform_max_iter if name == "MiniBatchNMF" else step.max_iter),
        "l1_reg": _float(l1, f"{name} l1 regularization"),
        "l2_reg": _float(l2, f"{name} l2 regularization"),
    }
    if name == "NMF":
        doc["solver"] = step.solver
        if step.solver == "cd" and step.shuffle:
            if not isinstance(step.random_state, numbers.Integral):
                raise ExportError(
                    "NMF(solver='cd', shuffle=True) needs an integer random_state: its transform takes the "
                    "components in an order drawn from it"
                )
            rng = np.random.RandomState(step.random_state)
            k = len(step.components_)
            doc["permutations"] = [[int(c) for c in rng.permutation(k)] for _ in range(step.max_iter)]
    return doc


@register("SparseCoder", "DictionaryLearning", "MiniBatchDictionaryLearning")
def _sparse_coder(step):
    # transform: sparse_encode(X, dictionary, transform_algorithm, ...) per
    # row; split_sign puts the positive and negative parts side by side.
    name = type(step).__name__
    dictionary = step.dictionary if name == "SparseCoder" else step.components_
    k, n_features = np.shape(dictionary)
    algorithm = step.transform_algorithm
    if algorithm == "lasso_cd":
        raise ExportError(
            f"{name}(transform_algorithm='lasso_cd') is not supported: its coordinate descent stops early on a "
            "duality gap, by rules that differ between scikit-learn versions, so its codes can't be matched. Use "
            "'lasso_lars', which finds the same lasso solution exactly"
        )
    alpha = step.transform_alpha
    if alpha is None and hasattr(step, "alpha"):
        alpha = step.alpha
    doc = {
        "type": name,
        "dictionary": _matrix(dictionary, f"{name} dictionary", name),
        "algorithm": algorithm,
        "positive": bool(step.positive_code),
        "split_sign": bool(step.split_sign),
    }
    if algorithm in ("lars", "omp"):
        n = step.transform_n_nonzero_coefs
        if n is None:
            n = min(max(n_features / 10, 1), k)
        n = int(n)
        if not 1 <= n <= k:
            raise ExportError(f"{name}(transform_n_nonzero_coefs={n}) must be from 1 to its {k} atoms")
        doc["n_nonzero_coefs"] = n
    else:
        doc["alpha"] = _float(1.0 if alpha is None else alpha, f"{name}.transform_alpha")
    if algorithm == "lasso_lars":
        doc["max_iter"] = int(step.transform_max_iter)
    return doc


@register("LatentDirichletAllocation")
def _latent_dirichlet_allocation(step):
    # transform: the E-step for each document from ones (random_init=False),
    # up to max_doc_update_iter or a mean change below mean_change_tol, then
    # normalized to sum to 1.
    return {
        "type": "LatentDirichletAllocation",
        "exp_dirichlet_component": _matrix(step.exp_dirichlet_component_,
                                           "LatentDirichletAllocation.exp_dirichlet_component_",
                                           "LatentDirichletAllocation"),
        "doc_topic_prior": _float(step.doc_topic_prior_, "LatentDirichletAllocation.doc_topic_prior_"),
        "max_doc_update_iter": int(step.max_doc_update_iter),
        "mean_change_tol": _float(step.mean_change_tol, "LatentDirichletAllocation.mean_change_tol"),
    }


@register("Nystroem")
def _nystroem(step):
    # transform: kernel(X, components_) @ normalization_.T, with
    # pairwise_kernels' defaults for the parameters left as None.
    if step.kernel_params:
        raise ExportError("Nystroem(kernel_params=...) is not supported; pass gamma, degree and coef0")
    gamma = 1.0 / step.n_features_in_ if step.gamma is None else step.gamma
    degree = 3 if step.degree is None else step.degree
    coef0 = 1 if step.coef0 is None else step.coef0
    return {
        "type": "Nystroem",
        **_kernel("Nystroem", step.kernel, gamma, degree, coef0, step.components_),
        "maps": [{"weights": _matrix(step.normalization_, "Nystroem.normalization_", "Nystroem"), "offset": None}],
    }


@register("RBFSampler", "SkewedChi2Sampler")
def _sampler(step):
    # RBFSampler: cos(X @ random_weights_ + random_offset_) * (2 / n) ** 0.5;
    # SkewedChi2Sampler: X + skewedness, log, then the same with
    # sqrt(2) / sqrt(n).
    name = type(step).__name__
    if name == "RBFSampler":
        factor, skew = (2.0 / step.n_components) ** 0.5, None
    else:
        factor, skew = float(np.sqrt(2.0) / np.sqrt(step.n_components)), _float(step.skewedness, f"{name}.skewedness")
    return {
        "type": name,
        "weights": _matrix(np.asarray(step.random_weights_).T, f"{name}.random_weights_", name),
        "offset": _floats(step.random_offset_, f"{name}.random_offset_"),
        "factor": factor,
        "skewedness": skew,
    }


@register("AdditiveChi2Sampler")
def _additive_chi2_sampler(step):
    interval = step.sample_interval
    if interval is None:
        defaults = {1: 0.8, 2: 0.5, 3: 0.4}
        if step.sample_steps not in defaults:
            raise ExportError("AdditiveChi2Sampler needs sample_interval when sample_steps isn't 1, 2 or 3")
        interval = defaults[step.sample_steps]
    return {"type": "AdditiveChi2Sampler", "sample_steps": int(step.sample_steps),
            "sample_interval": _float(interval, "AdditiveChi2Sampler sample_interval")}


@register("PolynomialCountSketch")
def _polynomial_count_sketch(step):
    return {
        "type": "PolynomialCountSketch",
        "gamma": _float(step.gamma, "PolynomialCountSketch.gamma"),
        "coef0": _float(step.coef0, "PolynomialCountSketch.coef0"),
        "n_components": int(step.n_components),
        "index_hash": np.asarray(step.indexHash_).astype(int).tolist(),
        "bit_hash": np.asarray(step.bitHash_).astype(int).tolist(),
    }


@register("FeatureAgglomeration")
def _feature_agglomeration(step):
    # transform: each cluster's columns pooled (np.mean as np.bincount sums
    # them); inverse_transform: X[..., inverse].
    pooling = {np.mean: "mean", np.max: "max", np.amax: "max", np.min: "min", np.amin: "min",
               np.median: "median"}.get(step.pooling_func)
    if pooling is None:
        raise ExportError(
            f"FeatureAgglomeration(pooling_func={getattr(step.pooling_func, '__name__', step.pooling_func)!r}) is "
            "not supported; use np.mean, np.max, np.min or np.median"
        )
    labels = np.asarray(step.labels_)
    unique, inverse = np.unique(labels, return_inverse=True)
    if not np.array_equal(unique, np.arange(len(unique))):
        raise ExportError("FeatureAgglomeration.labels_ must number the clusters 0 to n - 1")
    return {"type": "FeatureAgglomeration", "labels": inverse.astype(int).tolist(), "pooling": pooling}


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


def with_final_estimator(steps):
    """A model's steps, with an RFE or RFECV that ends them followed by its
    fitted estimator_: its predict (and the other methods) is estimator_'s on
    the columns it keeps."""
    if steps and type(steps[-1]).__name__ in ("RFE", "RFECV"):
        return list(steps) + flatten(steps[-1].estimator_)
    return list(steps)


def selector_support(step):
    """The input columns a fitted feature selector keeps, in order."""
    name = type(step).__name__
    support = [int(j) for j in step.get_support(indices=True)]
    if not support:
        raise ExportError(f"{name} keeps no columns; scikit-learn would output an empty array")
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


# ---------------------------------------------------------------------------
# SimpleImputer
# ---------------------------------------------------------------------------


def _is_nan(value):
    try:
        return value is not None and math.isnan(value)
    except TypeError:
        return False


def _missing_values(missing, owner):
    """An imputer's missing_values as the file holds it: null for NaN (or
    None in an object column), a number or a string."""
    if missing is None or _is_nan(missing):
        return None
    if isinstance(missing, str):
        return missing
    if isinstance(missing, (numbers.Real, np.number)) and not isinstance(missing, (bool, np.bool_)):
        return _float(missing, f"{owner}.missing_values")
    raise ExportError(f"{owner} missing_values={missing!r} isn't supported: use NaN, a number or a string")


@register("KNNImputer")
def _knn_imputer(step):
    if step.metric != "nan_euclidean":
        raise ExportError("KNNImputer with a custom metric is Python code the runtime can't run: use 'nan_euclidean'")
    if step.weights not in ("uniform", "distance"):
        raise ExportError("KNNImputer with a weights function is Python code the runtime can't run")
    if isinstance(step.missing_values, str):
        raise ExportError("KNNImputer on string columns isn't supported")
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
        raise ExportError("IterativeImputer(sample_posterior=True) draws at random, which no file can repeat")
    if isinstance(step.missing_values, str):
        raise ExportError("IterativeImputer on string columns isn't supported")
    empty = np.asarray(step._is_empty_feature)
    keep = bool(step.keep_empty_features)
    work = int(empty.size if keep else (~empty).sum())
    initial = _simple_imputer(step.initial_imputer_)
    stats = initial["statistics"]
    width = len(stats) if initial["keep_empty_features"] else sum(v is not None for v in stats)
    if width != work:
        raise ExportError(
            f"IterativeImputer(initial_strategy={step.initial_strategy!r}) keeps {width} columns in its initial "
            f"imputation but {work} after it: scikit-learn can't run it either"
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
    if isinstance(step.missing_values, str):
        raise ExportError(
            "MissingIndicator on string columns isn't supported: use SimpleImputer(add_indicator=True), which flags "
            "them too"
        )
    features = [int(i) for i in step.features_]
    if not features:
        raise ExportError("MissingIndicator found no missing values in training, so it outputs no columns")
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


def _coef_matrix(step):
    coef = step.coef_.toarray() if sp.issparse(step.coef_) else np.asarray(step.coef_)
    return np.atleast_2d(_float64_coef(step, coef))


def _per_target(step, targets, export_one):
    """A model that predicts several targets on its own, written as a
    MultiOutputRegressor of one single-target copy per target: each target's
    arithmetic is independent, so the outputs are the same."""
    return {
        "type": "MultiOutputRegressor",
        "estimators": [{"name": str(t), "steps": [export_one(step, t)]} for t in range(targets)],
    }


def _per_output(step, outputs, export_one):
    """A classifier fitted on several class columns, written as a
    MultiOutputClassifier of one single-output copy per output: each output's
    arithmetic is independent (the same leaves or neighbours, that output's
    classes), so the outputs are the same."""
    # "native" (0.20): scikit-learn scores the model with accuracy_score,
    # not a MultiOutputClassifier's own score.
    return {
        "type": "MultiOutputClassifier",
        "estimators": [{"name": str(k), "steps": [export_one(step, k)]} for k in range(outputs)],
        "native": True,
    }


@register("MultiOutputClassifier")
def _multi_output_classifier(step):
    members = []
    for k, est in enumerate(step.estimators_):
        classes = np.asarray(_unfrozen(est).classes_)
        members.append(_nested_pipeline("MultiOutputClassifier", str(k), est, "classification", len(classes),
                                        labels=classes))
    return {"type": "MultiOutputClassifier", "estimators": members}


def _chain(step, classifier):
    """ClassifierChain / RegressorChain: the estimators in chain order, each
    reading the input and the earlier ones' values (sklearn's
    _BaseChain._get_predictions)."""
    name = type(step).__name__
    order = [int(i) for i in step.order_]
    members = []
    for i, est in enumerate(step.estimators_):
        if classifier:
            classes = np.asarray(_unfrozen(est).classes_)
            members.append(_nested_pipeline(name, str(i), est, "classification", len(classes), labels=classes))
        else:
            members.append(_nested_pipeline(name, str(i), est, "regression"))
    doc = {"type": name, "order": order, "estimators": members}
    if classifier:
        doc["chain_method"] = getattr(step, "chain_method_", "predict")
        values = [None] * len(order)
        for i, est in enumerate(step.estimators_):  # numbers: scikit-learn fits a chain on a numeric Y
            values[order[i]] = _floats(_unfrozen(est).classes_, f"{name}.classes_[{order[i]}]")
        doc["values"] = values
    return doc


@register("ClassifierChain")
def _classifier_chain(step):
    return _chain(step, True)


@register("RegressorChain")
def _regressor_chain(step):
    return _chain(step, False)


# Regressors whose predict is X @ coef_ + intercept_ (sklearn's LinearModel),
# fitted by different solvers. PassiveAggressiveRegressor left scikit-learn in
# 1.10.
LINEAR_REGRESSORS = (
    "LinearRegression", "Ridge", "Lasso", "ElasticNet", "SGDRegressor",
    "RidgeCV", "LassoCV", "ElasticNetCV", "Lars", "LarsCV", "LassoLars", "LassoLarsCV", "LassoLarsIC",
    "OrthogonalMatchingPursuit", "OrthogonalMatchingPursuitCV", "HuberRegressor", "QuantileRegressor",
    "TheilSenRegressor", "ARDRegression", "BayesianRidge", "LinearSVR", "PassiveAggressiveRegressor",
    "MultiTaskLasso", "MultiTaskElasticNet", "MultiTaskLassoCV", "MultiTaskElasticNetCV",
)
# The GLMs: predict is the link's inverse of X @ coef_ + intercept_.
GLMS = ("PoissonRegressor", "GammaRegressor", "TweedieRegressor")


def _glm_link(step):
    """The link a GLM's predict inverts, from its parameters as
    TweedieRegressor._get_loss reads them: Poisson and Gamma always log,
    Tweedie identity for power <= 0 and log above, unless `link` says."""
    if type(step).__name__ != "TweedieRegressor":
        return "log"
    if step.link == "auto":
        return "identity" if step.power <= 0 else "log"
    if step.link not in ("identity", "log"):
        raise ExportError(f"TweedieRegressor link={step.link!r} isn't supported (identity or log)")
    return step.link


@register(*LINEAR_REGRESSORS, *GLMS)
def _linear_regressor(step, target=None):
    name = type(step).__name__
    coef = _float64_coef(step, step.coef_.toarray() if sp.issparse(step.coef_) else np.asarray(step.coef_))
    intercept = np.asarray(step.intercept_, dtype=np.float64)
    if coef.ndim == 2 and coef.shape[0] == 1:
        coef = coef[0]
    if coef.ndim == 2:
        if target is None:
            return _per_target(step, coef.shape[0], _linear_regressor)
        coef = coef[target]
        intercept = np.broadcast_to(intercept, (len(step.coef_),))[target]
    doc = {
        "type": name,
        "coef": _floats(coef, f"{name}.coef_"),
        "intercept": _float(intercept.reshape(-1)[0] if intercept.ndim else intercept, f"{name}.intercept_"),
    }
    if name in GLMS:
        doc["link"] = _glm_link(step)
        # The Tweedie power of its deviance, for score's D^2 (0.20).
        doc["power"] = {"PoissonRegressor": 1.0, "GammaRegressor": 2.0}.get(name, float(getattr(step, "power", 0.0)))
    if name in ("BayesianRidge", "ARDRegression") and coef.ndim == 1:
        doc["std"] = _bayesian_std(step)
    return doc


def _bayesian_std(step):
    """predict(return_std=True)'s variance: (X @ sigma_ * X).sum(1) + 1 /
    alpha_, over ARDRegression's kept columns (lambda_ < threshold_lambda),
    with X less X_offset_ from scikit-learn 1.9, which centres it."""
    name = type(step).__name__
    columns = None
    if name == "ARDRegression":
        columns = [int(i) for i in np.flatnonzero(step.lambda_ < step.threshold_lambda)]
    center = None
    if not _sklearn_before(1, 9):
        center = _floats(np.broadcast_to(np.asarray(step.X_offset_, dtype=np.float64), (step.n_features_in_,)),
                         f"{name}.X_offset_")
    sigma = np.asarray(step.sigma_, dtype=np.float64)
    if columns is not None and sigma.shape != (len(columns), len(columns)):
        return None  # an ARDRegression whose sigma_ doesn't match its kept columns: no std
    return {
        "sigma": _matrix(sigma, f"{name}.sigma_", name) if sigma.size else [],
        "alpha": _float(step.alpha_, f"{name}.alpha_"),
        "columns": columns,
        "center": center,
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


def _classifier(step, proba, multilabel=False):
    name = type(step).__name__
    coef = _coef_matrix(step)
    n_classes = len(step.classes_)
    # A multilabel model has a decision per label, two labels included.
    rows = n_classes if multilabel or n_classes != 2 else 1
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


@register("LogisticRegressionCV")
def _logistic_regression_cv(step):
    doc = _classifier(step, _logistic_proba(step))
    # score uses `scoring` (accuracy when None, or scikit-learn 1.10's
    # transitional default "warn"): the runtime has no score for another
    # (0.20).
    scoring = getattr(step, "scoring", None)
    if scoring not in (None, "accuracy", "warn"):
        doc["scoring"] = scoring if isinstance(scoring, str) else type(scoring).__name__
    return doc


@register("SGDClassifier")
def _sgd_classifier(step):
    proba = {"log_loss": "logistic", "modified_huber": "modified_huber"}.get(step.loss)
    return _classifier(step, proba)


@register("LinearSVC", "Perceptron", "PassiveAggressiveClassifier")
def _linear_svc(step):
    return _classifier(step, None)


@register("RidgeClassifier", "RidgeClassifierCV")
def _ridge_classifier(step):
    # Fitted on a 0/1 indicator per label, it is multilabel (_multilabel in
    # _export.py): a decision per label, each label 1 above 0.
    binarizer = getattr(step, "_label_binarizer", None)
    return _classifier(step, None, getattr(binarizer, "y_type_", None) == "multilabel-indicator")


@register("SGDOneClassSVM")
def _sgd_one_class_svm(step):
    return {
        "type": "SGDOneClassSVM",
        "coef": _floats(_float64_coef(step, np.asarray(step.coef_)).reshape(-1), "SGDOneClassSVM.coef_"),
        "offset": _float(np.asarray(step.offset_), "SGDOneClassSVM.offset_"),
    }


@register("DummyClassifier")
def _dummy_classifier(step):
    # predict and predict_proba as DummyClassifier computes them; "stratified"
    # and "uniform" draw at random, which no file can repeat.
    strategy = step._strategy if hasattr(step, "_strategy") else step.strategy
    if strategy not in ("most_frequent", "prior", "constant"):
        raise ExportError(
            f"DummyClassifier strategy={strategy!r} draws at random; most_frequent, prior and constant are supported"
        )
    if getattr(step, "n_outputs_", 1) != 1:
        raise ExportError(f"DummyClassifier was fitted on {step.n_outputs_} targets; multi-output isn't supported")
    if getattr(step, "sparse_output_", False):
        raise ExportError("DummyClassifier with sparse output isn't supported")
    probe = np.zeros((1, max(getattr(step, "n_features_in_", 1), 1)))
    proba = np.asarray(step.predict_proba(probe), dtype=np.float64)[0]
    label = step.predict(probe)[0]
    index = [k for k, c in enumerate(step.classes_) if c == label]
    if len(index) != 1:
        raise ExportError(f"DummyClassifier predicts {label!r}, which isn't one of its classes")
    return {"type": "DummyClassifier", "proba": _floats(proba, "DummyClassifier.predict_proba"), "predict": index[0]}


@register("DummyRegressor")
def _dummy_regressor(step, target=None):
    constant = np.asarray(step.constant_, dtype=np.float64).reshape(-1)
    if len(constant) > 1 and target is None:
        return _per_target(step, len(constant), _dummy_regressor)
    return {"type": "DummyRegressor", "constant": _float(constant[target or 0], "DummyRegressor.constant_")}


# ---------------------------------------------------------------------------
# Trees
# ---------------------------------------------------------------------------

# sklearn's Tree.split_kind values (scikit-learn 1.10 and later).
_SPLIT_LEAF, _SPLIT_NUMERIC, _SPLIT_BITSET, _SPLIT_HASH = -1, 0, 1, 2


def _accepts(step, value):
    """Whether the fitted step accepts `value` (NaN or inf) in every numeric
    column (categorical columns get a known category).

    Which inputs a tree model takes depends on the model and on the sklearn
    version, so the exporter asks the model itself.
    """
    X = np.full((1, step.n_features_in_), value)
    pre = getattr(step, "_preprocessor", None)
    if pre is not None:
        row = [value] * step.n_features_in_
        for _, steps, columns in _column_transformer_branches(pre):
            for k, c in enumerate(columns):
                if steps:  # the OrdinalEncoder branch
                    row[c] = steps[0].categories_[k][0]
        names = getattr(step, "feature_names_in_", None)
        if names is not None:
            import pandas as pd

            X = pd.DataFrame([row], columns=names)
        else:
            X = np.array([row], dtype=object)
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


def _bitset_codes(words):
    """The category codes in one of sklearn's 8 x uint32 bitsets."""
    return [w * 32 + b for w, word in enumerate(np.asarray(words, dtype=np.uint32).tolist()) for b in range(32) if word >> b & 1]


def _tree(tree, values, name, keep_missing=True, position=None):
    """sklearn's tree_ arrays. `values` is (n_nodes, width); internal nodes'
    values are written as 0, since only leaves are read. `position` maps an
    input column to its place in the internal preprocessor's output."""
    left = np.asarray(tree.children_left)
    leaf = left == -1
    values = np.where(leaf[:, None], np.asarray(values, dtype=np.float64), 0.0)
    missing = np.asarray(getattr(tree, "missing_go_to_left", np.zeros(len(left))), dtype=int)
    if not keep_missing:
        missing = np.zeros_like(missing)
    feature = np.asarray(tree.feature).tolist()
    if position is not None:
        feature = [f if f < 0 else position[f] for f in feature]
    threshold = np.asarray(tree.threshold, dtype=np.float64).copy()
    doc = {
        "children_left": left.tolist(),
        "children_right": np.asarray(tree.children_right).tolist(),
        "feature": feature,
        "threshold": None,
        "missing_go_to_left": missing.tolist(),
        "value": _floats(values.reshape(-1), f"{name}.value"),
    }
    kinds = getattr(tree, "split_kind", None)
    if kinds is not None and np.isin(kinds, (_SPLIT_BITSET, _SPLIT_HASH)).any():
        bitsets = tree._left_cat_bitset
        categories = []
        for i, kind in enumerate(np.asarray(kinds).tolist()):
            if kind == _SPLIT_BITSET:
                categories.append(_bitset_codes(bitsets[i]))
            elif kind == _SPLIT_HASH:
                categories.append({"hash_seed": int(bitsets[i][0])})
            elif kind in (_SPLIT_LEAF, _SPLIT_NUMERIC):
                categories.append(None)
            else:
                raise ExportError(f"{name} node {i} has split kind {kind}, which learnkit-export doesn't know")
            if kind in (_SPLIT_BITSET, _SPLIT_HASH):
                threshold[i] = 0.0  # not read for a categorical split
        doc["categories"] = categories
    doc["threshold"] = _thresholds(threshold, f"{name}.threshold")
    return doc


def _class_tree(estimator, n_classes, name, output=0, **kw):
    return _tree(estimator.tree_, estimator.tree_.value[:, output, :n_classes], name, **kw)


def _value_tree(estimator, name, target=0, **kw):
    return _tree(estimator.tree_, estimator.tree_.value[:, target, :1], name, **kw)


def _with_preprocessor(pre_doc, doc):
    """A model with categorical features carries its internal ColumnTransformer
    (sklearn's `_preprocessor`) as "preprocessor", which runs as part of the
    model's step."""
    if pre_doc is not None:
        doc["preprocessor"] = pre_doc
    return doc


@register("DecisionTreeClassifier", "ExtraTreeClassifier", "RandomForestClassifier", "ExtraTreesClassifier")
def _forest_classifier(step, output=None):
    name = type(step).__name__
    if output is None and getattr(step, "n_outputs_", 1) > 1:
        return _per_output(step, step.n_outputs_, _forest_classifier)
    pre_doc, position = _preprocessor_steps(step)
    trees = getattr(step, "estimators_", [step])
    k = output or 0
    n = len(step.classes_[k]) if output is not None else len(step.classes_)
    return _with_preprocessor(
        pre_doc,
        {
            "type": name,
            **_input_flags(step),
            "trees": [_class_tree(t, n, f"{name} tree {i}", position=position, output=k) for i, t in enumerate(trees)],
        },
    )


@register("DecisionTreeRegressor", "ExtraTreeRegressor", "RandomForestRegressor", "ExtraTreesRegressor")
def _forest_regressor(step, target=None):
    name = type(step).__name__
    if target is None and getattr(step, "n_outputs_", 1) > 1:
        return _per_target(step, step.n_outputs_, _forest_regressor)
    pre_doc, position = _preprocessor_steps(step)
    trees = getattr(step, "estimators_", [step])
    return _with_preprocessor(
        pre_doc,
        {
            "type": name,
            **_input_flags(step),
            "trees": [
                _value_tree(t, f"{name} tree {i}", target=target or 0, position=position) for i, t in enumerate(trees)
            ],
        },
    )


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
    leaf = nodes["is_leaf"].astype(bool)
    categorical = nodes["is_categorical"].astype(bool) & ~leaf
    doc = {
        "children_left": np.where(leaf, -1, nodes["left"].astype(np.int64)).tolist(),
        "children_right": np.where(leaf, -1, nodes["right"].astype(np.int64)).tolist(),
        "feature": np.where(leaf, -2, nodes["feature_idx"].astype(np.int64)).tolist(),
        "threshold": _thresholds(np.where(leaf, -2.0, nodes["num_threshold"]), f"{name}.num_threshold"),
        "missing_go_to_left": nodes["missing_go_to_left"].astype(int).tolist(),
        "value": _floats(np.where(leaf, nodes["value"], 0.0), f"{name}.value"),
    }
    if categorical.any():
        bitsets = predictor.raw_left_cat_bitsets
        doc["categories"] = [
            _bitset_codes(bitsets[node["bitset_idx"]]) if categorical[i] else None for i, node in enumerate(nodes)
        ]
        doc["threshold"] = [0.0 if categorical[i] else t for i, t in enumerate(doc["threshold"])]
    return doc


def _known_categories(step):
    """Per column of the model's input: the category codes it saw in fitting,
    or None for a numeric column."""
    remapped = getattr(step, "_is_categorical_remapped", None)
    if remapped is None:
        return None
    known, f_idx_map = step._bin_mapper.make_known_categories_bitsets()
    return [_bitset_codes(known[f_idx_map[f]]) if is_cat else None for f, is_cat in enumerate(remapped)]


@register("HistGradientBoostingClassifier", "HistGradientBoostingRegressor")
def _hist_gradient_boosting(step):
    name = type(step).__name__
    pre_doc, _ = _preprocessor_steps(step)
    doc = {
        "type": name,
        **_input_flags(step),
        "known_categories": _known_categories(step),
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
    return _with_preprocessor(pre_doc, doc)


@register("KMeans", "MiniBatchKMeans")
def _kmeans(step):
    # predict: the first centre with the smallest |c|^2 - 2 x.c; transform:
    # sqrt(max(0, -2 x.c + |x|^2 + |c|^2)). center_norms is sklearn's own
    # row_norms(centers, squared=True), which both use.
    from sklearn.utils.extmath import row_norms

    name = type(step).__name__
    centers = np.asarray(step.cluster_centers_)
    if centers.dtype != np.float64:
        raise ExportError(
            f"{name} was fitted on {centers.dtype} data; scikit-learn then clusters in {centers.dtype}, which the "
            "runtime doesn't repeat. Fit it on float64 data"
        )
    return {
        "type": name,
        "centers": [_floats(c, f"{name}.cluster_centers_") for c in centers],
        "center_norms": _floats(row_norms(centers, squared=True), f"{name} center norms"),
    }


def _float64_centers(name, centers, attribute):
    centers = np.asarray(centers)
    if centers.dtype != np.float64:
        raise ExportError(
            f"{name} was fitted on {centers.dtype} data; scikit-learn then clusters in {centers.dtype}, which the "
            "runtime doesn't repeat. Fit it on float64 data"
        )
    return [_floats(c, f"{name}.{attribute}") for c in centers]


@register("AffinityPropagation", "MeanShift")
def _nearest_centre(step):
    # predict: pairwise_distances_argmin(X, cluster_centers_), the nearest
    # centre, as KMeans's (no transform).
    from sklearn.utils.extmath import row_norms

    name = type(step).__name__
    if getattr(step, "affinity", None) == "precomputed":
        raise ExportError("AffinityPropagation(affinity='precomputed') has no centres to predict with")
    centers = np.asarray(step.cluster_centers_)
    if centers.shape[0] == 0:
        raise ExportError(f"{name} didn't converge, so it has no centres (its predict gives -1 for every row)")
    return {
        "type": name,
        "centers": _float64_centers(name, centers, "cluster_centers_"),
        "center_norms": _floats(row_norms(centers, squared=True), f"{name} center norms"),
    }


@register("Birch")
def _birch(step):
    # predict: subcluster_labels_ of the nearest subcluster; transform: the
    # distance to each subcluster (euclidean_distances).
    labels = np.asarray(step.subcluster_labels_)
    if labels.min() < 0:
        raise ExportError("Birch's global clusterer left subclusters unlabelled (-1); the runtime needs a cluster each")
    doc = {
        "type": "Birch",
        "centers": _float64_centers("Birch", step.subcluster_centers_, "subcluster_centers_"),
        "center_norms": _floats(step._subcluster_norms, "Birch._subcluster_norms"),
    }
    if not np.array_equal(labels, np.arange(len(labels))):
        doc["labels"] = [int(v) for v in labels]
    return doc


@register("BisectingKMeans")
def _bisecting_kmeans(step):
    # predict: down _bisecting_tree from the root, to the child whose centre
    # (plus _X_mean, as _predict_recursive adds it) is nearer by KMeans's
    # |c|^2 - 2 x.c, the left on a tie; transform: as KMeans.
    from sklearn.utils.extmath import row_norms

    nodes, left, right, label = [], [], [], []
    queue = [step._bisecting_tree]
    while queue:  # breadth first: children come after their parent
        node = queue.pop(0)
        nodes.append(node)
        if node.left is None:
            left.append(-1)
            right.append(-1)
            label.append(int(node.label))
        else:
            n = len(nodes) + len(queue)
            left.append(n)
            right.append(n + 1)
            label.append(-1)
            queue += [node.left, node.right]
    centers = np.vstack([node.center for node in nodes])
    if hasattr(step, "_X_mean"):
        centers += step._X_mean
    flat = np.asarray(step.cluster_centers_)
    return {
        "type": "BisectingKMeans",
        "centers": _float64_centers("BisectingKMeans", flat, "cluster_centers_"),
        "center_norms": _floats(row_norms(flat, squared=True), "BisectingKMeans center norms"),
        "left": left,
        "right": right,
        "label": label,
        "node_centers": _float64_centers("BisectingKMeans", centers, "cluster_centers_"),
        "node_center_norms": _floats(row_norms(centers, squared=True), "BisectingKMeans node norms"),
    }


# ---------------------------------------------------------------------------
# Ensembles: steps that hold whole pipelines ({"name", "steps"} each).
# ---------------------------------------------------------------------------

ENSEMBLES = (
    "VotingClassifier",
    "VotingRegressor",
    "StackingClassifier",
    "StackingRegressor",
    "OneVsRestClassifier",
    "OneVsOneClassifier",
    "CalibratedClassifierCV",
    "TransformedTargetRegressor",
    "MultiOutputRegressor",
    "MultiOutputClassifier",
    "ClassifierChain",
    "RegressorChain",
    "OutputCodeClassifier",
    "FixedThresholdClassifier",
    "TunedThresholdClassifierCV",
)


def _is_drop(est):
    return isinstance(est, str) and est == "drop"


def _unfrozen(est):
    """The estimator inside a FrozenEstimator (sklearn.frozen), which only
    stops it from being refitted, or any other wrapper `unwrapped` knows."""
    return unwrapped(est)


def ensemble_members(step):
    """(name, fitted estimator) per member that wasn't dropped, in order."""
    name = type(step).__name__
    if name == "OneVsRestClassifier":
        return [(str(c), e) for c, e in zip(step.classes_, step.estimators_)]
    if name == "OneVsOneClassifier":
        c = [str(x) for x in step.classes_]
        pairs = [f"{a} vs {b}" for i, a in enumerate(c) for b in c[i + 1 :]]
        return list(zip(pairs, step.estimators_))
    if name == "CalibratedClassifierCV":
        return [(str(k), cc.estimator) for k, cc in enumerate(step.calibrated_classifiers_)]
    if name == "TransformedTargetRegressor":
        return [("regressor", step.regressor_)]
    if name in ("MultiOutputRegressor", "MultiOutputClassifier", "ClassifierChain", "RegressorChain", "OutputCodeClassifier"):
        return [(str(t), e) for t, e in enumerate(step.estimators_)]
    if name in ("FixedThresholdClassifier", "TunedThresholdClassifierCV"):
        return [("estimator", getattr(step, "estimator_", None) or step.estimator)]
    if hasattr(step, "named_estimators_"):
        pairs = [(n, e) for n, e in step.named_estimators_.items() if not _is_drop(e)]
    else:
        names = [n for n, e in step.estimators if not _is_drop(e)]
        pairs = list(zip(names, step.estimators_))
    if len(pairs) != len(step.estimators_):
        raise ExportError(f"{type(step).__name__}: can't match its fitted estimators to their names")
    return pairs


def _nested_pipeline(owner, name, est, task, classes=None, labels=None):
    """A member pipeline as {"name", "steps"}. A classifier member must use
    the ensemble's encoded labels (0 to n - 1), as sklearn fits them; one
    fitted on the original `labels` (a prefit stacking member) passes only
    when the caller allows it."""
    from sklearn.base import is_classifier, is_regressor

    est = _unfrozen(est)
    steps = with_final_estimator(flatten(est))
    if not steps:
        raise ExportError(f"{owner} estimator {name!r} has no steps")
    docs = []
    for k, inner in enumerate(steps):
        fn = exporter_for(inner)
        if fn is None:
            raise ExportError(
                f"{owner} estimator {name!r} step {k} ({type(inner).__name__}) is not supported by learnkit-export; "
                f"supported steps: {', '.join(supported_steps())}"
            )
        docs.append(fn(inner))
    final = steps[-1]
    if task == "classification":
        if not is_classifier(final):
            raise ExportError(f"{owner} estimator {name!r} ({type(final).__name__}) is not a classifier")
        got = np.asarray(final.classes_)
        encoded = len(got) == classes and np.array_equal(got, np.arange(classes))
        if not encoded and not (labels is not None and np.array_equal(got, np.asarray(labels))):
            raise ExportError(
                f"{owner} estimator {name!r} has classes {got.tolist()!r}, not the ensemble's encoded labels "
                f"0 to {classes - 1}"
            )
    elif not is_regressor(final):
        raise ExportError(f"{owner} estimator {name!r} ({type(final).__name__}) is not a regressor")
    return {"name": str(name), "steps": docs}


def _weights(step):
    w = step._weights_not_none
    return None if w is None else _floats(w, f"{type(step).__name__}.weights")


@register("VotingClassifier")
def _voting_classifier(step):
    # soft: argmax of np.average(probas, axis=0, weights); hard: argmax of
    # np.bincount(predictions, weights). Members were fitted on le_'s codes.
    n = len(step.classes_)
    members = [_nested_pipeline("VotingClassifier", name, est, "classification", n) for name, est in ensemble_members(step)]
    return {"type": "VotingClassifier", "voting": step.voting, "weights": _weights(step), "estimators": members}


@register("VotingRegressor")
def _voting_regressor(step):
    # np.average(predictions, axis=1, weights)
    members = [_nested_pipeline("VotingRegressor", name, est, "regression") for name, est in ensemble_members(step)]
    return {"type": "VotingRegressor", "weights": _weights(step), "estimators": members}


def _stacking(step, task):
    owner = type(step).__name__
    methods = [m for m in step.stack_method_ if m != "drop"]
    pairs = ensemble_members(step)
    if len(methods) != len(pairs):
        raise ExportError(f"{owner}: can't match stack_method_ to its estimators")
    classes = len(step.classes_) if task == "classification" else None
    members = []
    for (name, est), method in zip(pairs, methods):
        # A prefit member keeps its own labels; its probabilities and scores
        # are in the same class order, but predict gives labels, not codes.
        labels = step.classes_ if task == "classification" and method != "predict" else None
        members.append(_nested_pipeline(owner, name, est, task, classes, labels))
    final = _nested_pipeline(owner, "final_estimator", step.final_estimator_, task, classes)
    del final["name"]
    if step.passthrough and any(k == "category" for k in (input_kinds(step) or [])):
        raise ExportError(f"{owner} passes its input through to the final estimator, which needs numbers")
    return {
        "type": owner,
        "stack_methods": methods,
        "passthrough": bool(step.passthrough),
        "estimators": members,
        "final_estimator": final,
    }


@register("StackingClassifier")
def _stacking_classifier(step):
    return _stacking(step, "classification")


@register("StackingRegressor")
def _stacking_regressor(step):
    return _stacking(step, "regression")


@register("OneVsRestClassifier")
def _one_vs_rest(step):
    # One binary member per class (one for two classes), each fitted on 0/1.
    # sklearn scores with decision_function when the member has one, else
    # predict_proba[:, 1] (multiclass._predict_binary).
    # Multilabel: a member per label, each thresholded on its own (classes_
    # are the labels' numbers).
    members = []
    for name, est in zip([str(c) for c in step.classes_], step.estimators_):
        if type(est).__name__ == "_ConstantPredictor":
            raise ExportError(f"OneVsRestClassifier: class {name!r} was constant in training; it has no model to export")
        members.append(_nested_pipeline("OneVsRestClassifier", name, est, "classification", 2))
    response = "decision_function" if hasattr(step.estimators_[0], "decision_function") else "predict_proba"
    doc = {"type": "OneVsRestClassifier", "response": response, "estimators": members}
    # Before 1.8, predict took the last of tied classes (the first since);
    # before 1.7, predict_proba divided a row summing to 0 by 0 (NaN).
    if _sklearn_before(1, 8):
        doc["ties"] = "last"
    if _sklearn_before(1, 7):
        doc["zero_sum"] = "nan"
    return doc


@register("OutputCodeClassifier")
def _output_code(step):
    # A binary member per code-book column, fitted on that column's values
    # (0/1, or -1/1 for members with decision_function), scored as
    # multiclass._predict_binary scores it.
    members = []
    for i, est in enumerate(step.estimators_):
        if type(est).__name__ == "_ConstantPredictor":
            raise ExportError(f"OutputCodeClassifier: code-book column {i} was constant in training; it has no model to export")
        labels = np.asarray(_unfrozen(est).classes_)
        members.append(_nested_pipeline("OutputCodeClassifier", str(i), est, "classification", 2, labels=labels))
    response = "decision_function" if hasattr(step.estimators_[0], "decision_function") else "predict_proba"
    code_book = [_floats(row, "OutputCodeClassifier.code_book_") for row in step.code_book_]
    return {"type": "OutputCodeClassifier", "response": response, "code_book": code_book, "estimators": members}


def _calibrator(cal, method, what):
    if method == "sigmoid":
        return {"a": float(cal.a_), "b": float(cal.b_)}
    x = np.asarray(cal.X_thresholds_, dtype=float)
    y = np.asarray(cal.y_thresholds_, dtype=float)
    return {
        "x": _floats(x, f"{what}.X_thresholds_"),
        "y": _floats(y, f"{what}.y_thresholds_"),
        "low": float(cal.X_min_),
        "high": float(cal.X_max_),
    }


@register("OneVsOneClassifier")
def _one_vs_one(step):
    # One binary member per pair (i, j), i < j, fitted on 0 (class i) and 1
    # (class j). Scores as OneVsRestClassifier's (multiclass._predict_binary).
    if getattr(step, "pairwise_indices_", None) is not None:
        raise ExportError("OneVsOneClassifier with a precomputed kernel isn't supported")
    classes = [str(c) for c in step.classes_]
    pairs = [(a, b) for i, a in enumerate(classes) for b in classes[i + 1 :]]
    members = []
    for (a, b), est in zip(pairs, step.estimators_):
        if type(est).__name__ == "_ConstantPredictor" or not hasattr(est, "classes_"):
            raise ExportError(f"OneVsOneClassifier: the member for classes {a!r} and {b!r} isn't a classifier")
        members.append(_nested_pipeline("OneVsOneClassifier", f"{a} vs {b}", est, "classification", 2))
    response = "decision_function" if hasattr(step.estimators_[0], "decision_function") else "predict_proba"
    return {"type": "OneVsOneClassifier", "response": response, "estimators": members}


@register("CalibratedClassifierCV")
def _calibrated_classifier(step):
    # The mean over calibrated_classifiers_ of each one's probabilities. Which
    # member method feeds the calibrators changed in scikit-learn 1.10: it
    # prefers predict_proba (and a sigmoid then reads its logit); before, it
    # preferred decision_function.
    from sklearn import calibration

    newer = hasattr(calibration, "_get_calibration_logits")
    order = ("predict_proba", "decision_function") if newer else ("decision_function", "predict_proba")
    outer = np.asarray(step.classes_)
    folds = []
    for k, cc in enumerate(step.calibrated_classifiers_):
        method = cc.method
        if method not in ("sigmoid", "isotonic", "temperature"):
            raise ExportError(
                f"CalibratedClassifierCV: method={method!r} isn't supported (sigmoid, isotonic and temperature are)"
            )
        est = _unfrozen(cc.estimator)
        response = next((m for m in order if hasattr(est, m)), None)
        if response is None:
            raise ExportError("CalibratedClassifierCV: the classifier has neither decision_function nor predict_proba")
        member_classes = np.asarray(est.classes_)
        if method == "temperature" and np.array_equal(member_classes, np.arange(len(outer))):
            index = np.arange(len(outer))  # fitted on the encoded labels
        else:
            index = np.searchsorted(outer, member_classes)
            if np.any(index >= len(outer)) or not np.array_equal(outer[np.minimum(index, len(outer) - 1)], member_classes):
                raise ExportError("CalibratedClassifierCV: a calibrated classifier has classes the model doesn't")
        doc = _nested_pipeline(
            "CalibratedClassifierCV", str(k), est, "classification", len(member_classes), labels=member_classes
        )
        del doc["name"]
        doc["response"] = response
        doc["logit"] = bool(newer and response == "predict_proba" and method == "sigmoid")
        doc["classes"] = [int(i) for i in index]
        if method == "temperature":
            # softmax(beta_ * logits) over every class.
            if len(member_classes) != len(outer):
                raise ExportError("CalibratedClassifierCV: a fold was fitted without every class")
            doc["beta"] = _float(cc.calibrators[0].beta_, f"CalibratedClassifierCV.calibrated_classifiers_[{k}] beta_")
            if response == "predict_proba":
                doc["proba_logits"] = "multinomial" if newer else "log"
        else:
            doc["calibrators"] = [
                _calibrator(c, method, f"CalibratedClassifierCV.calibrated_classifiers_[{k}].calibrators[{j}]")
                for j, c in enumerate(cc.calibrators)
            ]
        folds.append(doc)
    return {"type": "CalibratedClassifierCV", "method": step.calibrated_classifiers_[0].method, "calibrated": folds}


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
}


def _numpy_function(fn, what):
    if fn is None:
        return None
    for f, name in NUMPY_FUNCTIONS.items():
        if fn is f:
            return name
    raise ExportError(
        f"{what} {getattr(fn, '__name__', fn)!r} is Python code the runtime can't run; supported: None or an "
        "element-wise numpy function: " + ", ".join(f"np.{v}" for v in NUMPY_FUNCTIONS.values())
    )


@register("FunctionTransformer")
def _function_transformer(step):
    # Only identity FunctionTransformers are dropped before this (is_identity).
    if step.kw_args or step.inv_kw_args:
        raise ExportError("FunctionTransformer with kw_args or inv_kw_args isn't supported")
    return {
        "type": "FunctionTransformer",
        "func": _numpy_function(step.func, "FunctionTransformer func"),
        "inverse_func": _numpy_function(step.inverse_func, "FunctionTransformer inverse_func"),
    }


def _target_inverse(t):
    """TransformedTargetRegressor's transformer_.inverse_transform as
    operations in sklearn's order."""
    name = type(t).__name__
    if name == "FunctionTransformer":
        fn = t.inverse_func
        if fn is None:
            return []
        known = {np.exp: "exp", np.expm1: "expm1", np.exp2: "exp2", np.square: "square", np.sqrt: "sqrt",
                 np.log: "log", np.log1p: "log1p"}
        for f, op in known.items():
            if fn is f:
                return [{"op": op}]
        raise ExportError(
            f"TransformedTargetRegressor: inverse_func {getattr(fn, '__name__', fn)!r} is Python code the runtime "
            "can't run; supported: None, " + ", ".join(f"np.{v}" for v in known.values())
        )

    def ops(op, values):
        v = np.asarray(values, dtype=float).ravel()
        return [{"op": op, "value": float(v[0])}]

    if name == "StandardScaler":  # X *= scale_ if with_std; X += mean_ if with_mean
        # mean_ is set with with_mean=False too (unless with_std is off), but
        # inverse_transform adds it only with with_mean.
        out = ops("multiply", t.scale_) if t.with_std and t.scale_ is not None else []
        return out + (ops("add", t.mean_) if t.with_mean and t.mean_ is not None else [])
    if name == "MinMaxScaler":  # X -= min_; X /= scale_ (no clipping on the way back)
        return ops("subtract", t.min_) + ops("divide", t.scale_)
    if name == "MaxAbsScaler":  # X *= scale_
        return ops("multiply", t.scale_)
    if name == "RobustScaler":  # X *= scale_; X += center_
        out = ops("multiply", t.scale_) if t.scale_ is not None else []
        return out + (ops("add", t.center_) if t.center_ is not None else [])
    raise ExportError(
        f"TransformedTargetRegressor: a {name} on the target isn't supported; supported: StandardScaler, "
        "MinMaxScaler, MaxAbsScaler, RobustScaler, or func/inverse_func numpy functions"
    )


@register("AdaBoostClassifier")
def _adaboost_classifier(step):
    # SAMME (scikit-learn's only algorithm from 1.6): members vote with their
    # weights; decision_function divides by estimator_weights_.sum(), written
    # as "norm" (numpy's own sum).
    classes = np.asarray(step.classes_)
    if len(classes) < 2:
        raise ExportError("AdaBoostClassifier was fitted on one class; the runtime needs two")
    n = len(step.estimators_)
    members = [
        _nested_pipeline("AdaBoostClassifier", str(i), est, "classification", len(classes), labels=classes)
        for i, est in enumerate(step.estimators_)
    ]
    return {
        "type": "AdaBoostClassifier",
        "weights": _floats(step.estimator_weights_[:n], "AdaBoostClassifier.estimator_weights_"),
        "norm": _float(np.asarray(step.estimator_weights_).sum(), "AdaBoostClassifier estimator_weights_.sum()"),
        "estimators": members,
    }


@register("AdaBoostRegressor")
def _adaboost_regressor(step):
    # The weighted median of the members' predictions.
    n = len(step.estimators_)
    members = [_nested_pipeline("AdaBoostRegressor", str(i), est, "regression") for i, est in enumerate(step.estimators_)]
    return {
        "type": "AdaBoostRegressor",
        "weights": _floats(step.estimator_weights_[:n], "AdaBoostRegressor.estimator_weights_"),
        "estimators": members,
    }


@register("BaggingClassifier", "BaggingRegressor")
def _bagging(step):
    # Each member reads its estimators_features_; a classifier member was
    # fitted on the encoded labels its bootstrap drew (classes_ a subset of
    # 0 to n - 1).
    name = type(step).__name__
    classifier = name == "BaggingClassifier"
    if len(step.estimators_) != step.n_estimators:
        raise ExportError(f"{name} has {len(step.estimators_)} estimators but n_estimators={step.n_estimators}")
    if not classifier:
        final = flatten(_unfrozen(step.estimators_[0]))[-1]
        coef = getattr(final, "coef_", None)
        if getattr(final, "n_outputs_", 1) > 1 or (coef is not None and np.ndim(coef) == 2 and len(coef) > 1):
            raise ExportError(
                "BaggingRegressor fitted on several target columns isn't supported yet: export one model per target, "
                "or wrap it in MultiOutputRegressor"
            )
    members = []
    for i, (est, features) in enumerate(zip(step.estimators_, step.estimators_features_)):
        if classifier:
            member_classes = np.asarray(_unfrozen(est).classes_)
            doc = _nested_pipeline(name, str(i), est, "classification", len(member_classes), labels=member_classes)
            doc["classes"] = [int(c) for c in member_classes]
        else:
            doc = _nested_pipeline(name, str(i), est, "regression")
        doc["features"] = [int(f) for f in np.asarray(features)]
        members.append(doc)
    doc = {"type": name, "estimators": members}
    if classifier:
        doc["log_proba"] = "members" if hasattr(step.estimator_, "predict_log_proba") else "proba"
    return doc


def _response_method(est, response_method, owner):
    """The method scikit-learn's _get_response_values picks: the first of
    `response_method` the estimator has."""
    names = ["predict_proba", "decision_function"] if response_method == "auto" else response_method
    if isinstance(names, str):
        names = [names]
    for m in names:
        if hasattr(est, m):
            if m not in ("predict_proba", "decision_function"):
                raise ExportError(f"{owner} response_method={m!r} isn't supported")
            return m
    raise ExportError(f"{owner}: its estimator has none of {names}")


@register("FixedThresholdClassifier", "TunedThresholdClassifierCV")
def _threshold_classifier(step):
    # predict: classes[pos] where the positive class's score (its probability,
    # or the decision, negated when the positive class is classes_[0]) is at
    # least the threshold, else the other class.
    name = type(step).__name__
    est = getattr(step, "estimator_", None) or step.estimator
    classes = list(step.classes_)
    if len(classes) != 2:
        raise ExportError(f"{name} needs a binary classifier (got {len(classes)} classes)")
    response = _response_method(est, step.response_method, name)
    if name == "FixedThresholdClassifier":
        pos_label = step.pos_label
        threshold = step.threshold
        if isinstance(threshold, str):  # "auto"
            threshold = 0.5 if response == "predict_proba" else 0.0
    else:
        pos_label = step._curve_scorer._get_pos_label()
        threshold = step.best_threshold_
    pos = 1 if pos_label is None else [k for k, c in enumerate(classes) if c == pos_label][0]
    inner = _nested_pipeline(name, "estimator", est, "classification", 2, labels=classes)
    del inner["name"]
    return {
        "type": name,
        "estimator": inner,
        "response": response,
        "threshold": _float(threshold, f"{name} threshold"),
        "pos_label": pos,
    }


@register("TransformedTargetRegressor")
def _transformed_target(step):
    if step._training_dim != 1:
        raise ExportError("TransformedTargetRegressor: a target with several columns isn't supported yet")
    regressor = _nested_pipeline("TransformedTargetRegressor", "regressor", step.regressor_, "regression")
    del regressor["name"]
    return {"type": "TransformedTargetRegressor", "regressor": regressor, "inverse": _target_inverse(step.transformer_)}


@register("MultiOutputRegressor")
def _multi_output_regressor(step):
    members = [_nested_pipeline("MultiOutputRegressor", n, e, "regression") for n, e in ensemble_members(step)]
    return {"type": "MultiOutputRegressor", "estimators": members}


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


@register("RandomTreesEmbedding")
def _random_trees_embedding(step):
    # transform = one_hot_encoder_.transform(apply(X)); "leaves" holds each
    # tree's categories_ (the leaves training rows reached).
    name = "RandomTreesEmbedding"
    trees = [_tree(t.tree_, np.zeros((t.tree_.node_count, 0)), f"{name} tree {i}") for i, t in enumerate(step.estimators_)]
    flags = {}
    for key, value in (("accepts_missing", np.nan), ("accepts_infinite", np.inf)):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                step.transform(np.full((1, step.n_features_in_), value))
                flags[key] = True
            except ValueError:
                flags[key] = False
    return {
        "type": name,
        **flags,
        "trees": trees,
        "leaves": [[int(v) for v in np.asarray(c)] for c in step.one_hot_encoder_.categories_],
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
                f"{type(step).__name__}.categories_[{j}] has both None and NaN as categories; the app reads both as null"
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


# ---------------------------------------------------------------------------
# ColumnTransformer
# ---------------------------------------------------------------------------


def is_identity(step):
    """'passthrough', or a FunctionTransformer that only validates its input
    (func None or check_array, as ColumnTransformer and the tree models'
    internal preprocessors use)."""
    if step is None or (isinstance(step, str) and step == "passthrough"):
        return True
    if type(step).__name__ != "FunctionTransformer":
        return False
    func = step.func
    func = getattr(func, "func", func)  # functools.partial
    from sklearn.utils.validation import check_array

    # An inverse_func makes inverse_transform do something, so the step stays.
    return (func is None or func is check_array) and step.inverse_func is None


SEARCHES = ("GridSearchCV", "RandomizedSearchCV", "HalvingGridSearchCV", "HalvingRandomSearchCV")

# Every scikit-learn estimator is one of: a registered step (supported_steps),
# handled by the exporter without a step of its own (STRUCTURAL), a target
# encoder (TARGET_ENCODERS), or on one of the two lists below with its
# reason. tests/test_coverage.py walks sklearn.utils.all_estimators() and
# fails on anything else, and docs/supported-models.md lists them all.

# Wrappers whose methods are their fitted estimator's (unwrapped()).
UNWRAPPED = SEARCHES + ("FrozenEstimator", "RANSACRegressor", "SelfTrainingClassifier")
STRUCTURAL = ("Pipeline",) + UNWRAPPED
# Taken by export(..., target_encoder=), not as pipeline steps (_targets.py).
TARGET_ENCODERS = ("LabelEncoder", "LabelBinarizer", "MultiLabelBinarizer")

_NO_NEW_ROWS = (
    "it has no predict or transform for new rows: it labels or embeds only the data it was fitted on "
    "(its training labels can go in metadata)"
)
# Estimators that can't run on new data, or aren't models of rows.
WONT_SUPPORT = {
    **{
        name: _NO_NEW_ROWS
        for name in (
            "AgglomerativeClustering",
            "ClassicalMDS",
            "DBSCAN",
            "HDBSCAN",
            "MDS",
            "OPTICS",
            "SpectralBiclustering",
            "SpectralClustering",
            "SpectralCoclustering",
            "SpectralEmbedding",
            "TSNE",
        )
    },
    "KernelCenterer": "it centres a precomputed kernel, which needs the training data's kernel matrix",
    "PatchExtractor": "it works on images, not rows",
}
# Planned for after 0.20.
LATER = {}


def unwrapped(step):
    """What runs in place of a wrapper whose methods are its fitted
    estimator's: a search's best_estimator_, FrozenEstimator's estimator,
    RANSACRegressor's and SelfTrainingClassifier's estimator_. Wrappers
    inside wrappers are unwrapped too."""
    while True:
        name = type(step).__name__
        if name in SEARCHES:
            if not hasattr(step, "best_estimator_"):
                raise ExportError(f"{name} was fitted with refit=False, so it has no best_estimator_ to export")
            step = step.best_estimator_
        elif name == "FrozenEstimator":
            step = step.estimator
        elif name in ("RANSACRegressor", "SelfTrainingClassifier"):
            step = step.estimator_
        else:
            return step


def flatten(step):
    """A transformer or Pipeline as a list of steps, without identities."""
    from sklearn.pipeline import Pipeline

    step = unwrapped(step)
    if isinstance(step, Pipeline):
        out = []
        for _, s in step.steps:
            out.extend(flatten(s))
        return out
    return [] if is_identity(step) else [step]


def _column_transformer_branches(ct):
    """(name, steps, input column indices) per transformer that outputs
    columns, in output order."""
    branches = []
    for name, trans, _ in ct.transformers_:
        if isinstance(trans, str) and trans == "drop":
            continue
        columns = [int(c) for c in ct._transformer_to_input_indices[name]]
        out = ct.output_indices_[name]
        if not columns or out.stop == out.start:
            continue
        branches.append((out.start, name, flatten(trans), columns))
    branches.sort(key=lambda b: b[0])
    return [(name, steps, columns) for _, name, steps, columns in branches]


def _branch_steps(owner, name, steps):
    docs = []
    for k, inner in enumerate(steps):
        fn = exporter_for(inner)
        predicts = hasattr(inner, "predict") and type(inner).__name__ not in TRANSFORMING_ESTIMATORS
        if fn is None or not hasattr(inner, "transform") or predicts:
            raise ExportError(
                f"{owner} transformer {name!r} step {k} ({type(inner).__name__}) is not supported by "
                f"learnkit-export; supported steps: {', '.join(supported_steps())}"
            )
        doc = fn(inner)
        if doc.get("transform", True) is None:
            raise ExportError(f"{owner} transformer {name!r} step {k} ({type(inner).__name__}) has no transform")
        docs.append(doc)
    return docs


def _branch_weight(owner, weights, name):
    """transformer_weights' entry for a branch, or None: scikit-learn
    multiplies the branch's output by it (`res * weight`)."""
    weight = (weights or {}).get(name)
    if weight is None:
        return None
    return _float(weight, f"{owner}.transformer_weights[{name!r}]")


@register("ColumnTransformer")
def _column_transformer(step):
    transformers = []
    for name, steps, columns in _column_transformer_branches(step):
        branch = {"name": str(name), "columns": columns, "steps": _branch_steps("ColumnTransformer", name, steps)}
        weight = _branch_weight("ColumnTransformer", step.transformer_weights, name)
        if weight is not None:
            branch["weight"] = weight  # schema_version 4
        transformers.append(branch)
    return {"type": "ColumnTransformer", "transformers": transformers}


def _feature_union_branches(union):
    """(name, steps) per FeatureUnion transformer that outputs columns, in
    order; "passthrough" is a branch of no steps."""
    out = []
    for name, trans in union.transformer_list:
        if trans is None or (isinstance(trans, str) and trans == "drop"):
            continue
        out.append((name, flatten(trans)))
    return out


@register("FeatureUnion")
def _feature_union(step):
    # Each branch reads every column; the outputs side by side, each times
    # its weight.
    transformers = []
    for name, steps in _feature_union_branches(step):
        branch = {"name": str(name), "steps": _branch_steps("FeatureUnion", name, steps)}
        weight = _branch_weight("FeatureUnion", step.transformer_weights, name)
        if weight is not None:
            branch["weight"] = weight
        transformers.append(branch)
    if not transformers:
        raise ExportError("FeatureUnion drops every transformer, so it outputs no columns")
    return {"type": "FeatureUnion", "transformers": transformers}


def _preprocessor_steps(step):
    """The internal ColumnTransformer of a tree model with categorical
    features (sklearn's `_preprocessor`), and where each input column ends
    up in its output; or (None, None)."""
    pre = getattr(step, "_preprocessor", None)
    if pre is None:
        return None, None
    position = {}
    for name, _, columns in _column_transformer_branches(pre):
        start = pre.output_indices_[name].start
        for k, c in enumerate(columns):
            position[c] = start + k
    return _column_transformer(pre), position


# ---------------------------------------------------------------------------
# Text
# ---------------------------------------------------------------------------

VECTORIZERS = ("CountVectorizer", "TfidfVectorizer", "HashingVectorizer")

# The most columns the runtime gives a HashingVectorizer: sklearn's default.
MAX_HASH_FEATURES = 2**20

# The token patterns the runtime splits text with: scikit-learn's default and
# its one-letter variant. In Python 3 a str pattern is Unicode with or without (?u).
TOKEN_PATTERNS = (r"(?u)\b\w\w+\b", r"\b\w\w+\b", r"(?u)\b\w+\b", r"\b\w+\b")


def _unicode_version():
    """This Python's Unicode version, which the runtime must split text by."""
    version = unicodedata.unidata_version
    if version not in UNICODE_VERSIONS:
        raise ExportError(
            f"this Python has Unicode {version}, but the runtime splits text by Unicode {UNICODE_VERSIONS[0]} to "
            f"{UNICODE_VERSIONS[-1]} (Python 3.10 to 3.14); export with one of those Pythons, the one the model "
            "was trained with, or with a newer learnkit-export"
        )
    return version


def _word_analyzer(step):
    """The analyzer settings of a text vectorizer, refusing what the runtime
    can't repeat."""
    name = type(step).__name__
    if callable(step.analyzer) or step.analyzer != "word":
        raise ExportError(
            f"{name}(analyzer={step.analyzer!r}) is not supported: the runtime splits text into words "
            "(analyzer='word'), not characters or a custom function"
        )
    for param in ("preprocessor", "tokenizer"):
        if getattr(step, param) is not None:
            raise ExportError(
                f"{name}({param}=...) is Python code, which the runtime can't run: use the default {param}"
            )
    if step.strip_accents:
        raise ExportError(f"{name}(strip_accents={step.strip_accents!r}) is not supported yet")
    if step.input != "content":
        raise ExportError(f"{name}(input={step.input!r}) is not supported: the app passes the text itself")
    if step.token_pattern not in TOKEN_PATTERNS:
        raise ExportError(
            f"{name}(token_pattern={step.token_pattern!r}) is not supported: the runtime splits text only with "
            r"the default r'(?u)\b\w\w+\b' or r'(?u)\b\w+\b'"
        )
    lo, hi = step.ngram_range
    if not 1 <= lo <= hi <= 32:
        raise ExportError(f"{name}(ngram_range={step.ngram_range!r}): the runtime takes n-grams of 1 to 32 words")
    stop = step.get_stop_words()
    return {
        "lowercase": bool(step.lowercase),
        "token_pattern": step.token_pattern,
        "ngram_range": [int(lo), int(hi)],
        "stop_words": sorted(str(w) for w in stop) if stop is not None else None,
        "unicode_version": _unicode_version(),
    }


def _vocabulary(step):
    """The vocabulary's terms in output column order."""
    terms = [None] * len(step.vocabulary_)
    for term, index in step.vocabulary_.items():
        terms[int(index)] = str(term)
    if any(t is None for t in terms):
        raise ExportError(f"{type(step).__name__}.vocabulary_ has gaps in its indices")
    return terms


def _vectorizer_dtype(step):
    """Refuses a float dtype other than float64: the counts or weights would
    be rounded to it, which the runtime (float64) doesn't do."""
    dtype = np.dtype(step.dtype)
    if np.issubdtype(dtype, np.floating) and dtype != np.float64:
        raise ExportError(f"{type(step).__name__}(dtype={dtype.name}) is not supported: use float64")


@register("CountVectorizer")
def _count_vectorizer(step):
    _vectorizer_dtype(step)
    return {
        "type": "CountVectorizer",
        **_word_analyzer(step),
        "binary": bool(step.binary),
        "vocabulary": _vocabulary(step),
    }


def _tfidf_weights(step, name):
    """TfidfTransformer's settings: idf_ (with use_idf), norm, sublinear_tf."""
    if step.norm not in (None, "l1", "l2"):
        raise ExportError(f"{name}(norm={step.norm!r}) is not supported: use 'l1', 'l2' or None")
    return {
        "idf": _floats(step.idf_, f"{name}.idf_") if step.use_idf else None,
        "norm": step.norm,
        "sublinear_tf": bool(step.sublinear_tf),
    }


@register("HashingVectorizer")
def _hashing_vectorizer(step):
    if np.dtype(step.dtype) != np.float64:
        raise ExportError(f"HashingVectorizer(dtype={np.dtype(step.dtype).name}) is not supported: use float64")
    if step.n_features > MAX_HASH_FEATURES:
        raise ExportError(
            f"HashingVectorizer(n_features={step.n_features}) is not supported: the runtime takes at most "
            f"{MAX_HASH_FEATURES} (2**20)")
    if step.norm not in (None, "l1", "l2"):
        raise ExportError(f"HashingVectorizer(norm={step.norm!r}) is not supported: use 'l1', 'l2' or None")
    return {
        "type": "HashingVectorizer",
        **_word_analyzer(step),
        "n_features": int(step.n_features),
        "alternate_sign": bool(step.alternate_sign),
        "binary": bool(step.binary),
        "norm": step.norm,
    }


@register("FeatureHasher")
def _feature_hasher(step):
    # 0.20. Its input column is a "hashed" feature: what FeatureHasher takes
    # per row, which the runtime hashes as _hashing_fast does.
    if np.dtype(step.dtype) != np.float64:
        raise ExportError(f"FeatureHasher(dtype={np.dtype(step.dtype).name}) is not supported: use float64")
    if step.n_features > MAX_HASH_FEATURES:
        raise ExportError(
            f"FeatureHasher(n_features={step.n_features}) is not supported: the runtime takes at most "
            f"{MAX_HASH_FEATURES} (2**20)"
        )
    if step.input_type not in ("dict", "pair", "string"):
        raise ExportError(f"FeatureHasher(input_type={step.input_type!r}) is not supported")
    return {
        "type": "FeatureHasher",
        "n_features": int(step.n_features),
        "input_type": step.input_type,
        "alternate_sign": bool(step.alternate_sign),
    }


@register("TfidfVectorizer")
def _tfidf_vectorizer(step):
    _vectorizer_dtype(step)
    return {
        "type": "TfidfVectorizer",
        **_word_analyzer(step),
        "binary": bool(step.binary),
        "vocabulary": _vocabulary(step),
        **_tfidf_weights(step, "TfidfVectorizer"),
    }


@register("TfidfTransformer")
def _tfidf_transformer(step):
    return {"type": "TfidfTransformer", **_tfidf_weights(step, "TfidfTransformer")}


# ---------------------------------------------------------------------------
# Naive Bayes
# ---------------------------------------------------------------------------


@register("GaussianNB")
def _gaussian_nb(step):
    n = len(step.classes_)
    # Computed as GaussianNB._joint_log_likelihood computes them, per class.
    log_prior = [float(np.log(step.class_prior_[i])) for i in range(n)]
    norm = [float(-0.5 * np.sum(np.log(2.0 * np.pi * step.var_[i, :]))) for i in range(n)]
    return {
        "type": "GaussianNB",
        "class_log_prior": _floats(log_prior, "GaussianNB log class_prior_"),
        "norm": _floats(norm, "GaussianNB normalisation"),
        "theta": [_floats(r, "GaussianNB.theta_") for r in step.theta_],
        "var": [_floats(r, "GaussianNB.var_") for r in step.var_],
    }


@register("CategoricalNB")
def _categorical_nb(step):
    # feature_log_prob_[j]: classes by the feature's categories.
    return {
        "type": "CategoricalNB",
        "class_log_prior": _floats(step.class_log_prior_, "CategoricalNB.class_log_prior_"),
        "feature_log_prob": [
            [_floats(row, f"CategoricalNB.feature_log_prob_[{j}]") for row in np.asarray(f)]
            for j, f in enumerate(step.feature_log_prob_)
        ],
    }


@register("IsotonicRegression")
def _isotonic_regression(step):
    x = np.asarray(step.X_thresholds_)
    if x.dtype != np.float64:
        raise ExportError(f"IsotonicRegression was fitted on {x.dtype} values; the runtime takes float64 ones")
    doc = {
        "type": "IsotonicRegression",
        "x": _floats(x, "IsotonicRegression.X_thresholds_"),
        "y": _floats(step.y_thresholds_, "IsotonicRegression.y_thresholds_"),
        "out_of_bounds": step.out_of_bounds,
    }
    if step.out_of_bounds == "clip":
        doc["low"] = _float(step.X_min_, "IsotonicRegression.X_min_")
        doc["high"] = _float(step.X_max_, "IsotonicRegression.X_max_")
    return doc


@register("MultinomialNB", "BernoulliNB", "ComplementNB")
def _discrete_nb(step):
    name = type(step).__name__
    flp = np.asarray(step.feature_log_prob_)
    binarize = None
    if name == "BernoulliNB":
        # As BernoulliNB._joint_log_likelihood computes them.
        neg_prob = np.log(1 - np.exp(flp))
        coef = flp - neg_prob
        intercept = step.class_log_prior_ + neg_prob.sum(axis=1)
        if step.binarize is not None:
            binarize = _float(step.binarize, "BernoulliNB.binarize")
    elif name == "ComplementNB":
        coef = flp
        intercept = step.class_log_prior_ if len(step.classes_) == 1 else np.zeros(len(step.classes_))
    else:
        coef = flp
        intercept = step.class_log_prior_
    return {
        "type": name,
        "coef": [_floats(r, f"{name} coefficients") for r in coef],
        "intercept": _floats(intercept, f"{name} intercept"),
        "binarize": binarize,
    }


# ---------------------------------------------------------------------------
# Nearest neighbours: the stored training points and what each one votes for
# or predicts. The runtime searches them by brute force, whatever algorithm
# sklearn used.
# ---------------------------------------------------------------------------

_METRICS = {
    "euclidean": "euclidean", "l2": "euclidean",
    "manhattan": "manhattan", "l1": "manhattan", "cityblock": "manhattan",
    "chebyshev": "chebyshev", "infinity": "chebyshev",
    "minkowski": "minkowski",
    "cosine": "cosine",
}


def _neighbors_base(step):
    name = type(step).__name__
    weights = getattr(step, "weights", "uniform") or "uniform"
    if callable(weights) or weights not in ("uniform", "distance"):
        raise ExportError(f"{name}(weights={step.weights!r}) is not supported: use 'uniform' or 'distance'")
    metric = step.effective_metric_
    params = {k: v for k, v in (step.effective_metric_params_ or {}).items() if v is not None}
    if callable(metric) or metric not in _METRICS:
        raise ExportError(
            f"{name}(metric={step.metric!r}) is not supported: use 'euclidean', 'manhattan', 'chebyshev', "
            "'minkowski' or 'cosine'"
        )
    metric = _METRICS[metric]
    p = params.pop("p", None)
    if metric == "minkowski":
        if p is None:
            p = step.p
        if p == 1:
            metric = "manhattan"
        elif p == 2:
            metric = "euclidean"
        elif math.isinf(p):
            metric = "chebyshev"
    if metric == "minkowski" and not p >= 1:
        raise ExportError(f"{name}(p={p!r}) is not supported: Minkowski distances need p >= 1")
    if params:
        raise ExportError(f"{name}(metric_params={step.metric_params!r}) is not supported (no weighted metrics)")
    if sp.issparse(step._fit_X):
        raise ExportError(f"{name} fitted on a sparse matrix is not supported: fit it on a dense array")
    if np.asarray(step._fit_X).dtype != np.float64:
        raise ExportError(
            f"{name} fitted on {np.asarray(step._fit_X).dtype} data is not supported: fit it on float64 "
            "(sklearn computes its distances in that type)"
        )
    doc = {
        "type": name,
        "points": [_floats(r, f"{name} training points") for r in step._fit_X],
        "metric": metric,
    }
    if name not in ("LocalOutlierFactor", "NearestNeighbors"):
        doc["weights"] = weights
    if metric == "minkowski":
        doc["p"] = _float(p, f"{name}.p")
    if hasattr(step, "radius") and name.startswith("Radius"):
        doc["radius"] = _float(step.radius, f"{name}.radius")
    elif name == "LocalOutlierFactor":
        doc["n_neighbors"] = int(step.n_neighbors_)  # n_neighbors, at most n_samples - 1
    else:
        n = len(step._fit_X)
        if step.n_neighbors > n:
            raise ExportError(f"{name}(n_neighbors={step.n_neighbors}) asks for more neighbours than its {n} points")
        doc["n_neighbors"] = int(step.n_neighbors)
    return doc


@register("KNeighborsTransformer", "RadiusNeighborsTransformer")
def _neighbors_transformer(step):
    # transform: kneighbors_graph (n_neighbors, plus one in "distance" mode)
    # or radius_neighbors_graph, written out densely: a column per point.
    doc = _neighbors_base(step)
    doc["mode"] = step.mode
    if type(step).__name__ == "KNeighborsTransformer" and step.mode == "distance":
        n = len(step._fit_X)
        if step.n_neighbors + 1 > n:
            raise ExportError(
                f"KNeighborsTransformer(n_neighbors={step.n_neighbors}, mode='distance') asks for "
                f"{step.n_neighbors + 1} neighbours of its {n} points"
            )
        doc["n_neighbors"] = int(step.n_neighbors) + 1
    return doc


def _search_of(step, name):
    # The neighbour search a manifold step runs on new rows: its nbrs_, with
    # its own n_neighbors (or, for Isomap, radius).
    nbrs = step.nbrs_
    radius = getattr(step, "n_neighbors", 0) is None
    if radius:
        nbrs = copy.copy(nbrs)
        nbrs.n_neighbors = 1
    doc = _neighbors_base(nbrs)
    doc["type"] = name
    if radius:
        doc["n_neighbors"] = None
        doc["radius"] = _float(step.radius, f"{name}.radius")
    else:
        doc.pop("radius", None)
        doc["n_neighbors"] = int(step.n_neighbors)
    return doc


@register("Isomap")
def _isomap(step):
    # transform: neighbours, G[j] = min over them of dist_matrix_[i, j] + d_i,
    # G = -G**2 / 2, into kernel_pca_ (precomputed kernel; its centring and
    # scaled eigenvectors, as for KernelPCA).
    doc = _search_of(step, "Isomap")
    kpca = step.kernel_pca_
    non_zeros = np.flatnonzero(kpca.eigenvalues_)
    scaled = np.zeros_like(kpca.eigenvectors_)
    scaled[:, non_zeros] = kpca.eigenvectors_[:, non_zeros] / np.sqrt(kpca.eigenvalues_[non_zeros])
    doc.update({
        "geodesic": _matrix(step.dist_matrix_, "Isomap.dist_matrix_", "Isomap"),
        "center": {
            "fit_rows": _floats(kpca._centerer.K_fit_rows_, "Isomap K_fit_rows_"),
            "fit_all": _float(kpca._centerer.K_fit_all_, "Isomap K_fit_all_"),
        },
        "maps": [{"weights": _matrix(scaled.T, "Isomap eigenvectors_", "Isomap"), "offset": None}],
    })
    return doc


@register("LocallyLinearEmbedding")
def _locally_linear_embedding(step):
    # transform: the k nearest training points, barycenter_weights (reg),
    # then embedding_[neighbours].T @ weights. Every method embeds new rows
    # this way.
    doc = _search_of(step, "LocallyLinearEmbedding")
    doc["reg"] = _float(step.reg, "LocallyLinearEmbedding.reg")
    doc["embedding"] = _matrix(step.embedding_, "LocallyLinearEmbedding.embedding_", "LocallyLinearEmbedding")
    return doc


@register("NearestCentroid")
def _nearest_centroid(step):
    # predict takes the nearest centroid when the priors are uniform (as
    # np.isclose decides in NearestCentroid.predict), else the largest score.
    metric = step.metric
    if metric not in ("euclidean", "manhattan"):
        raise ExportError(f"NearestCentroid metric={metric!r} isn't supported (euclidean and manhattan are)")
    prior = np.asarray(step.class_prior_, dtype=float)
    return {
        "type": "NearestCentroid",
        "metric": metric,
        "centroids": [_floats(c, "NearestCentroid.centroids_") for c in np.asarray(step.centroids_, dtype=float)],
        "std": _floats(step.within_class_std_dev_, "NearestCentroid.within_class_std_dev_"),
        "class_prior": _floats(prior, "NearestCentroid.class_prior_"),
        "uniform": bool(np.isclose(prior, 1 / len(step.classes_)).all()),
    }


@register("KNeighborsClassifier", "RadiusNeighborsClassifier")
def _neighbors_classifier(step, output=None):
    name = type(step).__name__
    if output is None and step.outputs_2d_:
        return _per_output(step, np.asarray(step._y).shape[1], _neighbors_classifier)
    k = output or 0
    classes = step.classes_[k] if output is not None else step.classes_
    doc = _neighbors_base(step)
    y = np.asarray(step._y)
    doc["labels"] = [int(c) for c in (y[:, k] if output is not None else y.reshape(-1))]
    if name == "RadiusNeighborsClassifier":
        outlier = step.outlier_label_[k] if step.outlier_label_ is not None else None
        if outlier is None:
            doc["outlier_class"] = None
        else:
            matches = np.flatnonzero(classes == outlier)
            if matches.size != 1:
                raise ExportError(
                    f"{name}(outlier_label={step.outlier_label!r}) is not one of the classes: the runtime "
                    "predicts classes only"
                )
            doc["outlier_class"] = int(matches[0])
    return doc


@register("KNeighborsRegressor", "RadiusNeighborsRegressor")
def _neighbors_regressor(step):
    name = type(step).__name__
    y = np.asarray(step._y)
    if y.ndim > 1:
        raise ExportError(f"{name} fitted on several targets (or a 2-D y) is not supported: fit it on a 1-D y")
    _float64_coef(step, y)  # a float32 y: scikit-learn averages in float32
    doc = _neighbors_base(step)
    doc["targets"] = _floats(y, f"{name} training targets")
    return doc


@register("LocalOutlierFactor")
def _local_outlier_factor(step):
    if not step.novelty:
        raise ExportError(
            "LocalOutlierFactor(novelty=False) has no predict for new rows: fit it with novelty=True "
            "(scikit-learn's fit_predict labels only the training data)"
        )
    doc = _neighbors_base(step)
    k = step.n_neighbors_
    # Each training point's distance to its k-th neighbour and its local
    # reachability density, as fit() computed them.
    doc["k_distance"] = _floats(np.asarray(step._distances_fit_X_)[:, k - 1], "LocalOutlierFactor k-distances")
    doc["lrd"] = _floats(step._lrd, "LocalOutlierFactor local reachability densities")
    doc["offset"] = _float(step.offset_, "LocalOutlierFactor.offset_")
    return doc


@register("NearestNeighbors")
def _nearest_neighbors(step):
    doc = _neighbors_base(step)
    # For radius_neighbors; runtimes before it ignore the field.
    doc["radius"] = _float(step.radius, "NearestNeighbors.radius")
    return doc


# ---------------------------------------------------------------------------
# Kernel SVMs: the support vectors and libsvm's fitted coefficients, as
# sklearn passes them to libsvm at predict time (rho is -_intercept_).
# ---------------------------------------------------------------------------


def _svm_base(step):
    name = type(step).__name__
    kernel = step.kernel
    if callable(kernel) or kernel not in ("linear", "poly", "rbf", "sigmoid"):
        raise ExportError(
            f"{name}(kernel={kernel!r}) is not supported: use 'linear', 'poly', 'rbf' or 'sigmoid'"
        )
    if step._sparse:
        raise ExportError(f"{name} fitted on a sparse matrix is not supported: fit it on a dense array")
    sv = np.asarray(step.support_vectors_)
    if len(sv) == 0:
        raise ExportError(f"{name} has no support vectors")
    return {
        "type": name,
        "support_vectors": [_floats(r, f"{name}.support_vectors_") for r in sv],
        "kernel": kernel,
        "gamma": _float(step._gamma, f"{name} gamma"),
        "coef0": _float(step.coef0, f"{name}.coef0"),
        "degree": int(step.degree),
    }


@register("SVC", "NuSVC")
def _svm_classifier(step):
    name = type(step).__name__
    doc = _svm_base(step)
    doc["n_support"] = [int(n) for n in step._n_support]
    doc["dual_coef"] = [_floats(r, f"{name} dual coefficients") for r in np.asarray(step._dual_coef_)]
    doc["rho"] = _floats(-np.asarray(step._intercept_), f"{name} intercepts")
    doc["decision_function_shape"] = step.decision_function_shape
    doc["break_ties"] = bool(step.break_ties)
    # probability=True (deprecated in scikit-learn 1.9): Platt's sigmoids.
    probability = hasattr(step, "predict_proba") and len(getattr(step, "_probA", [])) > 0
    doc["prob_a"] = _floats(step._probA, f"{name} Platt A") if probability else None
    doc["prob_b"] = _floats(step._probB, f"{name} Platt B") if probability else None
    return doc


@register("SVR", "NuSVR", "OneClassSVM")
def _svm_one_output(step):
    name = type(step).__name__
    doc = _svm_base(step)
    doc["dual_coef"] = _floats(np.asarray(step._dual_coef_).reshape(-1), f"{name} dual coefficients")
    doc["rho"] = _float(-np.asarray(step._intercept_).reshape(-1)[0], f"{name} intercept")
    if name == "OneClassSVM":
        doc["offset"] = _float(step.offset_, f"{name}.offset_")
    return doc


# ---------------------------------------------------------------------------
# Multi-layer perceptrons: each layer's coefs_ (inputs x units) and
# intercepts_, and the activations.
# ---------------------------------------------------------------------------


def _mlp(step):
    name = type(step).__name__
    coefs = [np.asarray(c) for c in step.coefs_]
    if any(c.dtype != np.float64 for c in coefs):
        raise ExportError(
            f"{name} fitted on {coefs[0].dtype} data is not supported: fit it on float64 "
            "(scikit-learn keeps the weights in the input's type)"
        )
    return {
        "type": name,
        "activation": step.activation,
        "out_activation": step.out_activation_,
        "layers": [
            {
                "coef": [_floats(r, f"{name}.coefs_[{i}]") for r in c],
                "intercept": _floats(b, f"{name}.intercepts_[{i}]"),
            }
            for i, (c, b) in enumerate(zip(coefs, step.intercepts_))
        ],
    }


@register("MLPClassifier")
def _mlp_classifier(step):
    # Multilabel: a logistic unit per label (output.classes per label).
    if step._label_binarizer.y_type_ not in ("binary", "multiclass", "multilabel-indicator"):
        raise ExportError(
            f"MLPClassifier fitted on {step._label_binarizer.y_type_} targets is not supported: "
            "fit it on one column of class labels"
        )
    return _mlp(step)


@register("MLPRegressor")
def _mlp_regressor(step):
    return _mlp(step)


# XGBoost and LightGBM: the step carries the library's own model, trimmed to
# what the runtime reads (cpp/Boosters.cpp). Neither library is imported
# here: a fitted step brings its own.

_XGB_OBJECTIVES = {
    "XGBClassifier": {"binary:logistic", "multi:softprob"},
    "XGBRegressor": {
        "reg:squarederror",
        "reg:squaredlogerror",
        "reg:pseudohubererror",
        "reg:absoluteerror",
        "reg:logistic",
        "count:poisson",
        "reg:gamma",
        "reg:tweedie",
    },
}
_XGB_TREE_FIELDS = (
    "left_children",
    "right_children",
    "split_indices",
    "split_conditions",
    "default_left",
    "split_type",
    "categories",
    "categories_nodes",
    "categories_segments",
    "categories_sizes",
    "leaf_weights",  # a multi-output tree's leaf vectors (0.20)
)


def _xgb_model(model, name):
    trees = []
    for i, tree in enumerate(model["trees"]):
        out = {k: tree[k] for k in _XGB_TREE_FIELDS if k in tree}
        conditions = np.asarray(out["split_conditions"], dtype=np.float64)
        if not np.all(np.isfinite(conditions)):
            raise ExportError(f"{name} tree {i} has a split or leaf value that isn't finite")
        size = tree.get("tree_param", {}).get("size_leaf_vector")
        if size is not None:
            out["tree_param"] = {"size_leaf_vector": size}
        trees.append(out)
    doc = {"trees": trees, "tree_info": model["tree_info"]}
    parallel = model.get("gbtree_model_param", {}).get("num_parallel_tree")
    if parallel is not None:
        doc["gbtree_model_param"] = {"num_parallel_tree": parallel}
    if "weight_drop" in model:
        doc["weight_drop"] = _floats(model["weight_drop"], f"{name} weight_drop")
    return doc


@register("XGBClassifier", "XGBRegressor", "XGBRFClassifier", "XGBRFRegressor")
def _xgboost(step):
    import json

    name = type(step).__name__
    kind = "XGBClassifier" if name in ("XGBClassifier", "XGBRFClassifier") else "XGBRegressor"
    missing = getattr(step, "missing", np.nan)
    if missing is not None and not (isinstance(missing, float) and math.isnan(missing)):
        raise ExportError(f"{name} with missing={missing!r} isn't supported: only NaN marks a missing value")
    booster = step.get_booster()
    try:
        best = step.best_iteration  # set by early stopping, which predict honours
    except AttributeError:
        best = None
    if best is not None:
        booster = booster[: best + 1]
    raw = json.loads(bytes(booster.save_raw("json")))
    learner = raw["learner"]
    objective = learner["objective"]["name"]
    if objective not in _XGB_OBJECTIVES[kind]:
        allowed = ", ".join(sorted(_XGB_OBJECTIVES[kind]))
        raise ExportError(f"{name} with objective {objective!r} isn't supported (supported: {allowed})")
    lmp = learner["learner_model_param"]
    gb = learner["gradient_booster"]
    if gb["name"] == "gbtree":
        booster_doc = {"name": "gbtree", "model": _xgb_model(gb["model"], name)}
    elif gb["name"] == "dart":
        booster_doc = {"name": "dart", "gbtree": {"model": _xgb_model(gb["gbtree"]["model"], name)}}
        if "weight_drop" in gb:
            booster_doc["weight_drop"] = _floats(gb["weight_drop"], f"{name} weight_drop")
    else:
        raise ExportError(f"{name} with booster={gb['name']!r} isn't supported: use 'gbtree' or 'dart'")
    keep = ("num_feature", "num_class", "num_target", "base_score")
    return {
        "type": name,
        "booster": {
            "learner": {
                "learner_model_param": {k: lmp[k] for k in keep if k in lmp},
                "objective": {"name": objective},
                "gradient_booster": booster_doc,
            }
        },
    }


_LGBM_OBJECTIVES = {
    "LGBMClassifier": {"binary", "multiclass", "multiclassova"},
    "LGBMRegressor": {
        "regression",
        "regression_l1",
        "huber",
        "fair",
        "quantile",
        "mape",
        "poisson",
        "gamma",
        "tweedie",
        "cross_entropy",
        "cross_entropy_lambda",
    },
}
_LGBM_HEADER_KEYS = ("num_class", "num_tree_per_iteration", "max_feature_idx", "objective")
_LGBM_TREE_KEYS = (
    "num_leaves",
    "num_cat",
    "split_feature",
    "threshold",
    "decision_type",
    "left_child",
    "right_child",
    "leaf_value",
    "cat_boundaries",
    "cat_threshold",
    "is_linear",
    # linear_tree=True (0.20): each leaf's linear model.
    "leaf_const",
    "num_features",
    "leaf_features",
    "leaf_coeff",
)


def _lgbm_text(text):
    """The model text with only the lines the runtime reads."""
    out = []
    in_tree = False
    for line in text.splitlines():
        if line == "end of trees":
            out.append(line)
            break
        if line.startswith("Tree="):
            in_tree = True
            out.append(line)
            continue
        if not line:
            continue
        key, eq, _ = line.partition("=")
        if not eq:
            if not in_tree and line == "average_output":
                out.append(line)
            continue
        if key in (_LGBM_TREE_KEYS if in_tree else _LGBM_HEADER_KEYS):
            out.append(line)
    return "\n".join(out) + "\n"


@register("LGBMClassifier", "LGBMRegressor")
def _lightgbm(step):
    name = type(step).__name__
    booster = step.booster_
    # Without num_iteration, predict uses the best iteration when early
    # stopping found one, and so does model_to_string.
    text = booster.model_to_string()
    header = text.split("\nTree=", 1)[0]
    objective = ""
    for line in header.splitlines():
        if line.startswith("objective="):
            objective = line[len("objective=") :].split(" ")[0]
    if objective not in _LGBM_OBJECTIVES[name]:
        allowed = ", ".join(sorted(_LGBM_OBJECTIVES[name]))
        raise ExportError(f"{name} with objective {objective!r} isn't supported (supported: {allowed})")
    return {"type": name, "booster": _lgbm_text(text)}


def booster_categories(step):
    """A booster fitted on pandas categorical columns (0.20): each input
    column's categories, in code order, or None for a numeric column; None
    when it has none. XGBoost 3 keeps them in the model (cats); LightGBM in
    pandas_categorical, for the columns its categorical_feature names."""
    import json

    name = type(step).__name__
    if name.startswith("XGB"):
        booster = step.get_booster()
        if not any(t == "c" for t in (booster.feature_types or [])):
            return None
        model = json.loads(bytes(booster.save_raw("json")))["learner"]["gradient_booster"]
        model = model["model"] if "model" in model else model["gbtree"]["model"]
        if "cats" not in model:
            raise ExportError(
                f"{name} with categorical features needs XGBoost 3.1 or later, which keeps the training "
                "categories in the model"
            )
        out = []
        for enc in model["cats"]["enc"]:
            if "offsets" in enc:  # strings: UTF-8 bytes, split at the offsets
                data, cut = bytes(enc["values"]), enc["offsets"]
                cats = [data[cut[i] : cut[i + 1]].decode("utf-8") for i in range(len(cut) - 1)]
            else:
                cats = [v.item() if isinstance(v, np.generic) else v for v in enc["values"]]
            out.append(cats or None)
        return out
    if name.startswith("LGBM"):
        booster = step.booster_
        lists = getattr(booster, "pandas_categorical", None)
        if not lists:
            return None
        params = booster.model_to_string().split("\nparameters:\n", 1)[-1]
        found = re.search(r"^\[categorical_feature: ([0-9,]*)\]$", params, re.M)
        columns = [int(c) for c in found.group(1).split(",") if c] if found else []
        if len(columns) != len(lists):
            raise ExportError(f"{name}: can't tell which columns its pandas categories belong to")
        out = [None] * step.n_features_in_
        for j, cats in zip(columns, lists):
            out[j] = [c.item() if isinstance(c, np.generic) else c for c in cats]
        return out
    return None


def booster_encoder(step):
    """For a booster fitted on pandas categorical columns, the step that
    turns a row's category into the code the trees split on (0.20): a fitted
    ColumnTransformer with an OrdinalEncoder per categorical column (its
    categories in code order, a missing value missing) and the others passed
    through, in column order. An unknown category is an error for XGBoost, as
    XGBoost's own predict refuses it, and missing for LightGBM, as LightGBM's
    treats it. None for a booster without categories."""
    import pandas as pd
    from sklearn.compose import ColumnTransformer
    from sklearn.preprocessing import OrdinalEncoder

    per_column = booster_categories(step)
    if per_column is None:
        return None
    xgboost = type(step).__name__.startswith("XGB")
    transformers = []
    for j, cats in enumerate(per_column):
        if cats is None:
            transformers.append((f"x{j}", "passthrough", [j]))
            continue
        numeric = all(isinstance(c, numbers.Number) for c in cats)
        encoder = OrdinalEncoder(
            # A missing value: the missing category, encoded as NaN.
            categories=[np.array(list(cats) + [np.nan], dtype=np.float64 if numeric else object)],
            handle_unknown="error" if xgboost else "use_encoded_value",
            unknown_value=None if xgboost else np.nan,
            encoded_missing_value=np.nan,
            dtype=np.float64,
        )
        transformers.append((f"c{j}", encoder, [j]))
    rows = max(len(c) + 1 for c in per_column if c is not None)
    columns = {}
    for j, cats in enumerate(per_column):
        if cats is None:
            columns[j] = np.zeros(rows)
        else:
            values = list(cats) + [np.nan]
            numeric = all(isinstance(c, numbers.Number) for c in cats)  # a category column of numbers
            columns[j] = pd.Series([values[i % len(values)] for i in range(rows)],
                                   dtype=np.float64 if numeric else object)
    frame = pd.DataFrame(columns)
    names = getattr(step, "feature_names_in_", None)
    if names is not None:
        frame.columns = [str(n) for n in names]
    return ColumnTransformer(transformers, remainder="drop").fit(frame)


# CatBoost: the step carries the library's own JSON model, trimmed to what the
# runtime reads (cpp/CatBoost.cpp).

CATBOOST = ("CatBoostClassifier", "CatBoostRegressor")

_CATBOOST_LOSSES = {
    "CatBoostClassifier": {"Logloss", "CrossEntropy", "MultiClass", "MultiClassOneVsAll"},
    "CatBoostRegressor": {
        "RMSE", "MAE", "Quantile", "LogLinQuantile", "MAPE", "Lq", "Huber", "Expectile", "LogCosh", "Poisson",
        "Tweedie", "MultiRMSE", "MultiQuantile",
    },
}
_CATBOOST_FLOAT_KEYS = ("feature_index", "flat_feature_index", "borders", "has_nans", "nan_value_treatment")
_CATBOOST_CAT_KEYS = ("feature_index", "flat_feature_index", "values")
_CATBOOST_CTR_KEYS = (
    "identifier", "elements", "ctr_type", "prior_numerator", "prior_denomerator", "shift", "scale",
    "target_border_idx", "borders",
)


def _catboost_json(step):
    """The model as CatBoost's own JSON (save_model(format="json"))."""
    import json
    import os
    import tempfile

    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "model.json")
        step.save_model(path, format="json")
        with open(path, encoding="utf-8") as f:
            return json.load(f)


def _catboost_finite(value, name):
    """`value` (CatBoost's JSON) with every number checked: the file is
    strict JSON, which has no NaN or infinity."""
    if isinstance(value, dict):
        return {k: _catboost_finite(v, name) for k, v in value.items()}
    if isinstance(value, list):
        return [_catboost_finite(v, name) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        raise ExportError(f"{name}: the model holds a NaN or an infinite number, which a model file can't")
    return value


def _catboost_tree(node):
    """A non-symmetric tree without its leaf weights."""
    if "split" not in node:
        return {"value": node["value"]}
    return {"split": node["split"], "left": _catboost_tree(node["left"]), "right": _catboost_tree(node["right"])}


def catboost_categorical(step):
    """The input columns a CatBoost model reads as categories."""
    return [int(j) for j in step.get_cat_feature_indices()]


def catboost_feature_names(step):
    """A CatBoost model's column names, or None for one fitted on an array
    (CatBoost then calls them "0", "1", ...)."""
    names = [str(n) for n in (step.feature_names_ or [])]
    if not names or names == [str(j) for j in range(len(names))]:
        return None
    return names


@register(*CATBOOST)
def _catboost(step):
    name = type(step).__name__
    for what, indices in (("text", step.get_text_feature_indices()), ("embedding", step.get_embedding_feature_indices())):
        if len(indices):
            raise ExportError(f"{name} with {what} features isn't supported")
    raw = _catboost_json(step)
    try:
        loss = raw["model_info"]["params"]["loss_function"]["type"]
    except (KeyError, TypeError):
        raise ExportError(f"{name}: can't tell the model's loss function (its model_info has no params)") from None
    if loss not in _CATBOOST_LOSSES[name]:
        allowed = ", ".join(sorted(_CATBOOST_LOSSES[name]))
        raise ExportError(f"{name} with loss_function {loss!r} isn't supported (supported: {allowed})")
    if name == "CatBoostClassifier":
        threshold = step.get_probability_threshold() if hasattr(step, "get_probability_threshold") else 0.5
        if threshold != 0.5:
            raise ExportError(
                f"{name} with a probability threshold of {threshold!r} isn't supported: the runtime's predict is "
                "the class with the largest probability"
            )
    info = raw.get("features_info", {})
    if any(info.get(k) for k in ("text_features", "embedding_features", "estimated_features")):
        raise ExportError(f"{name} with text or embedding features isn't supported")
    features = {}
    if info.get("float_features"):
        features["float_features"] = [{k: f[k] for k in _CATBOOST_FLOAT_KEYS if k in f} for f in info["float_features"]]
    if info.get("categorical_features"):
        features["categorical_features"] = [
            {k: f[k] for k in _CATBOOST_CAT_KEYS if k in f} for f in info["categorical_features"]
        ]
    if info.get("ctrs"):
        features["ctrs"] = [{k: c[k] for k in _CATBOOST_CTR_KEYS if k in c} for c in info["ctrs"]]
    model = {"features_info": features}
    if "oblivious_trees" in raw:
        model["oblivious_trees"] = [
            {"splits": t.get("splits", []), "leaf_values": t["leaf_values"]} for t in raw["oblivious_trees"]
        ]
    else:
        model["trees"] = [_catboost_tree(t) for t in raw.get("trees", [])]
    if info.get("ctrs"):
        used = {c["identifier"] for c in info["ctrs"]}
        model["ctr_data"] = {k: v for k, v in (raw.get("ctr_data") or {}).items() if k in used}
    scale, bias = raw.get("scale_and_bias", [1, [0]])
    model["scale_and_bias"] = [scale, bias if isinstance(bias, list) else [bias]]
    return {"type": name, "loss": loss, "model": _catboost_finite(model, name)}


# --- 0.19: probabilistic models ---------------------------------------------


@register("GaussianMixture", "BayesianGaussianMixture")
def _gaussian_mixture(step):
    # Each component's weighted log probability: -0.5 * (d log(2 pi) +
    # |(x - mean) @ P|^2) + log det P + log_weights, P its precision's
    # Cholesky factor. BayesianGaussianMixture's log_weights carry its own
    # terms (_estimate_log_prob's degrees of freedom and mean precision).
    from scipy.special import digamma

    name = type(step).__name__
    cov = step.covariance_type
    d = step.means_.shape[1]
    log_weights = np.asarray(step._estimate_log_weights(), dtype=np.float64)
    if name == "BayesianGaussianMixture":
        dof = np.asarray(step.degrees_of_freedom_, dtype=np.float64)
        log_lambda = d * np.log(2.0) + np.sum(digamma(0.5 * (dof - np.arange(0, d)[:, np.newaxis])), 0)
        log_weights = log_weights - 0.5 * d * np.log(dof) + 0.5 * (log_lambda - d / step.mean_precision_)
    chol = step.precisions_cholesky_
    if cov == "full":
        precisions = [_matrix(c, f"{name}.precisions_cholesky_", name) for c in chol]
    elif cov == "spherical":
        precisions = _floats(chol, f"{name}.precisions_cholesky_")
    else:
        precisions = _matrix(chol, f"{name}.precisions_cholesky_", name)
    return {
        "type": name,
        "covariance_type": cov,
        "means": _matrix(step.means_, f"{name}.means_", name),
        "precisions_cholesky": precisions,
        "log_weights": _floats(log_weights, f"{name} log weights"),
    }


@register("QuadraticDiscriminantAnalysis")
def _quadratic_discriminant_analysis(step):
    # Each class: -0.5 * (|(x - mean) @ (R * S**-0.5)|^2 + sum log S) + log prior.
    name = "QuadraticDiscriminantAnalysis"
    for k, s in enumerate(step.scalings_):
        if not np.all(np.asarray(s) > 0):
            raise ExportError(
                f"{name}.scalings_[{k}] has a zero variance (collinear features in class {step.classes_[k]!r}), "
                "where scikit-learn's scores are infinite; fit it with reg_param > 0"
            )
    return {
        "type": name,
        "means": _matrix(step.means_, f"{name}.means_", name),
        "rotations": [_matrix(r, f"{name}.rotations_", name) for r in step.rotations_],
        "scalings": [_floats(s, f"{name}.scalings_") for s in step.scalings_],
        "priors": _floats(step.priors_, f"{name}.priors_"),
    }


@register("EllipticEnvelope")
def _elliptic_envelope(step):
    # score_samples = -(x - location) P (x - location); decision = that - offset.
    name = "EllipticEnvelope"
    return {
        "type": name,
        "location": _floats(step.location_, f"{name}.location_"),
        "precision": _matrix(step.get_precision(), f"{name} precision", name),
        "offset": _float(step.offset_, f"{name}.offset_"),
    }


@register("KernelRidge")
def _kernel_ridge(step):
    # predict = kernel(x, X_fit_) @ dual_coef_
    name = "KernelRidge"
    kernel = "poly" if step.kernel == "polynomial" else step.kernel
    points = step.X_fit_
    gamma = step.gamma
    if gamma is None:
        gamma = 1.0 / np.shape(points)[1]  # pairwise_kernels' default
    dual = np.asarray(step.dual_coef_)
    if dual.ndim == 1:
        dual = dual[:, np.newaxis]
    if step.kernel_params:
        raise ExportError(f"{name}(kernel_params={step.kernel_params!r}) is not supported")
    return {
        "type": name,
        **_kernel(name, kernel, gamma, step.degree, step.coef0, points),
        "dual_coef": _matrix(dual, f"{name}.dual_coef_", name),
    }


_DENSITY_METRICS = {"euclidean": "euclidean", "l2": "euclidean", "manhattan": "manhattan",
                    "cityblock": "manhattan", "l1": "manhattan", "chebyshev": "chebyshev",
                    "infinity": "chebyshev", "minkowski": "minkowski"}


@register("KernelDensity")
def _kernel_density(step):
    # score_samples = log(sum of w_i K(dist(x, point_i))) + the kernel's log
    # norm - log N, the sum over every point (rtol and atol 0).
    name = "KernelDensity"
    if step.rtol != 0 or step.atol != 0:
        raise ExportError(
            f"{name}(rtol={step.rtol!r}, atol={step.atol!r}) is not supported: its tree stops at that tolerance, "
            "in its own order; fit it with rtol=0 and atol=0 (the defaults) for the exact density"
        )
    params = dict(step.metric_params or {})
    metric = step.metric
    if callable(metric) or metric not in _DENSITY_METRICS:
        raise ExportError(
            f"{name}(metric={metric!r}) is not supported: use 'euclidean', 'manhattan', 'chebyshev' or 'minkowski'"
        )
    metric = _DENSITY_METRICS[metric]
    p = params.pop("p", 2)
    if params:
        raise ExportError(f"{name}(metric_params={step.metric_params!r}) is not supported")
    doc = {"type": name, "kernel": step.kernel, "bandwidth": _float(step.bandwidth_, f"{name}.bandwidth_")}
    if metric == "minkowski":
        if p == 1:
            metric = "manhattan"
        elif p == 2:
            metric = "euclidean"
        elif math.isinf(p):
            metric = "chebyshev"
        else:
            doc["p"] = _float(p, f"{name} p")
    tree = step.tree_
    weights = tree.sample_weight
    doc.update({
        # Which tree summed the kernels: far from the data its bounds lose
        # precision, and the runtime's selfTest() leaves those rows out.
        "tree": "ball_tree" if type(tree).__name__ == "BallTree" else "kd_tree",
        "metric": metric,
        "points": _matrix(np.asarray(tree.data), f"{name} training points", name),
        "weights": None if weights is None else _floats(np.asarray(weights), f"{name} sample weights"),
    })
    return doc


@register("LabelPropagation", "LabelSpreading")
def _label_propagation(step):
    # predict_proba: label_distributions_ weighted by rbf_kernel(X_, x), or
    # summed over x's n_neighbors nearest (knn); normalized.
    name = type(step).__name__
    dist = _matrix(step.label_distributions_, f"{name}.label_distributions_", name)
    if step.kernel == "rbf":
        doc = {"type": name, **_kernel(name, "rbf", step.gamma, 3, 1, step.X_)}
    elif step.kernel == "knn":
        doc = _neighbors_base(step.nn_fit)
        doc.pop("radius", None)
        doc.update({"type": name, "n_neighbors": int(step.n_neighbors)})
    else:
        raise ExportError(f"{name}(kernel={step.kernel!r}) is not supported: use 'rbf' or 'knn'")
    doc.update({"kernel": step.kernel, "label_distributions": dist})
    return doc


# --- 0.19 part 2: Gaussian processes and covariance estimators --------------


def _gp_kernel(kernel, name):
    """scikit-learn's kernel object as a tree of {"kind": ...}."""
    from sklearn.gaussian_process import kernels as k

    if isinstance(kernel, k.Sum):
        return {"kind": "sum", "k1": _gp_kernel(kernel.k1, name), "k2": _gp_kernel(kernel.k2, name)}
    if isinstance(kernel, k.Product):
        return {"kind": "product", "k1": _gp_kernel(kernel.k1, name), "k2": _gp_kernel(kernel.k2, name)}
    if isinstance(kernel, k.Exponentiation):
        return {"kind": "exponentiation", "kernel": _gp_kernel(kernel.kernel, name),
                "exponent": _float(kernel.exponent, f"{name} kernel exponent")}
    if isinstance(kernel, k.ConstantKernel):
        return {"kind": "constant", "constant_value": _float(kernel.constant_value, f"{name} constant_value")}
    if isinstance(kernel, k.WhiteKernel):
        return {"kind": "white", "noise_level": _float(kernel.noise_level, f"{name} noise_level")}
    if isinstance(kernel, k.DotProduct):
        return {"kind": "dot_product", "sigma_0": _float(kernel.sigma_0, f"{name} sigma_0")}
    scales = _floats(np.atleast_1d(np.asarray(getattr(kernel, "length_scale", 1.0), dtype=np.float64)),
                     f"{name} length_scale")
    # Matern is a subclass of RBF: test it first.
    if isinstance(kernel, k.Matern):
        nu = float(kernel.nu)
        if nu not in (0.5, 1.5, 2.5) and not math.isinf(nu):
            raise ExportError(
                f"{name}: Matern(nu={kernel.nu!r}) is not supported: use 0.5, 1.5, 2.5 or inf (other values need "
                "a Bessel function)"
            )
        return {"kind": "matern", "length_scale": scales, "nu": None if math.isinf(nu) else nu}
    if isinstance(kernel, k.RBF):
        return {"kind": "rbf", "length_scale": scales}
    if isinstance(kernel, k.RationalQuadratic):
        return {"kind": "rational_quadratic", "length_scale": scales,
                "alpha": _float(kernel.alpha, f"{name} alpha")}
    if isinstance(kernel, k.ExpSineSquared):
        return {"kind": "exp_sine_squared", "length_scale": scales,
                "periodicity": _float(kernel.periodicity, f"{name} periodicity")}
    raise ExportError(
        f"{name}: kernel {type(kernel).__name__} is not supported; use RBF, Matern, RationalQuadratic, "
        "ExpSineSquared, DotProduct, ConstantKernel, WhiteKernel and their sums, products and powers"
    )


def _lower_rows(L, what, name):
    """A lower-triangular factor as rows of growing length (row i: i + 1)."""
    L = np.asarray(L, dtype=np.float64)
    return [_floats(L[i, : i + 1], what) for i in range(L.shape[0])]


def _gp_points(X, name):
    if sp.issparse(X) or np.asarray(X).dtype.kind not in "fiub":
        raise ExportError(f"{name} was fitted on non-numeric or sparse data; the runtime takes dense numeric rows")
    return _matrix(np.asarray(X, dtype=np.float64), f"{name}.X_train_", name)


@register("GaussianProcessRegressor")
def _gaussian_process_regressor(step):
    # predict = y_std * (k(x, X_train_) @ alpha_) + y_mean; return_std and
    # return_cov through v = L_^-1 k(x, X_train_).
    name = "GaussianProcessRegressor"
    if not hasattr(step, "X_train_"):
        raise ExportError(f"{name} is not fitted")
    alpha = np.asarray(step.alpha_, dtype=np.float64)
    if alpha.ndim == 1:
        alpha = alpha[:, np.newaxis]
    targets = alpha.shape[1]
    y_mean = np.broadcast_to(np.asarray(step._y_train_mean, dtype=np.float64), (targets,))
    y_std = np.broadcast_to(np.asarray(step._y_train_std, dtype=np.float64), (targets,))
    return {
        "type": name,
        "kernel": _gp_kernel(step.kernel_, name),
        "points": _gp_points(step.X_train_, name),
        "alpha": _matrix(alpha, f"{name}.alpha_", name),
        "L": _lower_rows(step.L_, f"{name}.L_", name),
        "y_mean": _floats(y_mean, f"{name} y mean"),
        "y_std": _floats(y_std, f"{name} y std"),
    }


def _laplace(est, name):
    return {
        "kernel": _gp_kernel(est.kernel_, name),
        "points": _gp_points(est.X_train_, name),
        "f_weights": _floats(np.asarray(est.y_train_, dtype=np.float64) - est.pi_, f"{name} y_train_ - pi_"),
        "W_sr": _floats(est.W_sr_, f"{name}.W_sr_"),
        "L": _lower_rows(est.L_, f"{name}.L_", name),
    }


@register("GaussianProcessClassifier")
def _gaussian_process_classifier(step):
    # The Laplace approximation per binary model: one for two classes,
    # one-vs-rest for more.
    name = "GaussianProcessClassifier"
    base = step.base_estimator_
    if len(step.classes_) == 2:
        estimators = [base]
    elif step.multi_class == "one_vs_rest":
        estimators = list(base.estimators_)
    else:
        raise ExportError(
            f"{name}(multi_class={step.multi_class!r}) is not supported: one_vs_one has no predict_proba; use "
            "one_vs_rest"
        )
    return {"type": name, "estimators": [_laplace(e, name) for e in estimators]}


@register("EmpiricalCovariance", "ShrunkCovariance", "LedoitWolf", "OAS", "MinCovDet", "GraphicalLasso",
          "GraphicalLassoCV")
def _covariance(step):
    # mahalanobis = (x - location_) @ precision @ (x - location_)
    name = type(step).__name__
    return {
        "type": name,
        "location": _floats(step.location_, f"{name}.location_"),
        "precision": _matrix(step.get_precision(), f"{name} precision", name),
    }
