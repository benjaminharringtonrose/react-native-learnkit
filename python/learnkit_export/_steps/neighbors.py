"""Nearest neighbours, the neighbour-based transformers and manifold transforms (cpp/Neighbors.cpp,
cpp/Projections.cpp)."""

import copy
import math
import numpy as np
import scipy.sparse as sp
from ..errors import ExportError
from ._base import _float, _floats, _matrix, _refuse_float32, register
from .ensembles import _per_output
from .linear import _per_target


# ---------------------------------------------------------------------------
# Nearest neighbours: the stored training points and what each one votes for
# or predicts. The runtime searches them by brute force, whatever algorithm
# sklearn used.
# ---------------------------------------------------------------------------

_METRICS = {
    "euclidean": "euclidean", "l2": "euclidean",
    "manhattan": "manhattan", "l1": "manhattan", "cityblock": "manhattan",
    "chebyshev": "chebyshev", "infinity": "chebyshev",
    "minkowski": "minkowski", "p": "minkowski",
    "cosine": "cosine",
    "seuclidean": "seuclidean", "mahalanobis": "mahalanobis", "haversine": "haversine",
    # 0.22: the rest scikit-learn's searches take.
    **{m: m for m in ("sqeuclidean", "nan_euclidean", "correlation", "braycurtis", "canberra", "hamming", "jaccard",
                      "dice", "rogerstanimoto", "russellrao", "sokalmichener", "sokalsneath", "yule", "precomputed")},
}

# A DistanceMetric object as the metric, by its class: the name it stands for.
_METRIC_CLASSES = {
    "EuclideanDistance": "euclidean", "SEuclideanDistance": "seuclidean", "ManhattanDistance": "manhattan",
    "ChebyshevDistance": "chebyshev", "MinkowskiDistance": "minkowski", "MahalanobisDistance": "mahalanobis",
    "HaversineDistance": "haversine", "HammingDistance": "hamming", "CanberraDistance": "canberra",
    "BrayCurtisDistance": "braycurtis", "JaccardDistance": "jaccard", "DiceDistance": "dice",
    "RogersTanimotoDistance": "rogerstanimoto", "RussellRaoDistance": "russellrao",
    "SokalMichenerDistance": "sokalmichener", "SokalSneathDistance": "sokalsneath",
}


def _metric_object(name, metric, width):
    """A DistanceMetric passed as the metric: its name and parameters (the
    p, vec and mat it reports for pickling: Minkowski's p and w,
    seuclidean's V, mahalanobis's VI)."""
    kind = type(metric).__name__
    if kind == "PyFuncDistance64" or kind == "PyFuncDistance32":
        raise ExportError(f"{name}: a DistanceMetric of a Python function is Python code", reason="python_code")
    if kind.endswith("32"):
        raise ExportError(
            f"{name}: a {kind} computes its distances in float32; pass the metric's name instead",
            reason="unmatchable",
        )
    base = kind[:-2] if kind.endswith("64") else kind
    if base not in _METRIC_CLASSES:
        raise ExportError(f"{name}: {kind} is not a DistanceMetric scikit-learn's searches take", reason="invalid")
    p, vec, mat = metric.__reduce__()[2][:3]
    found = _METRIC_CLASSES[base]
    params = {}
    if found == "minkowski":
        params["p"] = float(p)
        if np.size(vec) == width and np.any(vec):
            params["w"] = np.asarray(vec, dtype=np.float64)
    elif found == "seuclidean":
        params["V"] = np.asarray(vec, dtype=np.float64)
    elif found == "mahalanobis":
        params["VI"] = np.asarray(mat, dtype=np.float64)
    return found, params


def _metric_params(name, metric, params, width):
    """seuclidean's "V" and mahalanobis's "VI" (0.22) from metric_params, as
    scikit-learn's DistanceMetric takes them (VI = inv(V)); pops them."""
    if metric == "seuclidean":
        v = params.pop("V", None)
        if v is None:
            raise ExportError(
                f"{name}(metric='seuclidean') needs metric_params={{'V': ...}}: without it scikit-learn takes the "
                "variances of each call's rows, which depend on the batch", reason="unmatchable"
            )
        return {"V": _floats(np.asarray(v, dtype=np.float64).ravel(), f"{name} V")}
    if metric == "mahalanobis":
        vi, v = params.pop("VI", None), params.pop("V", None)
        if vi is None and v is None:
            raise ExportError(
                f"{name}(metric='mahalanobis') needs metric_params with 'V' or 'VI': without them scikit-learn "
                "takes the covariance of each call's rows, which depends on the batch", reason="unmatchable"
            )
        vi = np.linalg.inv(v) if vi is None else np.asarray(vi, dtype=np.float64)
        if vi.shape != (width, width):
            raise ExportError(f"{name}: VI must be {width} x {width}", reason="invalid")
        return {"VI": [_floats(r, f"{name} VI") for r in vi]}
    if metric == "haversine" and width != 2:
        raise ExportError(
            f"{name}(metric='haversine') needs 2 columns (latitude, longitude in radians)",
            reason="invalid",
        )
    return {}


def _neighbors_base(step):
    name = type(step).__name__
    weights = getattr(step, "weights", "uniform") or "uniform"
    if callable(weights) or weights not in ("uniform", "distance"):
        raise ExportError(
            f"{name}(weights={step.weights!r}) is not supported: use 'uniform' or 'distance'",
            reason="python_code",
        )
    metric = step.effective_metric_
    params = {k: v for k, v in (step.effective_metric_params_ or {}).items() if v is not None}
    width = step.n_features_in_
    if callable(metric):
        raise ExportError(f"{name}(metric={step.metric!r}) is a Python function", reason="python_code")
    if not isinstance(metric, str):
        metric, params = _metric_object(name, metric, width)
    if metric not in _METRICS:
        raise ExportError(f"{name}(metric={step.metric!r}) is not a metric scikit-learn's searches take",
                          reason="invalid")
    metric = _METRICS[metric]
    extra = _metric_params(name, metric, params, width)
    p = params.pop("p", None)
    w = params.pop("w", None)
    if metric == "minkowski":
        if p is None:
            p = step.p
        if w is None and p == 1:
            metric = "manhattan"
        elif w is None and p == 2:
            metric = "euclidean"
        elif w is None and math.isinf(p):
            metric = "chebyshev"
    elif w is not None:
        params["w"] = w  # only Minkowski takes weights
    if params:
        raise ExportError(
            f"{name}(metric_params={step.metric_params!r}): metric {metric!r} takes no {sorted(params)}",
            reason="invalid",
        )
    # Fitted on a sparse matrix (0.22): the points written densely.
    # Fitted on float32 data (0.22): the points are exact as float64, and
    # scikit-learn computes the distances in float64. Precomputed (0.22):
    # no points; a row is its distances to the training points.
    doc = {"type": name}
    if metric != "precomputed":
        points = step._fit_X.toarray() if sp.issparse(step._fit_X) else np.asarray(step._fit_X)
        doc["points"] = [_floats(r, f"{name} training points") for r in points]
    doc.update({"metric": metric, **extra})
    if name not in ("LocalOutlierFactor", "NearestNeighbors"):
        doc["weights"] = weights
    if metric == "minkowski":
        doc["p"] = _float(p, f"{name}.p")
        if w is not None:
            w = np.asarray(w, dtype=np.float64).ravel()
            if len(w) != width or np.any(w < 0):
                raise ExportError(f"{name}: Minkowski's w must hold {width} weights of at least 0",
                                  reason="invalid")
            doc["w"] = _floats(w, f"{name} w")
    if hasattr(step, "radius") and name.startswith("Radius"):
        doc["radius"] = _float(step.radius, f"{name}.radius")
    elif name == "LocalOutlierFactor":
        doc["n_neighbors"] = int(step.n_neighbors_)  # n_neighbors, at most n_samples - 1
    else:
        n = step._fit_X.shape[0]
        if step.n_neighbors > n:
            raise ExportError(
                f"{name}(n_neighbors={step.n_neighbors}) asks for more neighbours than its {n} points",
                reason="invalid",
            )
        doc["n_neighbors"] = int(step.n_neighbors)
    return doc


@register("KNeighborsTransformer", "RadiusNeighborsTransformer")
def _neighbors_transformer(step):
    # transform: kneighbors_graph (n_neighbors, plus one in "distance" mode)
    # or radius_neighbors_graph, written out densely: a column per point.
    doc = _neighbors_base(step)
    doc["mode"] = step.mode
    if type(step).__name__ == "KNeighborsTransformer" and step.mode == "distance":
        n = step._fit_X.shape[0]
        if step.n_neighbors + 1 > n:
            raise ExportError(
                f"KNeighborsTransformer(n_neighbors={step.n_neighbors}, mode='distance') asks for "
                f"{step.n_neighbors + 1} neighbours of its {n} points", reason="invalid"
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
        raise ExportError(
            f"NearestCentroid metric={metric!r} isn't supported (euclidean and manhattan are)",
            reason="invalid",
        )
    prior = np.asarray(step.class_prior_, dtype=float)
    return {
        "type": "NearestCentroid",
        "metric": metric,
        "centroids": [_floats(c, "NearestCentroid.centroids_") for c in np.asarray(step.centroids_, dtype=float)],
        "std": _floats(step.within_class_std_dev_, "NearestCentroid.within_class_std_dev_"),
        "class_prior": _floats(prior, "NearestCentroid.class_prior_"),
        "uniform": bool(np.isclose(prior, 1 / len(step.classes_)).all()),
    }


def _plain_label(value):
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return float(value)
    return str(value)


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
            if matches.size == 1:
                doc["outlier_class"] = int(matches[0])
            else:
                # Not a class (0.22): predict gives it, so output.classes (that
                # output's, with several) ends with it (the export adds it) and
                # outlier_class points there; predict_proba (zeros for such a
                # row) isn't offered.
                doc["outlier_class"] = len(classes)
                doc["outlier_label"] = _plain_label(outlier)
    return doc


@register("KNeighborsRegressor", "RadiusNeighborsRegressor")
def _neighbors_regressor(step, target=None):
    name = type(step).__name__
    y = np.asarray(step._y)
    _refuse_float32(step, y, "scikit-learn then averages the targets in float32")
    if y.ndim > 1 and target is None:
        # Several targets (0.22): a copy per target, each averaging its own
        # column over the same neighbours.
        return _per_target(step, y.shape[1], _neighbors_regressor)
    doc = _neighbors_base(step)
    column = y[:, target] if target is not None else y.reshape(-1)
    doc["targets"] = _floats(column, f"{name} training targets")
    return doc


@register("LocalOutlierFactor")
def _local_outlier_factor(step):
    if not step.novelty:
        raise ExportError(
            "LocalOutlierFactor(novelty=False) has no predict for new rows: fit it with novelty=True "
            "(scikit-learn's fit_predict labels only the training data)", reason="training_only"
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
