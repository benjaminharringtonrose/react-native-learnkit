"""Mixtures, discriminant analysis, density, label propagation and covariance estimators
(cpp/Probabilistic.cpp)."""

import math
import numpy as np
from ..errors import ExportError
from ._base import _float, _floats, _matrix, register
from .decomposition import _kernel
from .neighbors import _metric_params, _neighbors_base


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
                "where scikit-learn's scores are infinite; fit it with reg_param > 0", reason="invalid"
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
    # kernel_params: scikit-learn passes them only to a callable kernel
    # (Python code, refused by _kernel); a named one ignores them.
    return {
        "type": name,
        **_kernel(name, kernel, gamma, step.degree, step.coef0, points),
        "dual_coef": _matrix(dual, f"{name}.dual_coef_", name),
    }


_DENSITY_METRICS = {"euclidean": "euclidean", "l2": "euclidean", "manhattan": "manhattan",
                    "cityblock": "manhattan", "l1": "manhattan", "chebyshev": "chebyshev",
                    "infinity": "chebyshev", "minkowski": "minkowski", "p": "minkowski",
                    "seuclidean": "seuclidean", "mahalanobis": "mahalanobis", "haversine": "haversine",
                    # 0.22: the ball tree's others.
                    **{m: m for m in ("braycurtis", "canberra", "hamming", "jaccard", "dice", "rogerstanimoto",
                                      "russellrao", "sokalmichener", "sokalsneath")}}


@register("KernelDensity")
def _kernel_density(step):
    # score_samples = log(sum of w_i K(dist(x, point_i))) + the kernel's log
    # norm - log N, the sum over every point (rtol and atol 0).
    name = "KernelDensity"
    if step.rtol != 0 or step.atol != 0:
        raise ExportError(
            f"{name}(rtol={step.rtol!r}, atol={step.atol!r}) is not supported: its tree stops at that tolerance, "
            "in its own order; fit it with rtol=0 and atol=0 (the defaults) for the exact density", reason="unmatchable"
        )
    params = dict(step.metric_params or {})
    metric = step.metric
    if not isinstance(metric, str) or metric not in _DENSITY_METRICS:
        raise ExportError(f"{name}(metric={metric!r}) is not a metric scikit-learn's trees take", reason="invalid")
    metric = _DENSITY_METRICS[metric]
    width = step.n_features_in_
    extra = _metric_params(name, metric, params, width)
    p = params.pop("p", 2)
    w = params.pop("w", None) if metric == "minkowski" else None
    if params:
        raise ExportError(
            f"{name}(metric_params={step.metric_params!r}): metric {metric!r} takes no {sorted(params)}",
            reason="invalid",
        )
    doc = {"type": name, "kernel": step.kernel, "bandwidth": _float(step.bandwidth_, f"{name}.bandwidth_")}
    if metric == "minkowski":
        if w is None and p == 1:
            metric = "manhattan"
        elif w is None and p == 2:
            metric = "euclidean"
        elif w is None and math.isinf(p):
            metric = "chebyshev"
        else:
            # p below 1 and weights "w" from 0.22.
            doc["p"] = _float(p, f"{name} p")
            if w is not None:
                w = np.asarray(w, dtype=np.float64).ravel()
                if len(w) != width or np.any(w < 0):
                    raise ExportError(f"{name}: Minkowski's w must hold {width} weights of at least 0",
                                      reason="invalid")
                doc["w"] = _floats(w, f"{name} w")
    tree = step.tree_
    weights = tree.sample_weight
    doc.update({
        # Which tree summed the kernels: far from the data its bounds lose
        # precision, and the runtime's selfTest() leaves those rows out.
        "tree": "ball_tree" if type(tree).__name__ == "BallTree" else "kd_tree",
        "metric": metric,
        **extra,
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
        raise ExportError(f"{name}(kernel={step.kernel!r}) is not supported: use 'rbf' or 'knn'", reason="python_code")
    doc.update({"kernel": step.kernel, "label_distributions": dist})
    return doc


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
