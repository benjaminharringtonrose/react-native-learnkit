"""Decompositions, projections, kernel maps and solver-based transforms (cpp/Decomposition.cpp,
cpp/Projections.cpp, cpp/Solvers.cpp)."""

import numbers
import numpy as np
from ..errors import ExportError
from ._base import _float, _floats, _matrix, _optional_floats, register
from .linear import _classifier


def _components(step, name):
    comps = np.asarray(step.components_)
    return [_floats(row, f"{name}.components_") for row in comps]


def score_samples_field(step):
    """score_samples's Gaussian (0.22: PCA, FactorAnalysis), for the last
    step of a model of transformers only (its precision is a matrix a column
    squared): mean_, get_precision() and fast_logdet() of it, as
    scikit-learn computes them on every call. None where the log-determinant
    isn't finite (scikit-learn's scores are then infinite, which the file
    can't hold). Runtimes before 0.22 ignore the field."""
    from sklearn.utils.extmath import fast_logdet

    name = type(step).__name__
    if name not in ("PCA", "FactorAnalysis"):
        return None  # IncrementalPCA has no score_samples
    precision = np.asarray(step.get_precision(), dtype=np.float64)
    log_det = float(fast_logdet(precision))
    if not np.isfinite(log_det) or not np.all(np.isfinite(precision)):
        return None
    return {
        "mean": _floats(step.mean_, f"{name}.mean_"),
        "precision": _matrix(precision, f"{name}.get_precision()", name),
        "log_det": log_det,
    }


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


KERNELS = ("linear", "poly", "rbf", "sigmoid", "cosine", "laplacian", "chi2", "additive_chi2")


def _kernel(name, kernel, gamma, degree, coef0, points):
    if not isinstance(kernel, str) or kernel not in KERNELS:
        raise ExportError(
            f"{name}(kernel={kernel!r}) is not supported; use one of {', '.join(KERNELS)} (callable and precomputed "
            "kernels can't be written to a file)", reason="python_code"
        )
    # Fitted on sparse data (0.22): _matrix writes the points densely.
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
                    "components in an order drawn from it", reason="random"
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
            f"{name}(transform_algorithm='lasso_cd') is not supported: its coordinate descent stops on a duality "
            "gap, often well short of the lasso solution, by screening and stopping rules that changed in each of "
            "scikit-learn 1.8, 1.9 and 1.10, so its codes depend on the version and can't be matched. Use "
            "'lasso_lars', which finds the lasso solution exactly", reason="unmatchable"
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
            raise ExportError(
                f"{name}(transform_n_nonzero_coefs={n}) must be from 1 to its {k} atoms",
                reason="invalid",
            )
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
    # kernel_params (0.22): the kernel's parameters, which gamma, degree and
    # coef0 override when set (Nystroem._get_kernel_params).
    params = dict(step.kernel_params or {})
    if isinstance(step.kernel, str):
        for key in ("gamma", "degree", "coef0"):
            if getattr(step, key) is not None:
                params[key] = getattr(step, key)
    unknown = sorted(set(params) - {"gamma", "degree", "coef0"})
    if unknown:
        raise ExportError(f"Nystroem(kernel_params=...): the {step.kernel!r} kernel takes no {unknown}",
                          reason="invalid")
    gamma = params.get("gamma")
    if gamma is None:
        gamma = 1.0 if step.kernel == "chi2" else 1.0 / step.n_features_in_  # chi2_kernel's default is 1
    degree = 3 if params.get("degree") is None else params["degree"]
    coef0 = 1 if params.get("coef0") is None else params["coef0"]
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
            raise ExportError(
                "AdditiveChi2Sampler needs sample_interval when sample_steps isn't 1, 2 or 3",
                reason="invalid",
            )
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
