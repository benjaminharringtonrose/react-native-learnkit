"""Gaussian processes and their kernels (cpp/GaussianProcess.cpp)."""

import math
import numpy as np
import scipy.sparse as sp
from ..errors import ExportError
from ._base import _float, _floats, _matrix, register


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
    if isinstance(kernel, k.PairwiseKernel):
        return _pairwise_kernel(kernel, name)
    if isinstance(kernel, k.CompoundKernel):
        raise ExportError(
            f"{name}: a CompoundKernel gives a kernel matrix per kernel, which a Gaussian process can't be fitted "
            "on", reason="invalid"
        )
    scales = _floats(np.atleast_1d(np.asarray(getattr(kernel, "length_scale", 1.0), dtype=np.float64)),
                     f"{name} length_scale")
    # Matern is a subclass of RBF: test it first.
    if isinstance(kernel, k.Matern):
        nu = float(kernel.nu)
        # Other values (0.22): through the Bessel function, up to 100.
        if not math.isinf(nu) and not 0 < nu <= 100:
            raise ExportError(
                f"{name}: Matern(nu={kernel.nu!r}) is not supported: use a nu up to 100, or inf",
                reason="limit",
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
        f"{name}: kernel {type(kernel).__name__} is a kernel class of your own, which is Python code; use "
        "scikit-learn's kernels and their sums, products and powers", reason="python_code"
    )


def _pairwise_kernel(kernel, name):
    """PairwiseKernel (0.22): pairwise_kernels with its metric and gamma;
    degree and coef0 from pairwise_kernels_kwargs, with their defaults (3
    and 1), for the kernels that take them (filter_params)."""
    from .decomposition import KERNELS

    metric = kernel.metric
    if callable(metric):
        raise ExportError(f"{name}: a PairwiseKernel with a Python function as its metric", reason="python_code")
    if metric == "polynomial":
        metric = "poly"
    if metric not in KERNELS:
        raise ExportError(f"{name}: PairwiseKernel(metric={metric!r}) is not one of pairwise_kernels' kernels",
                          reason="invalid")
    kwargs = kernel.pairwise_kernels_kwargs or {}
    degree = kwargs.get("degree", 3)
    coef0 = kwargs.get("coef0", 1)
    return {"kind": "pairwise", "metric": metric, "gamma": _float(kernel.gamma, f"{name} PairwiseKernel gamma"),
            "degree": _float(3 if degree is None else degree, f"{name} PairwiseKernel degree"),
            "coef0": _float(1 if coef0 is None else coef0, f"{name} PairwiseKernel coef0")}


def _lower_rows(L, what, name):
    """A lower-triangular factor as rows of growing length (row i: i + 1)."""
    L = np.asarray(L, dtype=np.float64)
    return [_floats(L[i, : i + 1], what) for i in range(L.shape[0])]


def _gp_points(X, name):
    if sp.issparse(X) or np.asarray(X).dtype.kind not in "fiub":
        raise ExportError(
            f"{name} was fitted on non-numeric or sparse data; the runtime takes dense numeric rows",
            reason="invalid",
        )
    return _matrix(np.asarray(X, dtype=np.float64), f"{name}.X_train_", name)


@register("GaussianProcessRegressor")
def _gaussian_process_regressor(step):
    # predict = y_std * (k(x, X_train_) @ alpha_) + y_mean; return_std and
    # return_cov through v = L_^-1 k(x, X_train_).
    name = "GaussianProcessRegressor"
    if not hasattr(step, "X_train_"):
        raise ExportError(f"{name} is not fitted", reason="invalid")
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
        # one_vs_one (0.22): a OneVsOneClassifier of the binary models, each
        # fitted on a pair of classes (0 for the first, 1 for the second),
        # voting with predict_proba[:, 1] as its confidence. scikit-learn
        # gives no predict_proba for it.
        classes = [str(c) for c in step.classes_]
        pairs = [(a, b) for i, a in enumerate(classes) for b in classes[i + 1 :]]
        members = [{"name": f"{a} vs {b}", "steps": [{"type": name, "estimators": [_laplace(e, name)]}]}
                   for (a, b), e in zip(pairs, base.estimators_)]
        return {"type": "OneVsOneClassifier", "response": "predict_proba", "estimators": members}
    return {"type": name, "estimators": [_laplace(e, name) for e in estimators]}
