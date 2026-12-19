"""Kernel SVMs (cpp/Svm.cpp)."""

import numpy as np
import scipy.sparse as sp

from ..errors import ExportError
from ._base import _float, _floats, register


# ---------------------------------------------------------------------------
# Kernel SVMs: the support vectors and libsvm's fitted coefficients, as
# sklearn passes them to libsvm at predict time (rho is -_intercept_).
# ---------------------------------------------------------------------------


def _dense(values):
    return values.toarray() if sp.issparse(values) else np.asarray(values)


def _svm_base(step):
    name = type(step).__name__
    kernel = step.kernel
    if callable(kernel) or kernel not in ("linear", "poly", "rbf", "sigmoid"):
        raise ExportError(
            f"{name}(kernel={kernel!r}) is not supported: use 'linear', 'poly', 'rbf' or 'sigmoid'",
            reason="python_code",
        )
    # Fitted on a sparse matrix (0.22): the support vectors written densely.
    sv = _dense(step.support_vectors_)
    if len(sv) == 0:
        raise ExportError(f"{name} has no support vectors", reason="invalid")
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
    doc["dual_coef"] = [_floats(r, f"{name} dual coefficients") for r in _dense(step._dual_coef_)]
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
    doc["dual_coef"] = _floats(_dense(step._dual_coef_).reshape(-1), f"{name} dual coefficients")
    doc["rho"] = _float(-np.asarray(step._intercept_).reshape(-1)[0], f"{name} intercept")
    if name == "OneClassSVM":
        doc["offset"] = _float(step.offset_, f"{name}.offset_")
    return doc
