"""Multi-layer perceptrons (cpp/Mlp.cpp)."""

import numpy as np
from ..errors import ExportError
from ._base import _floats, register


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
