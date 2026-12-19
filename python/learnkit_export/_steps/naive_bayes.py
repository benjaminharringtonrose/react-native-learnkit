"""Naive Bayes (cpp/NaiveBayes.cpp)."""

import numpy as np
from ._base import _float, _floats, register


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
