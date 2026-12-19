"""Linear models, GLMs, dummy models and isotonic regression (cpp/Steps.cpp)."""

import numpy as np
import scipy.sparse as sp
from ..errors import ExportError
from ._base import _float, _float64_coef, _floats, _matrix, _sklearn_before, register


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
        raise ExportError(f"TweedieRegressor link={step.link!r} isn't supported (identity or log)", reason="invalid")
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
        raise ExportError(
            f"{name}.coef_ has {coef.shape[0]} rows; expected {rows} for {n_classes} classes",
            reason="invalid",
        )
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
def _dummy_classifier(step, output=None):
    # predict and predict_proba as DummyClassifier computes them; "stratified"
    # and "uniform" draw at random, which no file can repeat. Several outputs
    # (0.22): a copy per output. Sparse output (fitted on a sparse y) gives the
    # same values, stored sparsely.
    strategy = step._strategy if hasattr(step, "_strategy") else step.strategy
    if strategy not in ("most_frequent", "prior", "constant"):
        raise ExportError(
            f"DummyClassifier strategy={strategy!r} draws at random; most_frequent, prior and constant are supported",
            reason="random",
        )
    outputs = getattr(step, "n_outputs_", 1)
    if outputs != 1 and output is None:
        from .ensembles import _per_output

        return _per_output(step, outputs, _dummy_classifier)
    probe = np.zeros((1, max(getattr(step, "n_features_in_", 1), 1)))
    proba = step.predict_proba(probe)
    label = step.predict(probe)
    label = label.toarray() if hasattr(label, "toarray") else np.asarray(label)
    if outputs != 1:
        proba, label, classes = proba[output], label[0, output], step.classes_[output]
    else:
        label, classes = label.reshape(-1)[0], step.classes_
    proba = np.asarray(proba, dtype=np.float64)[0]
    index = [k for k, c in enumerate(classes) if c == label]
    if len(index) != 1:
        raise ExportError(f"DummyClassifier predicts {label!r}, which isn't one of its classes", reason="invalid")
    return {"type": "DummyClassifier", "proba": _floats(proba, "DummyClassifier.predict_proba"), "predict": index[0]}


@register("DummyRegressor")
def _dummy_regressor(step, target=None):
    constant = np.asarray(step.constant_, dtype=np.float64).reshape(-1)
    if len(constant) > 1 and target is None:
        return _per_target(step, len(constant), _dummy_regressor)
    return {"type": "DummyRegressor", "constant": _float(constant[target or 0], "DummyRegressor.constant_")}


@register("IsotonicRegression")
def _isotonic_regression(step):
    x = np.asarray(step.X_thresholds_)
    if x.dtype != np.float64:
        raise ExportError(
            f"IsotonicRegression was fitted on {x.dtype} values; the runtime takes float64 ones",
            reason="unmatchable",
        )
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
