"""Steps that hold whole pipelines: voting, stacking, bagging, AdaBoost, one-vs-rest, calibration, the
multi-output wrappers and chains (cpp/Ensembles.cpp)."""

import numpy as np
from ..errors import ExportError
from ._base import _float, _floats, _sklearn_before, exporter_for, register, supported_steps
from .pipelines import flatten, unwrapped, with_final_estimator
from . import inputs  # imports this module too: names are looked up at call time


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
                                        labels=classes, outliers="label"))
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
        raise ExportError(f"{type(step).__name__}: can't match its fitted estimators to their names", reason="invalid")
    return pairs


def _nested_pipeline(owner, name, est, task, classes=None, labels=None, outliers=None):
    """A member pipeline as {"name", "steps"}. A classifier member must use
    the ensemble's encoded labels (0 to n - 1), as sklearn fits them; one
    fitted on the original `labels` (a prefit stacking member) passes only
    when the caller allows it.

    `outliers`: what the owner makes of a last RadiusNeighborsClassifier
    whose outlier_label isn't a class (0.22). "zeros": the owner reads its
    predict_proba, a row of zeros for an outlier, as scikit-learn's is.
    "label": the owner gives its label (MultiOutputClassifier). "value": the
    owner reads its predict as a number, the label itself for an outlier (a
    stacking member with stack_method "predict"). "invalid":
    scikit-learn's owner raises on it. None: the owner reads its predict,
    which the runtime doesn't give such a label through."""
    from sklearn.base import is_classifier, is_regressor

    est = _unfrozen(est)
    steps = with_final_estimator(flatten(est))
    if not steps:
        raise ExportError(f"{owner} estimator {name!r} has no steps", reason="invalid")
    docs = []
    for k, inner in enumerate(steps):
        fn = exporter_for(inner)
        if fn is None:
            raise ExportError(
                f"{owner} estimator {name!r} step {k} ({type(inner).__name__}) is not supported by learnkit-export; "
                f"supported steps: {', '.join(supported_steps())}", reason="python_code"
            )
        docs.append(fn(inner))
    if docs and "outlier_label" in docs[-1] and outliers != "label":
        label = docs[-1].pop("outlier_label")
        if outliers == "value" and (isinstance(label, bool) or not isinstance(label, (int, float))):
            outliers = "invalid"  # the final estimator can't read a string
        if outliers in ("zeros", "value"):
            # predict_proba a row of zeros for an outlier; predict refuses it,
            # or gives the label as a number.
            docs[-1]["outlier_class"] = None
            docs[-1]["outlier_zeros"] = True
            if outliers == "value":
                docs[-1]["outlier_value"] = _float(label, f"{owner} estimator {name!r} outlier_label")
        elif outliers == "invalid":
            raise ExportError(
                f"{owner} estimator {name!r}: a RadiusNeighborsClassifier's outlier_label isn't one of its classes, "
                f"which scikit-learn's {owner} can't decode either",
                reason="invalid",
            )
        else:
            raise ExportError(
                f"{owner} estimator {name!r}: a RadiusNeighborsClassifier's outlier_label isn't one of its classes, "
                f"and {owner} reads its predict as a class",
                reason="invalid",
            )
    final = steps[-1]
    if task == "classification":
        if not is_classifier(final):
            raise ExportError(
                f"{owner} estimator {name!r} ({type(final).__name__}) is not a classifier",
                reason="invalid",
            )
        got = np.asarray(final.classes_)
        encoded = len(got) == classes and np.array_equal(got, np.arange(classes))
        if not encoded and not (labels is not None and np.array_equal(got, np.asarray(labels))):
            raise ExportError(
                f"{owner} estimator {name!r} has classes {got.tolist()!r}, not the ensemble's encoded labels "
                f"0 to {classes - 1}", reason="invalid"
            )
    elif not is_regressor(final):
        raise ExportError(f"{owner} estimator {name!r} ({type(final).__name__}) is not a regressor", reason="invalid")
    return {"name": str(name), "steps": docs}


def _weights(step):
    w = step._weights_not_none
    return None if w is None else _floats(w, f"{type(step).__name__}.weights")


@register("VotingClassifier")
def _voting_classifier(step):
    # soft: argmax of np.average(probas, axis=0, weights); hard: argmax of
    # np.bincount(predictions, weights). Members were fitted on le_'s codes.
    n = len(step.classes_)
    outliers = "zeros" if step.voting == "soft" else "invalid"  # hard: np.bincount of a label it can't decode
    members = [
        _nested_pipeline("VotingClassifier", name, est, "classification", n, outliers=outliers)
        for name, est in ensemble_members(step)
    ]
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
        raise ExportError(f"{owner}: can't match stack_method_ to its estimators", reason="invalid")
    classes = len(step.classes_) if task == "classification" else None
    members = []
    for (name, est), method in zip(pairs, methods):
        # A prefit member keeps its own labels; its probabilities and scores
        # are in the same class order, but predict gives labels, not codes.
        labels = step.classes_ if task == "classification" and method != "predict" else None
        outliers = {"predict_proba": "zeros", "predict": "value"}.get(method)
        members.append(_nested_pipeline(owner, name, est, task, classes, labels, outliers=outliers))
    # The final estimator's label is decoded by the stacking's label encoder.
    final = _nested_pipeline(owner, "final_estimator", step.final_estimator_, task, classes, outliers="invalid")
    del final["name"]
    if step.passthrough and any(k == "category" for k in (inputs.input_kinds(step) or [])):
        raise ExportError(
            f"{owner} passes its input through to the final estimator, which needs numbers",
            reason="invalid",
        )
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


def _constant_member(name, est):
    """scikit-learn's _ConstantPredictor (0.22), a member whose column was
    constant in training: y_ from decision_function (and predict),
    [1 - y_, y_] from predict_proba, whatever the row. Written as a
    DummyClassifier with "decision"."""
    y = _float(np.asarray(est.y_).reshape(-1)[0], f"estimator {name!r} y_")
    return {
        "name": name,
        "steps": [{"type": "DummyClassifier", "proba": [1 - y, y], "predict": int(y > 0), "decision": y}],
    }


def _binary_response(members):
    """The score multiclass._predict_binary takes: decision_function when the
    members have it, else predict_proba's second column. A constant member
    has both, so the others decide."""
    fitted = [e for e in members if type(e).__name__ != "_ConstantPredictor"] or members
    return "decision_function" if hasattr(fitted[0], "decision_function") else "predict_proba"


@register("OneVsRestClassifier")
def _one_vs_rest(step):
    # One binary member per class (one for two classes), each fitted on 0/1.
    # sklearn scores with decision_function when the member has one, else
    # predict_proba[:, 1] (multiclass._predict_binary).
    # Multilabel: a member per label, each thresholded on its own (classes_
    # are the labels' numbers).
    members = []
    response = _binary_response(step.estimators_)
    outliers = "zeros" if response == "predict_proba" else None
    for name, est in zip([str(c) for c in step.classes_], step.estimators_):
        if type(est).__name__ == "_ConstantPredictor":
            members.append(_constant_member(name, est))
        else:
            members.append(_nested_pipeline("OneVsRestClassifier", name, est, "classification", 2, outliers=outliers))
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
    response = _binary_response(step.estimators_)
    outliers = "zeros" if response == "predict_proba" else None
    for i, est in enumerate(step.estimators_):
        if type(est).__name__ == "_ConstantPredictor":
            members.append(_constant_member(str(i), est))
            continue
        labels = np.asarray(_unfrozen(est).classes_)
        members.append(_nested_pipeline("OutputCodeClassifier", str(i), est, "classification", 2, labels=labels,
                                        outliers=outliers))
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
        raise ExportError("OneVsOneClassifier with a precomputed kernel isn't supported", reason="python_code")
    classes = [str(c) for c in step.classes_]
    pairs = [(a, b) for i, a in enumerate(classes) for b in classes[i + 1 :]]
    members = []
    for (a, b), est in zip(pairs, step.estimators_):
        if type(est).__name__ == "_ConstantPredictor" or not hasattr(est, "classes_"):
            raise ExportError(
                f"OneVsOneClassifier: the member for classes {a!r} and {b!r} isn't a classifier",
                reason="invalid",
            )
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
                f"CalibratedClassifierCV: method={method!r} isn't supported (sigmoid, isotonic and temperature are)",
                reason="invalid",
            )
        est = _unfrozen(cc.estimator)
        response = next((m for m in order if hasattr(est, m)), None)
        if response is None:
            raise ExportError(
                "CalibratedClassifierCV: the classifier has neither decision_function nor predict_proba",
                reason="invalid",
            )
        member_classes = np.asarray(est.classes_)
        if method == "temperature" and np.array_equal(member_classes, np.arange(len(outer))):
            index = np.arange(len(outer))  # fitted on the encoded labels
        else:
            index = np.searchsorted(outer, member_classes)
            if np.any(index >= len(outer)) or not np.array_equal(outer[np.minimum(index, len(outer) - 1)], member_classes):
                raise ExportError(
                    "CalibratedClassifierCV: a calibrated classifier has classes the model doesn't",
                    reason="invalid",
                )
        doc = _nested_pipeline(
            "CalibratedClassifierCV", str(k), est, "classification", len(member_classes), labels=member_classes,
            outliers="zeros" if response == "predict_proba" else None,
        )
        del doc["name"]
        doc["response"] = response
        doc["logit"] = bool(newer and response == "predict_proba" and method == "sigmoid")
        doc["classes"] = [int(i) for i in index]
        if method == "temperature":
            # softmax(beta_ * logits) over every class.
            if len(member_classes) != len(outer):
                # scikit-learn's temperature calibrator then gives that fold's
                # classes only, and averages them unaligned with the others:
                # its predict_proba has the wrong width (1.10: two columns for
                # three classes), so there is no result to repeat.
                raise ExportError(
                    "CalibratedClassifierCV(method='temperature'): a fold was fitted without every class, and "
                    "scikit-learn's predict_proba then has fewer columns than classes; use a stratified cv",
                    reason="invalid")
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


def _target_inverse(t, targets=1):
    """TransformedTargetRegressor's transformer_.inverse_transform as
    operations in sklearn's order (a scaler's values per target, with
    several)."""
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
            "can't run; supported: None, " + ", ".join(f"np.{v}" for v in known.values()), reason="python_code"
        )

    def ops(op, values):
        v = np.asarray(values, dtype=float).ravel()
        if targets > 1:
            return [{"op": op, "value": _floats(v, f"TransformedTargetRegressor {name} {op}")}]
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
    return None  # any other transformer: written as steps (_target_steps)


def _target_steps(t):
    """0.22: a target transformer other than a scaler or a numpy function (a
    PowerTransformer, QuantileTransformer, a Pipeline, ...), as the steps the
    runtime runs backwards with each one's inverse_transform."""
    from .pipelines import _branch_steps

    steps = flatten(t)
    for k, inner in enumerate(steps):
        if not hasattr(inner, "inverse_transform"):
            raise ExportError(
                f"TransformedTargetRegressor: the target's step {k} ({type(inner).__name__}) has no "
                "inverse_transform", reason="invalid")
    return _branch_steps("TransformedTargetRegressor", "transformer", steps)


@register("AdaBoostClassifier")
def _adaboost_classifier(step):
    # SAMME (scikit-learn's only algorithm from 1.6): members vote with their
    # weights; decision_function divides by estimator_weights_.sum(), written
    # as "norm" (numpy's own sum).
    classes = np.asarray(step.classes_)
    if len(classes) < 2:
        # As a model's last step, one class is written as a DummyClassifier
        # (_export.py); an ensemble's member has the ensemble's classes.
        raise ExportError("AdaBoostClassifier was fitted on one class inside an ensemble", reason="invalid")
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
        raise ExportError(
            f"{name} has {len(step.estimators_)} estimators but n_estimators={step.n_estimators}",
            reason="invalid",
        )
    targets = 1 if classifier else _regressor_targets(flatten(_unfrozen(step.estimators_[0]))[-1])
    members = []
    for i, (est, features) in enumerate(zip(step.estimators_, step.estimators_features_)):
        if classifier:
            member_classes = np.asarray(_unfrozen(est).classes_)
            doc = _nested_pipeline(name, str(i), est, "classification", len(member_classes), labels=member_classes,
                                   outliers="zeros")  # the members' predict_proba
            doc["classes"] = [int(c) for c in member_classes]
        else:
            doc = _nested_pipeline(name, str(i), est, "regression")
        doc["features"] = [int(f) for f in np.asarray(features)]
        members.append(doc)
    doc = {"type": name, "estimators": members}
    if classifier:
        doc["log_proba"] = "members" if hasattr(step.estimator_, "predict_log_proba") else "proba"
    elif targets > 1:
        doc["targets"] = targets  # 0.22: each member predicts them all
    return doc


def _regressor_targets(final):
    """How many targets a fitted regressor predicts: n_outputs_, its
    coefficients' rows, or its stored training targets' columns."""
    n = getattr(final, "n_outputs_", None)
    if n is not None:
        return int(n)
    coef = getattr(final, "coef_", None)
    if coef is not None and np.ndim(coef) == 2:
        return len(coef)
    y = getattr(final, "_y", None)
    if y is not None and np.ndim(y) == 2:
        return np.shape(y)[1]
    return 1


def _response_method(est, response_method, owner):
    """The method scikit-learn's _get_response_values picks: the first of
    `response_method` the estimator has."""
    names = ["predict_proba", "decision_function"] if response_method == "auto" else response_method
    if isinstance(names, str):
        names = [names]
    for m in names:
        if hasattr(est, m):
            if m not in ("predict_proba", "decision_function"):
                raise ExportError(f"{owner} response_method={m!r} isn't supported", reason="invalid")
            return m
    raise ExportError(f"{owner}: its estimator has none of {names}", reason="invalid")


@register("FixedThresholdClassifier", "TunedThresholdClassifierCV")
def _threshold_classifier(step):
    # predict: classes[pos] where the positive class's score (its probability,
    # or the decision, negated when the positive class is classes_[0]) is at
    # least the threshold, else the other class.
    name = type(step).__name__
    est = getattr(step, "estimator_", None) or step.estimator
    classes = list(step.classes_)
    if len(classes) != 2:
        raise ExportError(f"{name} needs a binary classifier (got {len(classes)} classes)", reason="invalid")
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
    inner = _nested_pipeline(name, "estimator", est, "classification", 2, labels=classes,
                             outliers="zeros" if response == "predict_proba" else None)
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
    # Several target columns (0.22): the regressor predicts one per target
    # (a multi-target model is written as a MultiOutputRegressor), and a
    # scaler's operations have a value per target.
    regressor = _nested_pipeline("TransformedTargetRegressor", "regressor", step.regressor_, "regression")
    del regressor["name"]
    targets = 1 if step._training_dim == 1 else int(step.transformer_.n_features_in_)
    inverse = _target_inverse(step.transformer_, targets)
    if inverse is None:
        # The regressor predicts the transformed target's columns; an older
        # runtime would ignore "transformer" (schema_version 5).
        doc = {"type": "TransformedTargetRegressor", "regressor": regressor,
               "transformer": _target_steps(step.transformer_)}
    else:
        doc = {"type": "TransformedTargetRegressor", "regressor": regressor, "inverse": inverse}
    if targets > 1:
        doc["targets"] = targets
    return doc



@register("MultiOutputRegressor")
def _multi_output_regressor(step):
    members = [_nested_pipeline("MultiOutputRegressor", n, e, "regression") for n, e in ensemble_members(step)]
    return {"type": "MultiOutputRegressor", "estimators": members}
