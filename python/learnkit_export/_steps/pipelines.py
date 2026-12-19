"""Pipeline structure: unwrapping searches and wrappers, flattening, ColumnTransformer and FeatureUnion
(cpp/Encoders.cpp)."""

from ..errors import ExportError
from ._base import _float, exporter_for, register, supported_steps
from .preprocessing import TRANSFORMING_ESTIMATORS


def with_final_estimator(steps):
    """A model's steps, with an RFE or RFECV that ends them followed by its
    fitted estimator_: its predict (and the other methods) is estimator_'s on
    the columns it keeps."""
    if steps and type(steps[-1]).__name__ in ("RFE", "RFECV"):
        return list(steps) + flatten(steps[-1].estimator_)
    return list(steps)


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


def unwrapped(step):
    """What runs in place of a wrapper whose methods are its fitted
    estimator's: a search's best_estimator_, FrozenEstimator's estimator,
    RANSACRegressor's and SelfTrainingClassifier's estimator_. Wrappers
    inside wrappers are unwrapped too."""
    while True:
        name = type(step).__name__
        if name in SEARCHES:
            if not hasattr(step, "best_estimator_"):
                raise ExportError(
                    f"{name} was fitted with refit=False, so it has no best_estimator_ to export",
                    reason="not_recorded",
                )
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
                f"learnkit-export; supported steps: {', '.join(supported_steps())}", reason="python_code"
            )
        doc = fn(inner)
        if doc.get("transform", True) is None:
            raise ExportError(
                f"{owner} transformer {name!r} step {k} ({type(inner).__name__}) has no transform",
                reason="invalid",
            )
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
        raise ExportError("FeatureUnion drops every transformer, so it outputs no columns", reason="invalid")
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
