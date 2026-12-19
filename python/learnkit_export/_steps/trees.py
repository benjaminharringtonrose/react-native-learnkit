"""Decision trees, forests, gradient boosting and isolation forests (cpp/Trees.cpp)."""

import math
import warnings
import numpy as np
from ..errors import ExportError
from ._base import _float, _floats, register
from .ensembles import _per_output
from .linear import _per_target
from .pipelines import _column_transformer_branches, _preprocessor_steps


# ---------------------------------------------------------------------------
# Trees
# ---------------------------------------------------------------------------

# sklearn's Tree.split_kind values (scikit-learn 1.10 and later).
_SPLIT_LEAF, _SPLIT_NUMERIC, _SPLIT_BITSET, _SPLIT_HASH = -1, 0, 1, 2


def _accepts(step, value):
    """Whether the fitted step accepts `value` (NaN or inf) in every numeric
    column (categorical columns get a known category).

    Which inputs a tree model takes depends on the model and on the sklearn
    version, so the exporter asks the model itself.
    """
    X = np.full((1, step.n_features_in_), value)
    pre = getattr(step, "_preprocessor", None)
    if pre is not None:
        row = [value] * step.n_features_in_
        for _, steps, columns in _column_transformer_branches(pre):
            for k, c in enumerate(columns):
                if steps:  # the OrdinalEncoder branch
                    row[c] = steps[0].categories_[k][0]
        names = getattr(step, "feature_names_in_", None)
        if names is not None:
            import pandas as pd

            X = pd.DataFrame([row], columns=names)
        else:
            X = np.array([row], dtype=object)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            step.predict(X)
        except ValueError:
            return False
    return True


def _input_flags(step):
    return {"accepts_missing": _accepts(step, np.nan), "accepts_infinite": _accepts(step, np.inf)}


def _single_output(step):
    if getattr(step, "n_outputs_", 1) != 1:
        raise ExportError(
            f"{type(step).__name__} was fitted on {step.n_outputs_} targets; multi-output isn't supported",
            reason="not_yet",
        )


def _thresholds(values, name):
    """Split thresholds; an infinite one is written as "inf" or "-inf"."""
    values = np.asarray(values, dtype=np.float64)
    if np.isnan(values).any():
        raise ExportError(f"{name} has NaN thresholds", reason="invalid")
    return [("inf" if v > 0 else "-inf") if math.isinf(v) else float(v) for v in values.tolist()]


def _bitset_codes(words):
    """The category codes in one of sklearn's 8 x uint32 bitsets."""
    return [w * 32 + b for w, word in enumerate(np.asarray(words, dtype=np.uint32).tolist()) for b in range(32) if word >> b & 1]


def _tree(tree, values, name, keep_missing=True, position=None):
    """sklearn's tree_ arrays. `values` is (n_nodes, width); internal nodes'
    values are written as 0, since only leaves are read. `position` maps an
    input column to its place in the internal preprocessor's output."""
    left = np.asarray(tree.children_left)
    leaf = left == -1
    values = np.where(leaf[:, None], np.asarray(values, dtype=np.float64), 0.0)
    missing = np.asarray(getattr(tree, "missing_go_to_left", np.zeros(len(left))), dtype=int)
    if not keep_missing:
        missing = np.zeros_like(missing)
    feature = np.asarray(tree.feature).tolist()
    if position is not None:
        feature = [f if f < 0 else position[f] for f in feature]
    threshold = np.asarray(tree.threshold, dtype=np.float64).copy()
    doc = {
        "children_left": left.tolist(),
        "children_right": np.asarray(tree.children_right).tolist(),
        "feature": feature,
        "threshold": None,
        "missing_go_to_left": missing.tolist(),
        "value": _floats(values.reshape(-1), f"{name}.value"),
    }
    kinds = getattr(tree, "split_kind", None)
    if kinds is not None and np.isin(kinds, (_SPLIT_BITSET, _SPLIT_HASH)).any():
        bitsets = tree._left_cat_bitset
        categories = []
        for i, kind in enumerate(np.asarray(kinds).tolist()):
            if kind == _SPLIT_BITSET:
                categories.append(_bitset_codes(bitsets[i]))
            elif kind == _SPLIT_HASH:
                categories.append({"hash_seed": int(bitsets[i][0])})
            elif kind in (_SPLIT_LEAF, _SPLIT_NUMERIC):
                categories.append(None)
            else:
                raise ExportError(
                    f"{name} node {i} has split kind {kind}, which learnkit-export doesn't know",
                    reason="unmatchable",
                )
            if kind in (_SPLIT_BITSET, _SPLIT_HASH):
                threshold[i] = 0.0  # not read for a categorical split
        doc["categories"] = categories
    doc["threshold"] = _thresholds(threshold, f"{name}.threshold")
    return doc


def _class_tree(estimator, n_classes, name, output=0, **kw):
    return _tree(estimator.tree_, estimator.tree_.value[:, output, :n_classes], name, **kw)


def _value_tree(estimator, name, target=0, **kw):
    return _tree(estimator.tree_, estimator.tree_.value[:, target, :1], name, **kw)


def _with_preprocessor(pre_doc, doc):
    """A model with categorical features carries its internal ColumnTransformer
    (sklearn's `_preprocessor`) as "preprocessor", which runs as part of the
    model's step."""
    if pre_doc is not None:
        doc["preprocessor"] = pre_doc
    return doc


@register("DecisionTreeClassifier", "ExtraTreeClassifier", "RandomForestClassifier", "ExtraTreesClassifier")
def _forest_classifier(step, output=None):
    name = type(step).__name__
    if output is None and getattr(step, "n_outputs_", 1) > 1:
        return _per_output(step, step.n_outputs_, _forest_classifier)
    pre_doc, position = _preprocessor_steps(step)
    trees = getattr(step, "estimators_", [step])
    k = output or 0
    n = len(step.classes_[k]) if output is not None else len(step.classes_)
    return _with_preprocessor(
        pre_doc,
        {
            "type": name,
            **_input_flags(step),
            "trees": [_class_tree(t, n, f"{name} tree {i}", position=position, output=k) for i, t in enumerate(trees)],
        },
    )


@register("DecisionTreeRegressor", "ExtraTreeRegressor", "RandomForestRegressor", "ExtraTreesRegressor")
def _forest_regressor(step, target=None):
    name = type(step).__name__
    if target is None and getattr(step, "n_outputs_", 1) > 1:
        return _per_target(step, step.n_outputs_, _forest_regressor)
    pre_doc, position = _preprocessor_steps(step)
    trees = getattr(step, "estimators_", [step])
    return _with_preprocessor(
        pre_doc,
        {
            "type": name,
            **_input_flags(step),
            "trees": [
                _value_tree(t, f"{name} tree {i}", target=target or 0, position=position) for i, t in enumerate(trees)
            ],
        },
    )


_BOOST_PROBA = {"HalfBinomialLoss": "logistic", "ExponentialLoss": "exponential", "HalfMultinomialLoss": "softmax"}


def _boost_proba(step):
    loss = type(step._loss).__name__
    if loss not in _BOOST_PROBA:
        raise ExportError(f"{type(step).__name__} with loss {loss} isn't supported", reason="invalid")
    return _BOOST_PROBA[loss]


@register("GradientBoostingClassifier", "GradientBoostingRegressor")
def _gradient_boosting(step):
    from sklearn.dummy import DummyClassifier, DummyRegressor

    name = type(step).__name__
    constant = (isinstance(step.init_, str) and step.init_ == "zero") or type(step.init_) in (
        DummyClassifier,
        DummyRegressor,
    )
    if constant:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            init = step._raw_predict_init(np.zeros((1, step.n_features_in_), dtype=np.float32))[0]
        start = {"init": _floats(init, f"{name} init")}
    else:
        start = _init_estimator(step, name)
    doc = {
        "type": name,
        **_input_flags(step),
        **start,
        "learning_rate": _float(step.learning_rate, f"{name}.learning_rate"),
        # The stages traverse with `x <= threshold` only (NaN goes right).
        "trees": [
            [_value_tree(t, f"{name} stage {s}", keep_missing=False) for t in stage]
            for s, stage in enumerate(step.estimators_)
        ],
    }
    if hasattr(step, "classes_"):
        doc["proba"] = _boost_proba(step)
    return doc


# The loss's link (sklearn's _init_raw_predictions) by loss class.
_INIT_LINKS = {"HalfBinomialLoss": "logit", "ExponentialLoss": "half_logit", "HalfMultinomialLoss": "multinomial"}


def _init_estimator(step, name):
    """An estimator as `init` (0.22): fitted and run on the rows as float32
    (scikit-learn validates them for the trees first), its predict or
    predict_proba through the loss's link. Written without "init", which
    older runtimes require."""
    from sklearn.base import is_classifier
    from sklearn.pipeline import Pipeline

    from .ensembles import _nested_pipeline

    if isinstance(step.init_, Pipeline):
        raise ExportError(
            f"{name} with a Pipeline as init isn't supported: scikit-learn runs it on float32 rows, so its "
            "transformers compute in float32; use a single estimator", reason="not_yet"
        )
    if is_classifier(step):
        loss = type(step._loss).__name__
        if loss not in _INIT_LINKS:
            raise ExportError(f"{name} with loss {loss} and an init estimator isn't supported", reason="invalid")
        nested = _nested_pipeline(name, "init", step.init_, "classification", len(step.classes_))
        link = _INIT_LINKS[loss]
    else:
        nested = _nested_pipeline(name, "init", step.init_, "regression")
        link = "identity"  # the regression losses' identity link
    del nested["name"]
    # scikit-learn fits and runs the init estimator on the rows as float32,
    # and some compute in float32 then (GaussianNB): float32's tolerance.
    return {"init_estimator": nested, "init_link": link, "fit_dtype": "float32"}


def _hist_tree(predictor, name):
    nodes = predictor.nodes
    leaf = nodes["is_leaf"].astype(bool)
    categorical = nodes["is_categorical"].astype(bool) & ~leaf
    doc = {
        "children_left": np.where(leaf, -1, nodes["left"].astype(np.int64)).tolist(),
        "children_right": np.where(leaf, -1, nodes["right"].astype(np.int64)).tolist(),
        "feature": np.where(leaf, -2, nodes["feature_idx"].astype(np.int64)).tolist(),
        "threshold": _thresholds(np.where(leaf, -2.0, nodes["num_threshold"]), f"{name}.num_threshold"),
        "missing_go_to_left": nodes["missing_go_to_left"].astype(int).tolist(),
        "value": _floats(np.where(leaf, nodes["value"], 0.0), f"{name}.value"),
    }
    if categorical.any():
        bitsets = predictor.raw_left_cat_bitsets
        doc["categories"] = [
            _bitset_codes(bitsets[node["bitset_idx"]]) if categorical[i] else None for i, node in enumerate(nodes)
        ]
        doc["threshold"] = [0.0 if categorical[i] else t for i, t in enumerate(doc["threshold"])]
    return doc


def _known_categories(step):
    """Per column of the model's input: the category codes it saw in fitting,
    or None for a numeric column."""
    remapped = getattr(step, "_is_categorical_remapped", None)
    if remapped is None:
        return None
    known, f_idx_map = step._bin_mapper.make_known_categories_bitsets()
    return [_bitset_codes(known[f_idx_map[f]]) if is_cat else None for f, is_cat in enumerate(remapped)]


@register("HistGradientBoostingClassifier", "HistGradientBoostingRegressor")
def _hist_gradient_boosting(step):
    name = type(step).__name__
    pre_doc, _ = _preprocessor_steps(step)
    doc = {
        "type": name,
        **_input_flags(step),
        "known_categories": _known_categories(step),
        "baseline": _floats(np.asarray(step._baseline_prediction).reshape(-1), f"{name} baseline"),
        "trees": [
            [_hist_tree(p, f"{name} iteration {i}") for p in iteration] for i, iteration in enumerate(step._predictors)
        ],
    }
    if hasattr(step, "classes_"):
        doc["proba"] = _boost_proba(step)
    else:
        links = {"IdentityLink": "identity", "LogLink": "log"}
        link = type(step._loss.link).__name__
        if link not in links:
            raise ExportError(f"{name} with loss {step.loss!r} isn't supported", reason="invalid")
        doc["link"] = links[link]
    return _with_preprocessor(pre_doc, doc)


@register("IsolationForest")
def _isolation_forest(step):
    from sklearn.ensemble._iforest import _average_path_length

    name = "IsolationForest"
    trees = []
    for i, (tree, paths, averages) in enumerate(
        zip(step.estimators_, step._decision_path_lengths, step._average_path_length_per_tree)
    ):
        # The depth term sklearn adds per tree, computed as it computes it.
        depth = (np.asarray(paths, dtype=np.float64) + np.asarray(averages, dtype=np.float64)) - 1.0
        trees.append(_tree(tree.tree_, depth[:, None], f"{name} tree {i}"))
    subsample = step._max_features != step.n_features_in_
    denominator = len(step.estimators_) * _average_path_length([step._max_samples])
    return {
        "type": name,
        **_input_flags(step),
        "trees": trees,
        "features": [np.asarray(f).tolist() for f in step.estimators_features_] if subsample else None,
        "denominator": _float(denominator, f"{name} denominator"),
        "offset": _float(step.offset_, f"{name}.offset_"),
    }


@register("RandomTreesEmbedding")
def _random_trees_embedding(step):
    # transform = one_hot_encoder_.transform(apply(X)); "leaves" holds each
    # tree's categories_ (the leaves training rows reached).
    name = "RandomTreesEmbedding"
    trees = [_tree(t.tree_, np.zeros((t.tree_.node_count, 0)), f"{name} tree {i}") for i, t in enumerate(step.estimators_)]
    flags = {}
    for key, value in (("accepts_missing", np.nan), ("accepts_infinite", np.inf)):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                step.transform(np.full((1, step.n_features_in_), value))
                flags[key] = True
            except ValueError:
                flags[key] = False
    return {
        "type": name,
        **flags,
        "trees": trees,
        "leaves": [[int(v) for v in np.asarray(c)] for c in step.one_hot_encoder_.categories_],
    }
