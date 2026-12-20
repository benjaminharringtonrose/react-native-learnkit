"""XGBoost and LightGBM through their scikit-learn wrappers (cpp/Boosters.cpp)."""

import math
import numbers
import re
import numpy as np
from ..errors import ExportError
from ._base import _floats, register


# XGBoost and LightGBM: the step carries the library's own model, trimmed to
# what the runtime reads (cpp/Boosters.cpp). Neither library is imported
# here: a fitted step brings its own.

_XGB_OBJECTIVES = {
    # binary:logitraw, binary:hinge and multi:softmax from 0.22, as
    # XGBClassifier gives them (predict_proba: [1 - p, p] of the hinge's
    # class, scipy's softmax of the margins; logitraw's is only the margin).
    "XGBClassifier": {"binary:logistic", "multi:softprob", "binary:logitraw", "binary:hinge", "multi:softmax"},
    "XGBRegressor": {
        "reg:squarederror",
        "reg:squaredlogerror",
        "reg:pseudohubererror",
        "reg:absoluteerror",
        "reg:logistic",
        "count:poisson",
        "reg:gamma",
        "reg:tweedie",
        # 0.22: several quantiles (an output each, sorted), and Cox's hazard
        # ratio, exp(margin). survival:aft needs label bounds the wrapper
        # can't pass, so it isn't fitted through it.
        "reg:quantileerror",
        "survival:cox",
    },
    # 0.22: predict is the ranking objective's raw score.
    "XGBRanker": {"rank:ndcg", "rank:pairwise", "rank:map"},
}
_XGB_TREE_FIELDS = (
    "left_children",
    "right_children",
    "split_indices",
    "split_conditions",
    "default_left",
    "split_type",
    "categories",
    "categories_nodes",
    "categories_segments",
    "categories_sizes",
    "leaf_weights",  # a multi-output tree's leaf vectors (0.20)
)


def _xgb_model(model, name):
    trees = []
    for i, tree in enumerate(model["trees"]):
        out = {k: tree[k] for k in _XGB_TREE_FIELDS if k in tree}
        conditions = np.asarray(out["split_conditions"], dtype=np.float64)
        if not np.all(np.isfinite(conditions)):
            raise ExportError(f"{name} tree {i} has a split or leaf value that isn't finite", reason="limit")
        size = tree.get("tree_param", {}).get("size_leaf_vector")
        if size is not None:
            out["tree_param"] = {"size_leaf_vector": size}
        trees.append(out)
    doc = {"trees": trees, "tree_info": model["tree_info"]}
    parallel = model.get("gbtree_model_param", {}).get("num_parallel_tree")
    if parallel is not None:
        doc["gbtree_model_param"] = {"num_parallel_tree": parallel}
    if "weight_drop" in model:
        doc["weight_drop"] = _floats(model["weight_drop"], f"{name} weight_drop")
    return doc


def _xgboost_version():
    import xgboost

    major, minor = xgboost.__version__.split(".")[:2]
    return int(major), int(minor)


@register("XGBClassifier", "XGBRegressor", "XGBRFClassifier", "XGBRFRegressor", "XGBRanker")
def _xgboost(step):
    import json

    name = type(step).__name__
    kind = {"XGBClassifier": "XGBClassifier", "XGBRFClassifier": "XGBClassifier", "XGBRanker": "XGBRanker"}.get(
        name, "XGBRegressor")
    # missing (0.22): a value other than NaN that marks a missing value (NaN
    # still does), compared in float32 as XGBoost compares it.
    missing = getattr(step, "missing", np.nan)
    missing = None if missing is None or math.isnan(float(missing)) else float(missing)
    if missing is not None and math.isinf(missing):
        raise ExportError(
            f"{name}(missing={missing!r}): the file holds no infinities (strict JSON)", reason="limit"
        )
    booster = step.get_booster()
    try:
        best = step.best_iteration  # set by early stopping, which predict honours
    except AttributeError:
        best = None
    if best is not None:
        booster = booster[: best + 1]
    raw = json.loads(bytes(booster.save_raw("json")))
    learner = raw["learner"]
    objective = learner["objective"]["name"]
    if objective not in _XGB_OBJECTIVES[kind]:
        allowed = ", ".join(sorted(_XGB_OBJECTIVES[kind]))
        raise ExportError(
            f"{name} with objective {objective!r} isn't supported (supported: {allowed})",
            reason="python_code",
        )
    lmp = learner["learner_model_param"]
    gb = learner["gradient_booster"]
    if gb["name"] == "gbtree":
        booster_doc = {"name": "gbtree", "model": _xgb_model(gb["model"], name)}
    elif gb["name"] == "dart":
        booster_doc = {"name": "dart", "gbtree": {"model": _xgb_model(gb["gbtree"]["model"], name)}}
        if "weight_drop" in gb:
            booster_doc["weight_drop"] = _floats(gb["weight_drop"], f"{name} weight_drop")
    elif gb["name"] == "gblinear":  # 0.22: a weight per feature per output, the biases last
        booster_doc = {"name": "gblinear", "model": {"weights": _floats(gb["model"]["weights"], f"{name} weights")}}
    else:
        raise ExportError(
            f"{name} with booster={gb['name']!r} isn't supported: use 'gbtree', 'dart' or 'gblinear'",
            reason="invalid",
        )
    keep = ("num_feature", "num_class", "num_target", "base_score")
    # 0.22: XGBClassifier's predict_proba for objectives whose booster
    # predicts classes (the runtime offers it only with this field).
    wrapped = {"probabilities": True} if objective in ("binary:hinge", "multi:softmax") else {}
    if missing is not None:
        wrapped["missing"] = missing
    # sorted_quantiles (0.23): XGBoost puts several quantiles in rising order
    # from 3.4; before that predict gives them as the trees do, and they may
    # cross. Written only for those models: the file is then schema_version 5.
    if objective == "reg:quantileerror" and int(lmp.get("num_target", "1")) > 1 and _xgboost_version() < (3, 4):
        wrapped["sorted_quantiles"] = False
    return {
        "type": name,
        **wrapped,
        "booster": {
            "learner": {
                "learner_model_param": {k: lmp[k] for k in keep if k in lmp},
                "objective": {"name": objective},
                "gradient_booster": booster_doc,
            }
        },
    }


_LGBM_OBJECTIVES = {
    "LGBMClassifier": {"binary", "multiclass", "multiclassova"},
    "LGBMRegressor": {
        "regression",
        "regression_l1",
        "huber",
        "fair",
        "quantile",
        "mape",
        "poisson",
        "gamma",
        "tweedie",
        "cross_entropy",
        "cross_entropy_lambda",
    },
    # 0.22: predict is the ranking objective's raw score.
    "LGBMRanker": {"lambdarank", "rank_xendcg"},
}
_LGBM_HEADER_KEYS = ("num_class", "num_tree_per_iteration", "max_feature_idx", "objective")
_LGBM_TREE_KEYS = (
    "num_leaves",
    "num_cat",
    "split_feature",
    "threshold",
    "decision_type",
    "left_child",
    "right_child",
    "leaf_value",
    "cat_boundaries",
    "cat_threshold",
    "is_linear",
    # linear_tree=True (0.20): each leaf's linear model.
    "leaf_const",
    "num_features",
    "leaf_features",
    "leaf_coeff",
)


def _lgbm_text(text):
    """The model text with only the lines the runtime reads."""
    out = []
    in_tree = False
    for line in text.splitlines():
        if line == "end of trees":
            out.append(line)
            break
        if line.startswith("Tree="):
            in_tree = True
            out.append(line)
            continue
        if not line:
            continue
        key, eq, _ = line.partition("=")
        if not eq:
            if not in_tree and line == "average_output":
                out.append(line)
            continue
        if key in (_LGBM_TREE_KEYS if in_tree else _LGBM_HEADER_KEYS):
            out.append(line)
    return "\n".join(out) + "\n"


@register("LGBMClassifier", "LGBMRegressor", "LGBMRanker")
def _lightgbm(step):
    name = type(step).__name__
    booster = step.booster_
    # Without num_iteration, predict uses the best iteration when early
    # stopping found one, and so does model_to_string.
    text = booster.model_to_string()
    header = text.split("\nTree=", 1)[0]
    objective = ""
    for line in header.splitlines():
        if line.startswith("objective="):
            objective = line[len("objective=") :].split(" ")[0]
    if objective not in _LGBM_OBJECTIVES[name]:
        allowed = ", ".join(sorted(_LGBM_OBJECTIVES[name]))
        raise ExportError(
            f"{name} with objective {objective!r} isn't supported (supported: {allowed})",
            reason="python_code",
        )
    return {"type": name, "booster": _lgbm_text(text)}


def booster_categories(step):
    """A booster fitted on pandas categorical columns (0.20): each input
    column's categories, in code order, or None for a numeric column; None
    when it has none. XGBoost 3 keeps them in the model (cats); LightGBM in
    pandas_categorical, for the columns its categorical_feature names."""
    import json

    name = type(step).__name__
    if name.startswith("XGB"):
        booster = step.get_booster()
        if not any(t == "c" for t in (booster.feature_types or [])):
            return None
        model = json.loads(bytes(booster.save_raw("json")))["learner"]["gradient_booster"]
        model = model["model"] if "model" in model else model["gbtree"]["model"]
        if "cats" not in model:
            raise ExportError(
                f"{name} with categorical features needs XGBoost 3.1 or later, which keeps the training "
                "categories in the model", reason="not_recorded"
            )
        out = []
        for enc in model["cats"]["enc"]:
            if "offsets" in enc:  # strings: UTF-8 bytes, split at the offsets
                data, cut = bytes(enc["values"]), enc["offsets"]
                cats = [data[cut[i] : cut[i + 1]].decode("utf-8") for i in range(len(cut) - 1)]
            else:
                cats = [v.item() if isinstance(v, np.generic) else v for v in enc["values"]]
            out.append(cats or None)
        return out
    if name.startswith("LGBM"):
        booster = step.booster_
        lists = getattr(booster, "pandas_categorical", None)
        if not lists:
            return None
        params = booster.model_to_string().split("\nparameters:\n", 1)[-1]
        found = re.search(r"^\[categorical_feature: ([0-9,]*)\]$", params, re.M)
        columns = [int(c) for c in found.group(1).split(",") if c] if found else []
        if len(columns) != len(lists):
            raise ExportError(
                f"{name}: can't tell which columns its pandas categories belong to",
                reason="not_recorded",
            )
        out = [None] * step.n_features_in_
        for j, cats in zip(columns, lists):
            out[j] = [c.item() if isinstance(c, np.generic) else c for c in cats]
        return out
    return None


def booster_encoder(step):
    """For a booster fitted on pandas categorical columns, the step that
    turns a row's category into the code the trees split on (0.20): a fitted
    ColumnTransformer with an OrdinalEncoder per categorical column (its
    categories in code order, a missing value missing) and the others passed
    through, in column order. An unknown category is an error for XGBoost, as
    XGBoost's own predict refuses it, and missing for LightGBM, as LightGBM's
    treats it. None for a booster without categories."""
    import pandas as pd
    from sklearn.compose import ColumnTransformer
    from sklearn.preprocessing import OrdinalEncoder

    per_column = booster_categories(step)
    if per_column is None:
        return None
    xgboost = type(step).__name__.startswith("XGB")
    transformers = []
    for j, cats in enumerate(per_column):
        if cats is None:
            transformers.append((f"x{j}", "passthrough", [j]))
            continue
        numeric = all(isinstance(c, numbers.Number) for c in cats)
        encoder = OrdinalEncoder(
            # A missing value: the missing category, encoded as NaN.
            categories=[np.array(list(cats) + [np.nan], dtype=np.float64 if numeric else object)],
            handle_unknown="error" if xgboost else "use_encoded_value",
            unknown_value=None if xgboost else np.nan,
            encoded_missing_value=np.nan,
            dtype=np.float64,
        )
        transformers.append((f"c{j}", encoder, [j]))
    rows = max(len(c) + 1 for c in per_column if c is not None)
    columns = {}
    for j, cats in enumerate(per_column):
        if cats is None:
            columns[j] = np.zeros(rows)
        else:
            values = list(cats) + [np.nan]
            numeric = all(isinstance(c, numbers.Number) for c in cats)  # a category column of numbers
            columns[j] = pd.Series([values[i % len(values)] for i in range(rows)],
                                   dtype=np.float64 if numeric else object)
    frame = pd.DataFrame(columns)
    names = getattr(step, "feature_names_in_", None)
    if names is not None:
        frame.columns = [str(n) for n in names]
    return ColumnTransformer(transformers, remainder="drop").fit(frame)
