"""CatBoost (cpp/CatBoost.cpp)."""

import math
from ..errors import ExportError
from ._base import register


# CatBoost: the step carries the library's own JSON model, trimmed to what the
# runtime reads (cpp/CatBoost.cpp).

CATBOOST = ("CatBoostClassifier", "CatBoostRegressor", "CatBoostRanker")

_CATBOOST_LOSSES = {
    "CatBoostClassifier": {
        "Logloss", "CrossEntropy", "MultiClass", "MultiClassOneVsAll",
        # 0.22: Focal as Logloss; multilabel (a 0/1 label per output).
        "Focal", "MultiLogloss", "MultiCrossEntropy",
    },
    "CatBoostRegressor": {
        "RMSE", "MAE", "Quantile", "LogLinQuantile", "MAPE", "Lq", "Huber", "Expectile", "LogCosh", "Poisson",
        "Tweedie", "MultiRMSE", "MultiQuantile",
        # 0.22: predict is [mean, variance], exp(2 * raw) the second.
        "RMSEWithUncertainty",
        # 0.22: predict is the raw score.
        "Cox", "SurvivalAft", "RMSPE", "MultiRMSEWithMissingValues",
    },
    # 0.22: predict is the raw score for every ranking loss.
    "CatBoostRanker": {
        "YetiRank", "YetiRankPairwise", "PairLogit", "PairLogitPairwise", "QueryRMSE", "QuerySoftMax", "LambdaMart",
        "StochasticRank",
    },
}
_CATBOOST_FLOAT_KEYS = ("feature_index", "flat_feature_index", "borders", "has_nans", "nan_value_treatment")
_CATBOOST_CAT_KEYS = ("feature_index", "flat_feature_index", "values")
_CATBOOST_CTR_KEYS = (
    "identifier", "elements", "ctr_type", "prior_numerator", "prior_denomerator", "shift", "scale",
    "target_border_idx", "borders",
)


def _catboost_json(step):
    """The model as CatBoost's own JSON (save_model(format="json"))."""
    import json
    import os
    import tempfile

    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "model.json")
        step.save_model(path, format="json")
        with open(path, encoding="utf-8") as f:
            return json.load(f)


def _catboost_finite(value, name):
    """`value` (CatBoost's JSON) with every number checked: the file is
    strict JSON, which has no NaN or infinity."""
    if isinstance(value, dict):
        return {k: _catboost_finite(v, name) for k, v in value.items()}
    if isinstance(value, list):
        return [_catboost_finite(v, name) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        raise ExportError(
            f"{name}: the model holds a NaN or an infinite number, which a model file can't",
            reason="limit",
        )
    return value


def _catboost_tree(node):
    """A non-symmetric tree without its leaf weights."""
    if "split" not in node:
        return {"value": node["value"]}
    return {"split": node["split"], "left": _catboost_tree(node["left"]), "right": _catboost_tree(node["right"])}


def catboost_labels(step):
    """A multilabel CatBoostClassifier's labels (0.22: MultiLogloss,
    MultiCrossEntropy, a 0/1 column per label), or 0."""
    if type(step).__name__ != "CatBoostClassifier":
        return 0
    loss = str(step.get_all_params().get("loss_function", "")).split(":")[0]
    if loss not in ("MultiLogloss", "MultiCrossEntropy"):
        return 0
    return len(step.get_scale_and_bias()[1])  # a bias per output


def catboost_categorical(step):
    """The input columns a CatBoost model reads as categories."""
    return [int(j) for j in step.get_cat_feature_indices()]


def catboost_feature_names(step):
    """A CatBoost model's column names, or None for one fitted on an array
    (CatBoost then calls them "0", "1", ...)."""
    names = [str(n) for n in (step.feature_names_ or [])]
    if not names or names == [str(j) for j in range(len(names))]:
        return None
    return names


@register(*CATBOOST)
def _catboost(step):
    name = type(step).__name__
    for what, indices in (("text", step.get_text_feature_indices()), ("embedding", step.get_embedding_feature_indices())):
        if len(indices):
            # CatBoost saves these models only in its binary .cbm format, not JSON.
            raise ExportError(
                f"{name} with {what} features isn't supported (CatBoost saves such a model only in its binary "
                "format, not the JSON the exporter reads)", reason="not_recorded"
            )
    raw = _catboost_json(step)
    try:
        loss = raw["model_info"]["params"]["loss_function"]["type"]
    except (KeyError, TypeError):
        raise ExportError(
            f"{name}: can't tell the model's loss function (its model_info has no params)",
            reason="not_recorded",
        ) from None
    if loss not in _CATBOOST_LOSSES[name]:
        allowed = ", ".join(sorted(_CATBOOST_LOSSES[name]))
        if loss.startswith(("PythonUserDefined", "UserPerObj", "UserQuerywise")):
            raise ExportError(
                f"{name} with a custom loss_function (an objective object) isn't supported: its predictions "
                f"come from Python code (supported: {allowed})", reason="python_code")
        # Every loss CatBoost 1.2 fits for this class is listed: another
        # comes from a newer CatBoost.
        raise ExportError(
            f"{name} with loss_function {loss!r} isn't supported: it isn't one this version of learnkit-export "
            f"knows (supported: {allowed})", reason="limit",
        )
    options = {}
    if name == "CatBoostClassifier":
        # 0.22: set_probability_threshold (predict compares the raw score with
        # its logit). Written only when set: the file is then schema_version 5.
        threshold = step.get_probability_threshold() if hasattr(step, "get_probability_threshold") else 0.5
        if threshold is not None and float(threshold) != 0.5:
            options["probability_threshold"] = float(threshold)
    info = raw.get("features_info", {})
    if any(info.get(k) for k in ("text_features", "embedding_features", "estimated_features")):
        raise ExportError(f"{name} with text or embedding features isn't supported", reason="not_recorded")
    features = {}
    if info.get("float_features"):
        features["float_features"] = [{k: f[k] for k in _CATBOOST_FLOAT_KEYS if k in f} for f in info["float_features"]]
    if info.get("categorical_features"):
        features["categorical_features"] = [
            {k: f[k] for k in _CATBOOST_CAT_KEYS if k in f} for f in info["categorical_features"]
        ]
    if info.get("ctrs"):
        features["ctrs"] = [{k: c[k] for k in _CATBOOST_CTR_KEYS if k in c} for c in info["ctrs"]]
    model = {"features_info": features}
    if "oblivious_trees" in raw:
        model["oblivious_trees"] = [
            {"splits": t.get("splits", []), "leaf_values": t["leaf_values"]} for t in raw["oblivious_trees"]
        ]
    else:
        model["trees"] = [_catboost_tree(t) for t in raw.get("trees", [])]
    if info.get("ctrs"):
        used = {c["identifier"] for c in info["ctrs"]}
        model["ctr_data"] = {k: v for k, v in (raw.get("ctr_data") or {}).items() if k in used}
    scale, bias = raw.get("scale_and_bias", [1, [0]])
    model["scale_and_bias"] = [scale, bias if isinstance(bias, list) else [bias]]
    return {"type": name, "loss": loss, **options, "model": _catboost_finite(model, name)}
