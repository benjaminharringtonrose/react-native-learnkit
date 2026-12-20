#!/usr/bin/env python3
"""Train small XGBoost / LightGBM models and record reference predictions.

Ported from react-native-forest, whose test suite these were: models trained
with the libraries directly (not through scikit-learn), saved in their own
formats, with every objective forest ran. The C++ tests
(`learnkit_test test/format test/fixtures test/library`, or `--library DIR`)
load each one as it is and check it gives the library's predict, raw scores
and leaves.

    pip install xgboost lightgbm numpy
    python scripts/generate_library_fixtures.py [OUT_DIR]   # default test/library
"""
import json
import os

import lightgbm as lgb
import numpy as np
import xgboost as xgb

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "test", "library")
rng = np.random.default_rng(42)
N_TRAIN, N_TEST, N_FEAT = 600, 60, 6


def make_x(n, missing=0.0, cat_cols=(), zeros=0.0):
    x = rng.normal(size=(n, N_FEAT))
    for c in cat_cols:
        x[:, c] = rng.integers(0, 7, size=n)
    if zeros:
        x[rng.random(x.shape) < zeros] = 0.0
    if missing:
        x[rng.random(x.shape) < missing] = np.nan
    return x


def signal(x):
    x = np.nan_to_num(x)
    return 1.5 * x[:, 0] - 2.0 * x[:, 1] * (x[:, 2] > 0) + np.sin(x[:, 3]) + 0.3 * x[:, 4] ** 2


def labels(kind, x):
    s = signal(x) + rng.normal(scale=0.3, size=len(x))
    if kind == "reg":
        return s
    if kind == "bin":
        return (s > np.median(s)).astype(int)
    if kind == "multi":
        return np.digitize(s, np.quantile(s, [1 / 3, 2 / 3]))
    if kind == "count":
        return rng.poisson(np.exp(0.3 * np.clip(s, -3, 3)))
    if kind == "pos":
        return np.exp(0.3 * np.clip(s, -3, 3)) + 0.01
    if kind == "rank":
        return np.digitize(s, np.quantile(s, [0.25, 0.5, 0.75]))
    if kind == "prob":
        return 1 / (1 + np.exp(-s))
    raise ValueError(kind)


def jsonable(a):
    a = np.asarray(a, dtype=np.float64)
    return [[None if np.isnan(v) else float(v) for v in row] for row in a.reshape(len(a), -1)]


def write_case(name, model_file, fmt, x, pred, raw, leaf, extra=None):
    case = {
        "name": name,
        "model": model_file,
        "format": fmt,
        "input": jsonable(x),
        "predict": jsonable(pred),
        "raw": jsonable(raw),
        "leaf": jsonable(leaf),
    }
    case.update(extra or {})
    with open(os.path.join(OUT, name + ".expected.json"), "w") as f:
        json.dump(case, f)
    print("wrote", name)


def xgb_case(name, kind, params, rounds=12, missing=0.0, cat_cols=(), ext="json", groups=False, limit=None,
             censored=False):
    xtr, xte = make_x(N_TRAIN, missing, cat_cols), make_x(N_TEST, missing, cat_cols)
    y = labels(kind, xtr)
    ft = ["c" if i in cat_cols else "q" for i in range(N_FEAT)] if cat_cols else None
    dtr = xgb.DMatrix(xtr, label=y, feature_types=ft, enable_categorical=bool(cat_cols),
                      feature_names=[f"f{i}" for i in range(N_FEAT)])
    if groups:
        dtr.set_group([20] * (N_TRAIN // 20))
    if censored:  # survival:aft: interval labels, every fourth right-censored
        upper = np.array(y, dtype=np.float64)
        upper[::4] = np.inf
        dtr.set_float_info("label_lower_bound", y)
        dtr.set_float_info("label_upper_bound", upper)
    p = {"max_depth": 4, "eta": 0.3, "seed": 1, "nthread": 1}
    p.update(params)
    if cat_cols:
        p["max_cat_to_onehot"] = 1
    bst = xgb.train(p, dtr, rounds)
    model_file = f"{name}.{ext}"
    bst.save_model(os.path.join(OUT, model_file))
    dte = xgb.DMatrix(xte, feature_types=ft, enable_categorical=bool(cat_cols),
                      feature_names=[f"f{i}" for i in range(N_FEAT)])
    kw = {"iteration_range": (0, limit)} if limit else {}
    pred = bst.predict(dte, **kw)
    raw = bst.predict(dte, output_margin=True, **kw)
    leaf = bst.predict(dte, pred_leaf=True, **kw)
    write_case(name, model_file, "xgboost", xte, pred, raw, leaf, {"iterations": limit} if limit else None)


def lgb_case(name, kind, params, rounds=12, missing=0.0, cat_cols=(), zeros=0.0, groups=False, limit=None):
    xtr, xte = make_x(N_TRAIN, missing, cat_cols, zeros), make_x(N_TEST, missing, cat_cols, zeros)
    y = labels(kind, xtr)
    ds = lgb.Dataset(xtr, label=y, categorical_feature=list(cat_cols) or "auto",
                     group=[20] * (N_TRAIN // 20) if groups else None, free_raw_data=False)
    p = {"num_leaves": 15, "learning_rate": 0.2, "min_data_in_leaf": 5, "verbose": -1, "seed": 1,
         "deterministic": True, "num_threads": 1}
    p.update(params)
    bst = lgb.train(p, ds, rounds)
    model_file = f"{name}.txt"
    bst.save_model(os.path.join(OUT, model_file))
    kw = {"num_iteration": limit} if limit else {}
    pred = bst.predict(xte, **kw)
    raw = bst.predict(xte, raw_score=True, **kw)
    leaf = bst.predict(xte, pred_leaf=True, **kw)
    write_case(name, model_file, "lightgbm", xte, pred, raw, leaf, {"iterations": limit} if limit else None)


def legacy_variant(src, dst):
    """Rewrite an XGBoost 3.x JSON model into the layout older releases wrote.

    XGBoost < 3 stored base_score as a scalar string ("5E-1") and DART models
    under gradient_booster = {"name": "dart", "gbtree": {...}, "weight_drop": [...]}.
    Predictions are unchanged, so the expected outputs are reused.
    """
    with open(os.path.join(OUT, src + ".json")) as f:
        m = json.load(f)
    lmp = m["learner"]["learner_model_param"]
    lmp["base_score"] = lmp["base_score"].strip("[]")
    gb = m["learner"]["gradient_booster"]
    if "weight_drop" in gb.get("model", {}):  # XGBoost before 3.3 writes the older layout itself
        weights = gb["model"].pop("weight_drop")
        m["learner"]["gradient_booster"] = {
            "name": "dart",
            "gbtree": {"name": "gbtree", "model": gb["model"]},
            "weight_drop": weights,
        }
    for t in m["learner"]["gradient_booster"].get("model", m["learner"]["gradient_booster"].get("gbtree", {}).get("model", {}))["trees"]:
        t["default_left"] = [bool(v) for v in t["default_left"]]
    m["version"] = [1, 7, 6]
    with open(os.path.join(OUT, dst + ".json"), "w") as f:
        json.dump(m, f)
    with open(os.path.join(OUT, src + ".expected.json")) as f:
        case = json.load(f)
    case["name"], case["model"] = dst, dst + ".json"
    with open(os.path.join(OUT, dst + ".expected.json"), "w") as f:
        json.dump(case, f)
    print("wrote", dst)


def main(out=None):
    global OUT
    if out is not None:
        OUT = str(out)
    os.makedirs(OUT, exist_ok=True)
    for f in os.listdir(OUT):
        os.remove(os.path.join(OUT, f))

    xgb_case("xgb_regression", "reg", {"objective": "reg:squarederror"})
    xgb_case("xgb_regression_missing", "reg", {"objective": "reg:squarederror"}, missing=0.15)
    xgb_case("xgb_binary", "bin", {"objective": "binary:logistic"}, missing=0.1)
    xgb_case("xgb_binary_ubj", "bin", {"objective": "binary:logistic"}, missing=0.1, ext="ubj")
    xgb_case("xgb_logitraw", "bin", {"objective": "binary:logitraw"})
    xgb_case("xgb_multi_softprob", "multi", {"objective": "multi:softprob", "num_class": 3}, missing=0.1)
    xgb_case("xgb_multi_softmax", "multi", {"objective": "multi:softmax", "num_class": 3})
    xgb_case("xgb_multi_ubj", "multi", {"objective": "multi:softprob", "num_class": 3}, ext="ubj")
    xgb_case("xgb_poisson", "count", {"objective": "count:poisson"})
    xgb_case("xgb_gamma", "pos", {"objective": "reg:gamma"})
    xgb_case("xgb_tweedie", "pos", {"objective": "reg:tweedie"})
    xgb_case("xgb_absoluteerror", "reg", {"objective": "reg:absoluteerror"})
    xgb_case("xgb_reg_logistic", "prob", {"objective": "reg:logistic"})
    xgb_case("xgb_rank", "rank", {"objective": "rank:pairwise"}, groups=True)
    xgb_case("xgb_dart", "bin", {"objective": "binary:logistic", "booster": "dart", "rate_drop": 0.3,
                                 "skip_drop": 0.0}, rounds=10)
    xgb_case("xgb_random_forest", "reg", {"objective": "reg:squarederror", "num_parallel_tree": 4,
                                          "subsample": 0.7, "colsample_bynode": 0.7, "eta": 1.0}, rounds=2)
    xgb_case("xgb_categorical", "reg", {"objective": "reg:squarederror", "tree_method": "hist"},
             cat_cols=(1, 3), missing=0.1)
    legacy_variant("xgb_dart", "xgb_legacy_dart")
    legacy_variant("xgb_binary", "xgb_legacy_binary")
    xgb_case("xgb_iteration_limit", "multi", {"objective": "multi:softprob", "num_class": 3}, limit=5)

    lgb_case("lgb_regression", "reg", {"objective": "regression"})
    lgb_case("lgb_regression_missing", "reg", {"objective": "regression"}, missing=0.15)
    lgb_case("lgb_zero_as_missing", "reg", {"objective": "regression", "zero_as_missing": True},
             zeros=0.2, missing=0.05)
    lgb_case("lgb_binary", "bin", {"objective": "binary"}, missing=0.1)
    lgb_case("lgb_multiclass", "multi", {"objective": "multiclass", "num_class": 3}, missing=0.1)
    lgb_case("lgb_multiclassova", "multi", {"objective": "multiclassova", "num_class": 3})
    lgb_case("lgb_poisson", "count", {"objective": "poisson"})
    lgb_case("lgb_gamma", "pos", {"objective": "gamma"})
    lgb_case("lgb_tweedie", "pos", {"objective": "tweedie"})
    lgb_case("lgb_xentropy", "prob", {"objective": "cross_entropy"})
    lgb_case("lgb_xentlambda", "prob", {"objective": "cross_entropy_lambda"})
    lgb_case("lgb_reg_sqrt", "count", {"objective": "regression", "reg_sqrt": True})
    lgb_case("lgb_lambdarank", "rank", {"objective": "lambdarank"}, groups=True)
    lgb_case("lgb_rf", "reg", {"objective": "regression", "boosting": "rf", "bagging_freq": 1,
                               "bagging_fraction": 0.7, "feature_fraction": 0.8})
    lgb_case("lgb_dart", "bin", {"objective": "binary", "boosting": "dart", "drop_rate": 0.3})
    lgb_case("lgb_categorical", "reg", {"objective": "regression", "min_data_per_group": 5,
                                        "cat_smooth": 1.0}, cat_cols=(1, 3), missing=0.1)
    lgb_case("lgb_iteration_limit", "multi", {"objective": "multiclass", "num_class": 3}, limit=5)

    # Added later, so the cases above keep their random data.
    xgb_case("xgb_quantile", "reg", {"objective": "reg:quantileerror", "quantile_alpha": [0.2, 0.5, 0.8]})
    xgb_case("xgb_pseudohuber", "reg", {"objective": "reg:pseudohubererror"})
    xgb_case("xgb_squaredlogerror", "pos", {"objective": "reg:squaredlogerror"})
    xgb_case("xgb_hinge", "bin", {"objective": "binary:hinge"})
    xgb_case("xgb_cox", "pos", {"objective": "survival:cox"})
    xgb_case("xgb_rank_ndcg", "rank", {"objective": "rank:ndcg"}, groups=True)
    xgb_case("xgb_dropout", "bin", {"objective": "binary:logistic", "rate_drop": 0.3, "skip_drop": 0.0},
             rounds=10)
    for objective in ["regression_l1", "huber", "fair", "quantile", "mape"]:
        lgb_case(f"lgb_{objective}", "pos", {"objective": objective})
    lgb_case("lgb_xendcg", "rank", {"objective": "rank_xendcg"}, groups=True)
    lgb_case("lgb_goss", "bin", {"objective": "binary", "data_sample_strategy": "goss"})
    xgb_case("xgb_aft", "pos", {"objective": "survival:aft", "aft_loss_distribution": "normal"}, censored=True)


if __name__ == "__main__":
    import sys

    main(sys.argv[1] if len(sys.argv) > 1 else None)
