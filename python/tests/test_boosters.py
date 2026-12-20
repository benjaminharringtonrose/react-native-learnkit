"""XGBoost, LightGBM and CatBoost."""

import subprocess
import warnings

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import load_breast_cancer, load_iris
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from learnkit_export import ExportError, build_document, export

from support import ROOT, _booster_libraries, _catboost, _runtime_checks


def test_booster_refusals():
    xgboost, lightgbm = _booster_libraries()
    X, y = load_breast_cancer(return_X_y=True)
    small = dict(n_estimators=3, max_depth=2)
    # 0.22: missing= other than NaN is written; an infinity can't be.
    doc = build_document(xgboost.XGBClassifier(missing=0.0, **small).fit(X, y))
    assert doc["steps"][-1]["missing"] == 0.0 and doc["schema_version"] == 5
    assert "missing" not in build_document(xgboost.XGBClassifier(**small).fit(X, y))["steps"][-1]
    # 0.23: XGBoost before 3.4 doesn't put several quantiles in order, and the
    # file says so (schema_version 6: an older runtime would sort them).
    from sklearn.datasets import load_diabetes

    from learnkit_export._steps import boosters

    Xd, yd = load_diabetes(return_X_y=True)
    several = xgboost.XGBRegressor(objective="reg:quantileerror", quantile_alpha=[0.1, 0.5, 0.9], **small).fit(Xd, yd)
    one = xgboost.XGBRegressor(objective="reg:quantileerror", quantile_alpha=0.5, **small).fit(Xd, yd)
    sorts = boosters._xgboost_version() >= (3, 4)
    doc = build_document(several)
    assert ("sorted_quantiles" not in doc["steps"][-1]) == sorts and doc["schema_version"] == (1 if sorts else 6)
    real = boosters._xgboost_version
    try:
        boosters._xgboost_version = lambda: (3, 3)
        old = build_document(several)
        assert old["steps"][-1]["sorted_quantiles"] is False and old["schema_version"] == 6
        assert "sorted_quantiles" not in build_document(one)["steps"][-1]  # one quantile: nothing to order
        boosters._xgboost_version = lambda: (3, 4)
        assert "sorted_quantiles" not in build_document(several)["steps"][-1]
    finally:
        boosters._xgboost_version = real
    with pytest.raises(ExportError, match="no infinities"):
        build_document(xgboost.XGBClassifier(missing=np.inf, **small).fit(X, y))
    with pytest.raises(ExportError, match="objective 'reg:squarederror' isn't supported"):
        build_document(xgboost.XGBClassifier(objective="reg:squarederror", **small).fit(X, y))
    with pytest.raises(ExportError, match="LGBMRegressor with objective 'binary' isn't supported"):
        build_document(lightgbm.LGBMRegressor(objective="binary", verbose=-1, **small).fit(X, y))


def test_booster_pandas_categories_after_other_steps(tmp_path):
    """0.22: pandas categories that reach the booster through a pandas-output
    ColumnTransformer: the coding step goes right before the booster, on the
    booster's own column names."""
    from sklearn.compose import ColumnTransformer

    xgboost, lightgbm = _booster_libraries()
    frame = pd.DataFrame({"a": pd.Categorical(["x", "y", "z"] * 40), "b": np.arange(120.0)})
    y = ((frame["a"] == "x") ^ (frame["b"] > 60)).astype(int)
    small = dict(n_estimators=4, max_depth=2)
    for booster in (xgboost.XGBClassifier(enable_categorical=True, **small),
                    lightgbm.LGBMClassifier(min_data_per_group=5, verbose=-1, **small)):
        columns = ColumnTransformer([("num", StandardScaler(), ["b"]), ("cat", "passthrough", ["a"])])
        piped = make_pipeline(columns.set_output(transform="pandas"), booster).fit(frame, y)
        doc = export(piped, tmp_path / f"{type(booster).__name__}.lk.json", sample=frame[:30])
        assert [s["type"] for s in doc["steps"]] == ["ColumnTransformer", "ColumnTransformer", type(booster).__name__]
        assert {f["name"]: f["type"] for f in doc["input"]["features"]} == {"a": "category", "b": "number"}
    _runtime_checks(tmp_path)


def test_booster_pandas_categories():
    """0.20: a booster fitted on pandas categories gets a ColumnTransformer
    in front that codes them, as the library does: XGBoost refuses an unseen
    category, LightGBM reads it as missing."""
    xgboost, lightgbm = _booster_libraries()
    frame = pd.DataFrame(
        {"n": np.arange(120.0), "plan": pd.Categorical(["pro", "free", "team"] * 40), "size": pd.Categorical([3, 1] * 60)}
    )
    y = (frame["plan"] == "pro").astype(int) + (frame["size"] == 3)
    for model, unknown_error in (
        (xgboost.XGBRegressor(enable_categorical=True, n_estimators=3, max_depth=2), True),
        (lightgbm.LGBMRegressor(n_estimators=3, verbose=-1, min_data_per_group=5), False),
    ):
        doc = build_document(model.fit(frame, y), sample=frame.iloc[:6])
        assert [s["type"] for s in doc["steps"]] == ["ColumnTransformer", type(model).__name__]
        features = doc["input"]["features"]
        assert features[0] == {"name": "n", "type": "number"}
        assert features[1] == {"name": "plan", "type": "category", "categories": ["free", "pro", "team"]}
        assert features[2]["type"] == "number"  # numbers as categories: the app passes the numbers
        ct = doc["steps"][0]
        encoders = [t["steps"][0] for t in ct["transformers"] if t["steps"]]
        assert [e["categories"][0][:-1] for e in encoders] == [["free", "pro", "team"], [1, 3]]
        assert all(e["unknown_error"] is unknown_error for e in encoders)


def test_booster_documents():
    xgboost, lightgbm = _booster_libraries()
    X, y = load_iris(return_X_y=True)
    doc = build_document(xgboost.XGBClassifier(n_estimators=4, max_depth=2).fit(X, y))
    assert doc["output"]["methods"] == ["predict", "predict_proba", "decision_function", "apply"]
    learner = doc["steps"][0]["booster"]["learner"]
    assert set(learner) == {"learner_model_param", "objective", "gradient_booster"}
    tree = learner["gradient_booster"]["model"]["trees"][0]
    assert "loss_changes" not in tree and "sum_hessian" not in tree
    # The sample's raw scores and leaves are the libraries' own.
    xgb = xgboost.XGBClassifier(n_estimators=4, max_depth=2).fit(X, y)
    outputs = build_document(xgb, sample=X[:5])["sample"]["outputs"]
    assert outputs["decision_function"] == xgb.predict(X[:5], output_margin=True).tolist()
    assert outputs["apply"] == xgb.apply(X[:5]).tolist()
    lgbm = make_pipeline(StandardScaler(), lightgbm.LGBMClassifier(n_estimators=4, verbose=-1)).fit(X, y)
    outputs = build_document(lgbm, sample=X[:5])["sample"]["outputs"]
    Xt = lgbm[0].transform(X[:5])
    assert outputs["apply"] == lgbm[-1].predict(Xt, pred_leaf=True).tolist()
    assert outputs["decision_function"] == lgbm[-1].predict(Xt, raw_score=True).tolist()
    text = build_document(lightgbm.LGBMClassifier(n_estimators=4, verbose=-1).fit(X, y))["steps"][0]["booster"]
    assert "split_gain=" not in text and "leaf_value=" in text and text.endswith("end of trees\n")


def test_boosters_export_the_early_stopping_iteration(tmp_path):
    xgboost, lightgbm = _booster_libraries()
    binary = ROOT / "build" / "test" / "learnkit_test"
    if not binary.exists():
        pytest.skip("run `npm run test:cpp` first to build the C++ tests")
    X, y = load_breast_cancer(return_X_y=True)
    fit, valid = slice(0, 400), slice(400, None)
    xgb = xgboost.XGBClassifier(n_estimators=300, learning_rate=0.5, early_stopping_rounds=3)
    xgb.fit(X[fit], y[fit], eval_set=[(X[valid], y[valid])], verbose=False)
    assert xgb.best_iteration < 299
    doc = build_document(xgb)
    assert len(doc["steps"][0]["booster"]["learner"]["gradient_booster"]["model"]["trees"]) == xgb.best_iteration + 1
    lgbm = lightgbm.LGBMClassifier(n_estimators=300, learning_rate=0.5, verbose=-1)
    lgbm.fit(X[fit], y[fit], eval_set=[(X[valid], y[valid])], callbacks=[lightgbm.early_stopping(3, verbose=False)])
    assert lgbm.best_iteration_ < 300
    assert build_document(lgbm)["steps"][0]["booster"].count("Tree=") == lgbm.best_iteration_
    export(xgb, tmp_path / "xgb.lk.json", sample=X[valid])
    export(lgbm, tmp_path / "lgbm.lk.json", sample=X[valid])
    result = subprocess.run([str(binary), "--fixtures", str(tmp_path)], capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr


def _shops(n=120, seed=0):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({
        "shop": rng.choice(["north", "south", "east"], n).astype(object),
        "floor": rng.integers(0, 4, n),
        "price": rng.gamma(2.0, 10.0, n).round(2),
    })
    y = (X["price"] > 18).astype(int) ^ (X["shop"] == "east").astype(int)
    return X, y


def test_catboost_refusals():
    catboost = _catboost()
    X, y = _shops()
    small = dict(iterations=4, depth=2, verbose=0, thread_count=1, allow_writing_files=False)
    # 0.22: Cox and the other losses export; a custom objective can't.
    doc = build_document(catboost.CatBoostRegressor(loss_function="Cox", **small).fit(X[["price"]], y + 1))
    assert doc["steps"][-1]["loss"] == "Cox"

    class Objective:
        def calc_ders_range(self, approxes, targets, weights):
            return [(t - a, -1.0) for a, t in zip(approxes, targets)]

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        custom = catboost.CatBoostRegressor(loss_function=Objective(), eval_metric="RMSE", **small)
        custom.fit(X[["price"]], y + 1)
    with pytest.raises(ExportError, match="custom loss_function") as e:
        build_document(custom)
    assert e.value.reason == "python_code"
    words = X.assign(note=np.where(y == 1, "fine thanks", "too dear by far"))
    texts = catboost.CatBoostClassifier(text_features=["note"], cat_features=["shop"], **small).fit(words, y)
    with pytest.raises(ExportError, match="CatBoostClassifier with text features isn't supported .CatBoost saves"):
        build_document(texts)


def test_catboost_threshold_and_uncertainty(tmp_path):
    """0.22: set_probability_threshold is written (and makes the file schema
    version 5, since an older runtime would ignore it); RMSEWithUncertainty
    predicts the mean and the variance and has no score."""
    catboost = _catboost()
    X, y = _shops()
    small = dict(iterations=8, depth=2, verbose=0, thread_count=1, allow_writing_files=False, cat_features=["shop"])
    moved = catboost.CatBoostClassifier(**small).fit(X, y)
    moved.set_probability_threshold(0.3)
    doc = export(moved, tmp_path / "moved.lk.json", sample=X[:40])
    assert doc["steps"][0]["probability_threshold"] == 0.3 and doc["schema_version"] == 5
    plain = build_document(catboost.CatBoostClassifier(**small).fit(X, y))
    assert "probability_threshold" not in plain["steps"][0] and plain["schema_version"] < 5
    spread = catboost.CatBoostRegressor(loss_function="RMSEWithUncertainty", **small).fit(X, X["price"])
    doc = export(spread, tmp_path / "spread.lk.json", sample=X[:40])
    assert doc["output"]["targets"] == 2 and "score" not in doc["output"]["methods"]
    _runtime_checks(tmp_path)


def test_xgboost_objectives_and_gblinear(tmp_path):
    """0.22: XGBClassifier with binary:logitraw (no predict_proba: XGBoost's
    is only the margin), binary:hinge and multi:softmax (the wrapper's
    predict_proba, marked "probabilities"); XGBRegressor with several
    quantiles and survival:cox; gblinear (no apply). The runtime reproduces
    each sample."""
    xgboost, _ = _booster_libraries()
    X, y = load_breast_cancer(return_X_y=True)
    Xi, yi = load_iris(return_X_y=True)
    small = dict(n_estimators=5, max_depth=2)
    models = {
        "logitraw": xgboost.XGBClassifier(objective="binary:logitraw", **small).fit(X, y),
        "hinge": xgboost.XGBClassifier(objective="binary:hinge", **small).fit(X, y),
        "softmax": xgboost.XGBClassifier(objective="multi:softmax", **small).fit(Xi, yi),
        "quantiles": xgboost.XGBRegressor(objective="reg:quantileerror", quantile_alpha=[0.2, 0.8], **small).fit(X, y),
        "cox": xgboost.XGBRegressor(objective="survival:cox", **small).fit(X, np.where(y, 1.0, -2.0) * (1 + X[:, 0])),
        "linear": xgboost.XGBClassifier(booster="gblinear", n_estimators=5).fit(Xi, yi),
    }
    docs = {}
    for name, model in models.items():
        rows = Xi[:20] if name in ("softmax", "linear") else X[:20]
        docs[name] = export(model, tmp_path / f"{name}.lk.json", sample=rows)
    assert docs["logitraw"]["output"]["methods"] == ["predict", "decision_function", "apply"]
    assert docs["hinge"]["steps"][0]["probabilities"] is True and "probabilities" not in docs["logitraw"]["steps"][0]
    assert "predict_proba" in docs["softmax"]["output"]["methods"]
    assert docs["quantiles"]["output"]["targets"] == 2
    assert docs["linear"]["output"]["methods"] == ["predict", "predict_proba", "decision_function"]
    assert docs["linear"]["steps"][0]["booster"]["learner"]["gradient_booster"]["name"] == "gblinear"
    _runtime_checks(tmp_path)


def test_rankers_predict_their_raw_scores(tmp_path):
    """0.22: XGBRanker, LGBMRanker and CatBoostRanker. predict is the raw
    score, so the file is a regression whose methods have no score (a
    ranker's is a ranking metric over query groups); the runtime reproduces
    the sample, and the step keeps the ranker's name."""
    xgboost, lightgbm = _booster_libraries()
    catboost = _catboost()
    X, y = load_breast_cancer(return_X_y=True)
    grade = (y * 2 + (X[:, 0] > 14)).astype(int)
    query = np.arange(len(y)) // 15
    rankers = {
        "XGBRanker": xgboost.XGBRanker(n_estimators=5, max_depth=3).fit(X, grade, qid=query),
        "LGBMRanker": lightgbm.LGBMRanker(n_estimators=5, verbose=-1).fit(X, grade, group=np.bincount(query)),
        "CatBoostRanker": catboost.CatBoostRanker(iterations=5, depth=3, verbose=0, allow_writing_files=False).fit(
            X, grade, group_id=query),
    }
    for name, ranker in rankers.items():
        doc = export(ranker, tmp_path / f"{name}.lk.json", sample=X[:30])
        assert doc["steps"][-1]["type"] == name
        assert doc["output"] == {"task": "regression", "methods": ["predict", "decision_function", "apply"]}
        np.testing.assert_array_equal(np.asarray(doc["sample"]["outputs"]["predict"]).ravel(),
                                      np.asarray(ranker.predict(X[:30]), dtype=np.float64).ravel())
    _runtime_checks(tmp_path)


def test_catboost_categories_are_strings(tmp_path):
    """A CatBoost model's categorical columns are category features: the
    app passes strings, and a whole-number category as its digits. A model
    read back with load_model exports as the fitted one."""
    catboost = _catboost()
    X, y = _shops()
    small = dict(iterations=6, depth=3, verbose=0, thread_count=1, allow_writing_files=False, random_seed=0)
    model = catboost.CatBoostClassifier(cat_features=["shop", "floor"], **small).fit(X, y)
    doc = build_document(model, sample=X.iloc[:20])
    assert doc["input"]["features"] == [
        {"name": "shop", "type": "category"},
        {"name": "floor", "type": "category"},
        {"name": "price", "type": "number"},
    ]
    assert doc["steps"][0]["type"] == "CatBoostClassifier" and doc["steps"][0]["loss"] == "Logloss"
    assert set(doc["steps"][0]["model"]) <= {"features_info", "oblivious_trees", "ctr_data", "scale_and_bias"}
    assert all(isinstance(row["floor"], str) and row["floor"].isdigit() for row in doc["sample"]["inputs"])
    assert doc["output"]["methods"] == ["predict", "predict_proba", "decision_function", "apply"]

    model.save_model(str(tmp_path / "model.cbm"))
    again = catboost.CatBoostClassifier().load_model(str(tmp_path / "model.cbm"))
    assert build_document(again, sample=X.iloc[:20]) == doc

    # Trees that aren't symmetric keep no leaf numbers, so no apply.
    grown = catboost.CatBoostRegressor(grow_policy="Lossguide", **small).fit(X[["price"]], y)
    assert build_document(grown)["output"]["methods"] == ["predict", "decision_function"]

    binary = ROOT / "build" / "test" / "learnkit_test"
    if binary.exists():
        export(model, tmp_path / "shops.lk.json", sample=X.iloc[:20])
        export(make_pipeline(StandardScaler(), catboost.CatBoostRegressor(**small)).fit(X[["price"]], y),
               tmp_path / "piped.lk.json", sample=X[["price"]].iloc[:20])
        (tmp_path / "model.cbm").unlink()
        result = subprocess.run([str(binary), "--fixtures", str(tmp_path)], capture_output=True, text=True)
        assert result.returncode == 0, result.stdout + result.stderr


def test_lightgbm_keeps_its_column_names():
    _, lightgbm = _booster_libraries()
    X, y = load_breast_cancer(return_X_y=True, as_frame=True)
    model = lightgbm.LGBMClassifier(n_estimators=3, verbose=-1).fit(X, y)
    doc = build_document(model, sample=X.iloc[:3])
    names = [f["name"] for f in doc["input"]["features"]]
    assert names[0] == "mean_radius"  # as LightGBM keeps it
    assert set(doc["sample"]["inputs"][0]) == set(names)
    # In a pipeline the first step keeps the original names.
    piped = make_pipeline(StandardScaler(), lightgbm.LGBMClassifier(n_estimators=3, verbose=-1)).fit(X, y)
    assert build_document(piped)["input"]["features"][0]["name"] == "mean radius"


def test_ransac_around_a_booster_takes_a_sample():
    # The booster's raw scores and leaves, which RANSACRegressor doesn't pass on.
    from sklearn.linear_model import RANSACRegressor

    xgboost, lightgbm = _booster_libraries()
    X, _ = load_iris(return_X_y=True)
    X, y = X[:, :3], X[:, 3]
    small = dict(min_samples=60, random_state=0)
    xgb = RANSACRegressor(xgboost.XGBRegressor(n_estimators=4, max_depth=2), **small).fit(X, y)
    doc = build_document(xgb, sample=X[:5])
    assert doc["steps"][0]["type"] == "XGBRegressor"
    assert doc["output"]["methods"] == ["predict", "decision_function", "apply"]
    assert doc["sample"]["outputs"]["predict"] == xgb.predict(X[:5]).tolist()
    assert doc["sample"]["outputs"]["apply"] == xgb.estimator_.apply(X[:5]).tolist()
    lgbm = make_pipeline(
        StandardScaler(), RANSACRegressor(lightgbm.LGBMRegressor(n_estimators=4, verbose=-1), **small)
    ).fit(X, y)
    outputs = build_document(lgbm, sample=X[:5])["sample"]["outputs"]
    Xt = lgbm[0].transform(X[:5])
    assert outputs["apply"] == lgbm[-1].estimator_.predict(Xt, pred_leaf=True).tolist()
    assert outputs["decision_function"] == lgbm[-1].estimator_.predict(Xt, raw_score=True).tolist()
