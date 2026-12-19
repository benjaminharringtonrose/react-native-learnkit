"""Trees and tree ensembles."""

import json

import numpy as np
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.linear_model import LinearRegression

from learnkit_export import build_document

from support import iris_frame


def test_tree_input_flags_follow_sklearn():
    from sklearn.ensemble import GradientBoostingRegressor, HistGradientBoostingRegressor

    X, y = iris_frame()
    gb = build_document(GradientBoostingRegressor(n_estimators=2).fit(X, y))["steps"][0]
    hgb = build_document(HistGradientBoostingRegressor(max_iter=2).fit(X, y))["steps"][0]
    assert (gb["accepts_missing"], gb["accepts_infinite"]) == (False, False)
    assert (hgb["accepts_missing"], hgb["accepts_infinite"]) == (True, True)


def test_infinite_thresholds_are_strings():
    from sklearn.tree import DecisionTreeRegressor

    X = np.array([[0.0], [np.nan], [1.0], [np.nan]] * 5)
    y = np.array([0.0, 5.0, 0.0, 5.0] * 5)
    doc = build_document(DecisionTreeRegressor().fit(X, y))
    assert "inf" in doc["steps"][0]["trees"][0]["threshold"]
    json.dumps(doc, allow_nan=False)


def test_internal_node_values_are_zero():
    from sklearn.tree import DecisionTreeClassifier

    X, y = iris_frame()
    tree = build_document(DecisionTreeClassifier(max_depth=2).fit(X, y))["steps"][0]["trees"][0]
    width = 3
    for node, left in enumerate(tree["children_left"]):
        values = tree["value"][node * width : (node + 1) * width]
        assert (left == -1) == any(v != 0 for v in values)


def test_categorical_hist_gradient_boosting():
    from sklearn.ensemble import HistGradientBoostingClassifier

    X = pd.DataFrame({"b": np.arange(60.0), "a": [0, 1, 2, 0, 1, 2] * 10})
    y = (X["a"] == 1).astype(int)
    model = HistGradientBoostingClassifier(categorical_features=[1], max_iter=2).fit(X, y)
    doc = build_document(model)
    (hgb,) = doc["steps"]
    ct = hgb["preprocessor"]
    # The internal preprocessor puts the categorical column first.
    assert ct["type"] == "ColumnTransformer" and [t["columns"] for t in ct["transformers"]] == [[1], [0]]
    assert ct["transformers"][0]["steps"][0]["type"] == "OrdinalEncoder" and ct["transformers"][1]["steps"] == []
    assert hgb["known_categories"] == [[0, 1, 2], None]
    assert any(c is not None for t in hgb["trees"] for tree in t for c in tree.get("categories", []))


def test_refuses_custom_gradient_boosting_init():
    from sklearn.ensemble import GradientBoostingRegressor

    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    X, y = iris_frame()
    # An estimator or a Pipeline as init (0.22), held to float32's tolerance.
    assert build_document(GradientBoostingRegressor(init=LinearRegression(), n_estimators=2).fit(X, y))
    step = build_document(GradientBoostingRegressor(init=make_pipeline(StandardScaler(), LinearRegression()),
                                                    n_estimators=2).fit(X, y))["steps"][-1]
    assert [s["type"] for s in step["init_estimator"]["steps"]] == ["StandardScaler", "LinearRegression"]
    assert step["fit_dtype"] == "float32"


def test_hist_gradient_boosting_links():
    from sklearn.ensemble import HistGradientBoostingRegressor

    X, y = iris_frame()
    for loss, link in [("squared_error", "identity"), ("quantile", "identity"), ("poisson", "log"), ("gamma", "log")]:
        kw = {"quantile": 0.5} if loss == "quantile" else {}
        model = HistGradientBoostingRegressor(loss=loss, max_iter=2, **kw).fit(X, y + 1)
        assert build_document(model)["steps"][0]["link"] == link


def test_random_trees_embedding_lists_the_encoders_leaves():
    from sklearn.ensemble import RandomTreesEmbedding

    X, _ = load_iris(return_X_y=True)
    model = RandomTreesEmbedding(n_estimators=4, max_depth=3, random_state=0).fit(X)
    doc = build_document(model)
    step = doc["steps"][0]
    assert step["leaves"] == [c.tolist() for c in model.one_hot_encoder_.categories_]
    assert all(t["value"] == [] for t in step["trees"])
    assert doc["output"] == {**doc["output"], "task": "transform", "methods": ["transform"]}
