"""Encoders, ColumnTransformer, selectors, imputers and the other transformers."""

import json
import subprocess

import numpy as np
import pandas as pd
import pytest
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from learnkit_export import ExportError, build_document, export

from support import ROOT, Unknown, _runtime_checks, churn_frame, iris_frame


def test_string_imputation():
    X = pd.DataFrame({"plan": ["pro", None, "basic", "pro"], "n": [1.0, 2.0, None, 4.0]}).astype({"n": object})
    doc = build_document(SimpleImputer(strategy="most_frequent").fit(X))
    assert doc["steps"][0]["statistics"] == ["pro", 1.0]
    assert [f["type"] for f in doc["input"]["features"]] == ["category", "number"]


def test_pandas_categories_are_plain_strings():
    X = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0], "b": [0.5, 0.1, 0.2, 0.9]})
    y = np.array(["no", "yes", "no", "yes"])
    model = LogisticRegression().fit(X, y)
    doc = build_document(model)
    assert doc["output"]["classes"] == ["no", "yes"]


def test_column_transformer_feature_types_and_branches():
    from sklearn.compose import make_column_transformer
    from sklearn.preprocessing import OneHotEncoder

    X, y = churn_frame()
    ct = make_column_transformer(
        (OneHotEncoder(handle_unknown="ignore"), ["plan", "tier"]), (StandardScaler(), ["age"]), remainder="drop"
    )
    doc = build_document(make_pipeline(ct, LogisticRegression()).fit(X, y), sample=X.head(3))
    # "id", which the ColumnTransformer drops, is left out; the columns renumbered.
    features = [(f["name"], f["type"]) for f in doc["input"]["features"]]
    assert features == [("plan", "category"), ("tier", "number"), ("age", "number")]
    branches = doc["steps"][0]["transformers"]
    assert [(b["name"], b["columns"]) for b in branches] == [("onehotencoder", [0, 1]), ("standardscaler", [2])]
    assert sorted(doc["sample"]["inputs"][0]) == ["age", "plan", "tier"]
    ohe = branches[0]["steps"][0]
    assert ohe["categories"] == [["free", "pro", "team", None], [1.0, 2.0, 3.0]]
    assert ohe["columns"] == [[0, 1, 2, 3], [0, 1, 2]] and ohe["unknown"] == [None, None]
    assert ohe["unknown_error"] is False


def test_one_hot_drop_and_infrequent_come_from_transform():
    from sklearn.preprocessing import OneHotEncoder

    X = pd.DataFrame({"c": ["a"] * 10 + ["b"] * 10 + ["c", "d"]})
    drop = build_document(OneHotEncoder(drop="first").fit(X))["steps"][0]
    assert drop["widths"] == [3] and drop["columns"] == [[None, 0, 1, 2]] and drop["unknown_error"] is True
    rare = build_document(OneHotEncoder(min_frequency=5, handle_unknown="infrequent_if_exist").fit(X))["steps"][0]
    assert rare["widths"] == [3] and rare["columns"] == [[0, 1, 2, 2]] and rare["unknown"] == [2]


def test_ordinal_encoder_codes():
    from sklearn.preprocessing import OrdinalEncoder

    X = pd.DataFrame({"c": ["b", "a", np.nan, "a"]})  # NaN, not None: see churn_frame
    enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1, encoded_missing_value=-2).fit(X)
    step = build_document(enc)["steps"][0]
    assert step["categories"] == [["a", "b", None]] and step["codes"] == [[0.0, 1.0, -2.0]]
    assert step["unknown_value"] == -1.0 and step["unknown_error"] is False


def test_boolean_categories_are_0_and_1():
    # 0.22: the app passes true or false (or 1 and 0), which scikit-learn's
    # encoder also takes as True and False.
    from sklearn.preprocessing import OneHotEncoder

    for dtype in (object, bool):
        X = pd.DataFrame({"flag": np.array([True, False, True], dtype=dtype)})
        enc = OneHotEncoder().fit(X)
        doc = build_document(enc)
        assert doc["input"]["features"] == [{"name": "flag", "type": "number"}]
        assert doc["steps"][0]["categories"] == [[0.0, 1.0]]
        as_numbers = pd.DataFrame({"flag": np.array([1, 0], dtype=object)})
        np.testing.assert_array_equal(enc.transform(as_numbers).toarray(), enc.transform(X.iloc[:2]).toarray())


def test_unsupported_step_inside_column_transformer():
    from sklearn.compose import make_column_transformer

    X, y = churn_frame()
    ct = make_column_transformer((Unknown(), ["age", "tier"]))
    with pytest.raises(ExportError, match="ColumnTransformer transformer 'unknown' step 0 \\(Unknown\\) is not supported"):
        build_document(make_pipeline(ct, LogisticRegression()).fit(X, y))


def test_identity_function_transformer_is_skipped():
    from sklearn.preprocessing import FunctionTransformer

    X, y = iris_frame()
    doc = build_document(make_pipeline(FunctionTransformer(), LogisticRegression(max_iter=500)).fit(X, y))
    assert [s["type"] for s in doc["steps"]] == ["LogisticRegression"]


def test_feature_categories():
    from sklearn.compose import make_column_transformer
    from sklearn.preprocessing import OneHotEncoder

    X, y = churn_frame()
    cat = make_pipeline(SimpleImputer(strategy="constant", fill_value="none"), OneHotEncoder(handle_unknown="ignore"))
    ct = make_column_transformer((cat, ["plan"]), (StandardScaler(), ["age"]))
    doc = build_document(make_pipeline(ct, LogisticRegression()).fit(X, y))
    features = {f["name"]: f for f in doc["input"]["features"]}
    # The encoder's categories, seen through the imputer (which adds "none").
    assert features["plan"]["categories"] == ["free", "none", "pro", "team"]
    assert "categories" not in features["age"]
    # No encoder: nothing to list.
    imputed = build_document(SimpleImputer(strategy="most_frequent").fit(X[["plan"]]))
    assert "categories" not in imputed["input"]["features"][0]


def test_leading_selector_leaves_dropped_columns_out():
    from sklearn.feature_selection import SelectKBest

    X, y = iris_frame()
    model = make_pipeline(SelectKBest(k=2), LogisticRegression(max_iter=500)).fit(X, y)
    doc = build_document(model, sample=X.iloc[:5])
    kept = list(X.columns[model[0].get_support()])
    assert [f["name"] for f in doc["input"]["features"]] == kept
    assert doc["steps"][0] == {"type": "SelectKBest", "support": [0, 1], "allow_nan": False}


def test_selector_in_a_branch_keeps_every_branch_column():
    from sklearn.compose import ColumnTransformer
    from sklearn.feature_selection import SelectKBest

    X, y = iris_frame()
    ct = ColumnTransformer([("pick", SelectKBest(k=1), [0, 1, 2]), ("rest", "passthrough", [3])])
    model = make_pipeline(ct, LogisticRegression(max_iter=500)).fit(X, y)
    doc = build_document(model)
    assert [f["name"] for f in doc["input"]["features"]] == list(X.columns)


def test_refuses_a_selector_that_keeps_nothing():
    from sklearn.feature_selection import VarianceThreshold

    X = pd.DataFrame({"a": [1.0, 1.0, 1.0], "b": [2.0, 2.0, 2.0]})
    selector = VarianceThreshold().fit(X.assign(a=[1.0, 2.0, 3.0]))
    selector.variances_ = np.zeros(2)  # as if every column were constant
    with pytest.raises(ExportError, match="keeps no columns"):
        build_document(selector)


def test_polynomial_terms_rebuild_sklearn_bit_for_bit():
    from sklearn.preprocessing import PolynomialFeatures

    X = np.random.default_rng(1).normal(size=(30, 3))
    for kw in [{"degree": 3}, {"degree": (2, 4), "include_bias": False}, {"degree": 3, "interaction_only": True}]:
        step = PolynomialFeatures(**kw).fit(X)
        doc = build_document(step)["steps"][0]
        xp = []
        for k, j in doc["terms"]:
            xp.append(np.ones(len(X)) if j < 0 else (X[:, j] if k < 0 else xp[k] * X[:, j]))
        out = np.array([xp[o] for o in doc["output"]]).T
        assert np.array_equal(out, step.transform(X)), kw


def test_target_encoder_reads_string_categories():
    from sklearn.preprocessing import TargetEncoder

    X = pd.DataFrame({"city": ["a", "b", "c", "a", "b", "c"] * 5})
    y = np.arange(30) % 3
    step = TargetEncoder(random_state=0).fit(X, y)
    doc = build_document(step, sample=X.iloc[:3])
    assert doc["input"]["features"] == [{"name": "city", "type": "category", "categories": ["a", "b", "c"]}]
    enc = doc["steps"][0]
    assert len(enc["unknown"]) == 3 and len(enc["encodings"][0][0]) == 3


def test_a_transformer_pipeline_exports_transform_only():
    from sklearn.decomposition import PCA

    X, _ = iris_frame()
    doc = build_document(make_pipeline(StandardScaler(), PCA(n_components=2)).fit(X))
    assert doc["output"]["methods"] == ["transform"]


def test_unknown_large_numeric_categories(tmp_path):
    # Above 2**53, the largest category plus 1 is the category itself; the
    # exporter must still find how unknown values are encoded (all zeros).
    from sklearn.preprocessing import OneHotEncoder

    X = np.array([[1.7e18], [1.8e18], [1.7e18]])
    enc = OneHotEncoder(handle_unknown="ignore").fit(X)
    doc = build_document(enc, sample=np.array([[1.7e18], [1.8e18], [5.0]]))
    assert doc["sample"]["outputs"]["transform"][2] == [0.0, 0.0]
    binary = ROOT / "build" / "test" / "learnkit_test"
    if binary.exists():
        (tmp_path / "large.lk.json").write_text(json.dumps(doc))
        result = subprocess.run([str(binary), "--fixtures", str(tmp_path)], capture_output=True, text=True)
        assert result.returncode == 0, result.stdout + result.stderr


def test_string_column_passed_through(tmp_path):
    # A ColumnTransformer passes a string column through to an encoder after
    # it: the feature holds categories.
    from sklearn.compose import make_column_transformer
    from sklearn.preprocessing import OneHotEncoder

    df = pd.DataFrame({"c": ["x", "y", "z", "x"] * 10, "n": np.arange(40.0)})
    model = make_pipeline(make_column_transformer((StandardScaler(), ["n"]), remainder="passthrough"),
                          OneHotEncoder(handle_unknown="ignore")).fit(df)
    doc = build_document(model, sample=df.iloc[:5])
    assert {f["name"]: f["type"] for f in doc["input"]["features"]} == {"n": "number", "c": "category"}
    binary = ROOT / "build" / "test" / "learnkit_test"
    if binary.exists():
        (tmp_path / "passthrough.lk.json").write_text(json.dumps(doc))
        result = subprocess.run([str(binary), "--fixtures", str(tmp_path)], capture_output=True, text=True)
        assert result.returncode == 0, result.stdout + result.stderr


def test_dict_vectorizer_keys_are_optional_features():
    from sklearn.feature_extraction import DictVectorizer

    X = [{"city": "a", "age": 3.0}, {"city": "b"}, {"age": 5.0, "n": 1}]
    doc = build_document(DictVectorizer().fit(X), sample=X)
    features = doc["input"]["features"]
    assert [(f["name"], f["type"], f.get("categories")) for f in features] == [
        ("age", "number", None),
        ("city", "category", ["a", "b"]),
        ("n", "number", None),
    ]
    assert all(f["optional"] for f in features)
    assert doc["sample"]["inputs"][1] == {"city": "b"}  # a left-out key stays out
    with pytest.raises(ExportError, match="numbers and strings"):
        build_document(DictVectorizer().fit([{"x": 1.0}, {"x": "a"}]))
    # float32 (0.22): the values stored as float32.
    assert build_document(DictVectorizer(dtype=np.float32).fit(X))["steps"][0]["fit_dtype"] == "float32"
    # A key the sample gives lists (0.22): a hashed feature, each list's
    # strings counted; a string there is a list of one.
    lists = [{"tags": ["a", "b", "a"]}, {"tags": "b", "age": 2.0}, {}]
    doc = build_document(DictVectorizer().fit(lists), sample=lists)
    assert {f["name"]: f["type"] for f in doc["input"]["features"]} == {"age": "number", "tags": "hashed"}
    assert doc["sample"]["inputs"][:2] == [{"tags": ["a", "b", "a"]}, {"tags": ["b"], "age": 2.0}]
    with pytest.raises(ExportError, match="holds lists of strings"):
        build_document(DictVectorizer().fit(lists), sample=[{"tags": ["a", 3]}])


def test_knn_imputer_asks_for_no_more_neighbours_than_it_has():
    # scikit-learn takes every donor then; the runtime wants a count it holds.
    from sklearn.impute import KNNImputer

    X = iris_frame()[0].mask(np.random.default_rng(0).random((150, 4)) < 0.2)
    step = build_document(KNNImputer(n_neighbors=1000).fit(X))["steps"][0]
    assert step["n_neighbors"] == 150
    assert build_document(KNNImputer(n_neighbors=3).fit(X))["steps"][0]["n_neighbors"] == 3


def test_iterative_imputer_without_rounds_exports():
    # max_iter=0: scikit-learn never sets the bounds it clips to.
    from sklearn.experimental import enable_iterative_imputer  # noqa: F401
    from sklearn.impute import IterativeImputer

    X = iris_frame()[0].mask(np.random.default_rng(0).random((150, 4)) < 0.2)
    step = build_document(IterativeImputer(max_iter=0).fit(X), sample=X.iloc[::10])["steps"][0]
    assert step["sequence"] == [] and step["min_value"] == [None] * 4 and step["max_value"] == [None] * 4


def test_dict_vectorizer_and_kernel_density_say_how_scikit_learn_computed():
    from sklearn.feature_extraction import DictVectorizer
    from sklearn.neighbors import KernelDensity

    rows = [{"a": 1.5, "b": "x"}, {"a": 2.5, "b": "y"}]
    assert build_document(DictVectorizer().fit(rows))["steps"][0]["sparse"] is True
    assert build_document(DictVectorizer(sparse=False).fit(rows))["steps"][0]["sparse"] is False
    X = iris_frame()[0]
    assert build_document(KernelDensity().fit(X))["steps"][0]["tree"] == "kd_tree"
    assert build_document(KernelDensity(algorithm="ball_tree").fit(X))["steps"][0]["tree"] == "ball_tree"


def test_scalers_after_a_sparse_step_match_scikit_learn(tmp_path):
    # scikit-learn multiplies a sparse matrix's stored values by 1 / scale_.
    from sklearn.feature_extraction import DictVectorizer
    from sklearn.feature_extraction.text import CountVectorizer
    from sklearn.preprocessing import MaxAbsScaler, RobustScaler

    texts = [" ".join(f"w{(i * k) % 11}" for k in range(1, 3 + i % 7)) for i in range(60)]
    rows = [{"a": i % 7 + 0.3, "b": "xyz"[i % 3], "c": i / 3} for i in range(60)]
    scalers = {"standard": StandardScaler(with_mean=False), "max_abs": MaxAbsScaler(),
               "robust": RobustScaler(with_centering=False)}
    for name, scaler in scalers.items():
        export(make_pipeline(CountVectorizer(), scaler).fit(texts), tmp_path / f"count_{name}.lk.json", sample=texts)
        export(make_pipeline(DictVectorizer(), scaler).fit(rows), tmp_path / f"dict_{name}.lk.json", sample=rows)
    _runtime_checks(tmp_path)
