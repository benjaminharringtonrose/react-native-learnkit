import base64
import json
import math
import re
import subprocess
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import sklearn
from sklearn.cluster import KMeans
from sklearn.datasets import load_breast_cancer, load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge, SGDClassifier
from sklearn.neighbors import (
    KNeighborsClassifier,
    KNeighborsRegressor,
    LocalOutlierFactor,
    NearestNeighbors,
    RadiusNeighborsClassifier,
    RadiusNeighborsRegressor,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.base import BaseEstimator, TransformerMixin


class Unknown(TransformerMixin, BaseEstimator):
    """A transformer no runtime supports, for the unsupported-step errors."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return np.asarray(X, dtype=float)

import learnkit_export
from learnkit_export import ExportError, UnsupportedStepError, build_document, export

ROOT = Path(__file__).resolve().parents[2]


def iris_frame():
    data = load_iris(as_frame=True)
    return data.data, data.target


def test_versions_match_the_runtime():
    model_h = (ROOT / "cpp" / "Model.h").read_text()
    assert f"kSchemaVersion = {learnkit_export.SCHEMA_VERSION};" in model_h
    pkg = json.loads((ROOT / "package.json").read_text())
    assert pkg["version"] == learnkit_export.__version__


def test_compat_files_from_every_released_exporter():
    # test/compat/<version>/ (scripts/generate_compat_files.py) holds files from
    # every release in the changelog but the current one, which isn't on PyPI
    # until its release finishes: add its folder after each release.
    import re

    current = json.loads((ROOT / "package.json").read_text())["version"]
    released = set(re.findall(r"^## (\d+\.\d+\.\d+)\s*$", (ROOT / "CHANGELOG.md").read_text(), flags=re.M))
    missing = sorted(v for v in released - {current} if not list((ROOT / "test" / "compat" / v).glob("*.lk.json")))
    assert not missing, f"no test/compat files for {missing}: run scripts/generate_compat_files.py"


def test_refuses_unsupported_steps_by_name():
    X, y = iris_frame()
    pipe = make_pipeline(StandardScaler(), Unknown(), LogisticRegression(max_iter=500)).fit(X, y)
    with pytest.raises(UnsupportedStepError, match=r"step 1 \(Unknown\) is not supported"):
        export(pipe)


def test_registry_matches_the_runtime():
    """The exporter and cpp/Model.cpp register the same step kinds."""
    model_cpp = (ROOT / "cpp" / "Model.cpp").read_text()
    runtime = sorted(re.findall(r'\{"(\w+)", Role::', model_cpp))
    assert runtime == learnkit_export.supported_steps()
    docs = (ROOT / "docs" / "supported-models.md").read_text()
    for name in runtime:
        assert f"`{name}`" in docs, f"{name} is missing from docs/supported-models.md"


def test_refuses_unfitted_models():
    with pytest.raises(ExportError, match="not fitted"):
        export(LinearRegression())


def test_classifier_document(tmp_path):
    X, y = iris_frame()
    model = LogisticRegression(max_iter=500).fit(X, y)
    path = tmp_path / "iris.lk.json"
    doc = export(model, path, sample=X.iloc[:3])

    assert doc["format"] == "learnkit"
    assert doc["schema_version"] == 1
    assert doc["sklearn_version"] == sklearn.__version__
    assert [f["name"] for f in doc["input"]["features"]] == list(X.columns)
    step = doc["steps"][0]
    assert step["type"] == "LogisticRegression" and step["proba"] == "softmax"
    np.testing.assert_array_equal(step["coef"], model.coef_)
    np.testing.assert_array_equal(step["intercept"], model.intercept_)
    assert doc["output"]["task"] == "classification"
    assert doc["output"]["classes"] == [0, 1, 2]
    assert doc["output"]["methods"] == ["predict", "predict_proba", "decision_function"]

    sample = doc["sample"]
    assert len(sample["inputs"]) == 3 and set(sample["inputs"][0]) == set(X.columns)
    np.testing.assert_array_equal(sample["outputs"]["predict_proba"], model.predict_proba(X.iloc[:3]))
    assert json.loads(path.read_text()) == doc


def test_numpy_input_gets_generated_names():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(20, 3))
    X[0, 1] = np.nan
    model = make_pipeline(SimpleImputer(), Ridge()).fit(X, rng.normal(size=20))
    doc = build_document(model, sample=X[:2])
    assert [f["name"] for f in doc["input"]["features"]] == ["x0", "x1", "x2"]
    assert doc["output"] == {"task": "regression", "methods": ["predict"]}
    assert doc["sample"]["inputs"][0]["x1"] is None  # a missing input is written as null


def test_nan_is_written_as_null(tmp_path):
    X = pd.DataFrame({"a": [1.0, np.nan, 3.0], "b": [np.nan, np.nan, np.nan]})
    imputer = SimpleImputer().fit(X)
    scaler = StandardScaler().fit(X[["a"]])
    path = tmp_path / "imputer.lk.json"
    doc = export(imputer, path)
    assert doc["steps"][0]["missing_values"] is None
    assert doc["steps"][0]["statistics"][1] is None
    assert "NaN" not in path.read_text()  # strict JSON, so Metro and JSON.parse read it
    doc = build_document(scaler, sample=X[["a"]])
    assert doc["sample"]["inputs"][1]["a"] is None
    assert doc["sample"]["outputs"]["transform"][1][0] is None


def test_flattens_nested_pipelines():
    X, y = iris_frame()
    inner = make_pipeline(SimpleImputer(), StandardScaler())
    model = make_pipeline(inner, "passthrough", LogisticRegression(max_iter=500)).fit(X, y)
    doc = build_document(model)
    assert [s["type"] for s in doc["steps"]] == ["SimpleImputer", "StandardScaler", "LogisticRegression"]


@pytest.mark.parametrize(
    "model, proba",
    [
        (SGDClassifier(loss="log_loss", random_state=0), "logistic"),
        (SGDClassifier(loss="modified_huber", random_state=0), "modified_huber"),
        (SGDClassifier(loss="hinge", random_state=0), None),
        (LinearSVC(), None),
    ],
)
def test_classifier_proba_kinds(model, proba):
    X, y = iris_frame()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(X, y)
    doc = build_document(model)
    assert doc["steps"][0].get("proba") == proba
    assert ("predict_proba" in doc["output"]["methods"]) == (proba is not None)
    assert len(doc["steps"][0]["coef"]) == 3


def test_binary_classifier_has_one_coef_row():
    X, y = iris_frame()
    model = LinearSVC().fit(X, y == 2)
    with pytest.raises(ExportError, match="boolean labels"):
        build_document(model)
    model = LinearSVC().fit(X, (y == 2).astype(int))
    step = build_document(model)["steps"][0]
    assert len(step["coef"]) == 1 and len(step["intercept"]) == 1


def test_multi_output_linear_regression_is_written_per_target():
    X, y = iris_frame()
    model = LinearRegression().fit(X, np.c_[y, y * 2])
    doc = build_document(model)
    assert doc["output"]["targets"] == 2
    assert [m["steps"][0]["intercept"] for m in doc["steps"][0]["estimators"]] == model.intercept_.tolist()


def test_string_imputation():
    X = pd.DataFrame({"plan": ["pro", None, "basic", "pro"], "n": [1.0, 2.0, None, 4.0]}).astype({"n": object})
    doc = build_document(SimpleImputer(strategy="most_frequent").fit(X))
    assert doc["steps"][0]["statistics"] == ["pro", 1.0]
    assert [f["type"] for f in doc["input"]["features"]] == ["category", "number"]


def test_runtime_reads_what_the_exporter_writes(tmp_path):
    """The C++ loader accepts the exporter's files and reproduces the sample."""
    binary = ROOT / "build" / "test" / "learnkit_test"
    if not binary.exists():
        pytest.skip("run `npm run test:cpp` first to build the C++ tests")
    X, y = iris_frame()
    models = {
        "clf": make_pipeline(StandardScaler(), LogisticRegression(max_iter=500)).fit(X, y),
        "reg": LinearRegression().fit(X, y),
    }
    for name, model in models.items():
        export(model, tmp_path / f"{name}.lk.json", sample=X.iloc[::10])
    result = subprocess.run([str(binary), "--fixtures", str(tmp_path)], capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr


def test_pandas_categories_are_plain_strings():
    X = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0], "b": [0.5, 0.1, 0.2, 0.9]})
    y = np.array(["no", "yes", "no", "yes"])
    model = LogisticRegression().fit(X, y)
    doc = build_document(model)
    assert doc["output"]["classes"] == ["no", "yes"]


# --- Trees -----------------------------------------------------------------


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

    X, y = iris_frame()
    with pytest.raises(ExportError, match="init=LinearRegression"):
        build_document(GradientBoostingRegressor(init=LinearRegression(), n_estimators=2).fit(X, y))


def test_multi_output_classifiers_list_classes_per_output():
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.multioutput import MultiOutputClassifier
    from sklearn.svm import SVC

    X, y = iris_frame()
    labels = np.c_[y, (y == 2).astype(int)]
    forest = build_document(RandomForestClassifier(n_estimators=2, random_state=0).fit(X, labels), sample=X[:3])
    assert forest["schema_version"] == 3
    assert forest["output"]["classes"] == [[0, 1, 2], [0, 1]]
    assert forest["output"]["methods"] == ["predict", "predict_proba"]  # no apply or decision_path
    assert [m["name"] for m in forest["steps"][0]["estimators"]] == ["0", "1"]
    assert np.array(forest["sample"]["outputs"]["predict_proba"]).shape == (3, 5)
    svc = build_document(MultiOutputClassifier(SVC()).fit(X, labels))
    assert svc["output"]["methods"] == ["predict"]
    # Single-output files keep the oldest version that holds them.
    assert build_document(RandomForestClassifier(n_estimators=2).fit(X, y))["schema_version"] == 1



def test_chains_record_their_order_and_what_they_feed_on():
    from sklearn.datasets import make_multilabel_classification
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.multioutput import ClassifierChain, RegressorChain

    X, Y = make_multilabel_classification(n_samples=80, n_classes=3, random_state=0)
    chain = ClassifierChain(LogisticRegression(), order=[2, 0, 1], chain_method="predict_proba").fit(X, Y)
    doc = build_document(chain)
    step = doc["steps"][0]
    assert step["order"] == [2, 0, 1] and step["chain_method"] == "predict_proba"
    assert step["values"] == [[0.0, 1.0]] * 3
    assert len(step["estimators"][2]["steps"][0]["coef"][0]) == X.shape[1] + 2  # the input and two earlier labels
    assert doc["output"]["classes"] == [[0, 1]] * 3 and doc["schema_version"] == 3
    assert doc["output"]["methods"] == ["predict", "predict_proba", "decision_function"]
    reg = build_document(RegressorChain(Ridge(), order=[1, 0]).fit(X, Y.astype(float)[:, :2]))
    assert reg["output"]["targets"] == 2 and reg["steps"][0]["order"] == [1, 0] and reg["schema_version"] == 1


def test_multilabel_one_vs_rest_and_mlp():
    from sklearn.datasets import make_multilabel_classification
    from sklearn.linear_model import LogisticRegression
    from sklearn.multiclass import OneVsRestClassifier
    from sklearn.neural_network import MLPClassifier

    X, Y = make_multilabel_classification(n_samples=80, n_classes=3, random_state=0)
    model = OneVsRestClassifier(LogisticRegression()).fit(X, Y)
    ovr = build_document(model, sample=X[:4])
    assert ovr["schema_version"] == 3 and ovr["output"]["classes"] == [[0, 1]] * 3
    assert len(ovr["steps"][0]["estimators"]) == 3
    assert ovr["sample"]["outputs"]["predict"] == model.predict(X[:4]).tolist()  # a 0/1 row per sample
    assert np.array(ovr["sample"]["outputs"]["predict_proba"]).shape == (4, 3)
    mlp = build_document(MLPClassifier(hidden_layer_sizes=(4,), max_iter=50, random_state=0).fit(X, Y))
    assert mlp["output"]["classes"] == [[0, 1]] * 3 and mlp["steps"][0]["out_activation"] == "logistic"


def test_output_code_writes_its_code_book():
    from sklearn.multiclass import OutputCodeClassifier
    from sklearn.naive_bayes import GaussianNB

    X, y = iris_frame()
    model = OutputCodeClassifier(LogisticRegression(max_iter=1000), code_size=2, random_state=3).fit(X, y)
    doc = build_document(model)["steps"][0]
    assert doc["response"] == "decision_function" and doc["code_book"] == model.code_book_.tolist()
    assert len(doc["estimators"]) == 6 and {v for row in doc["code_book"] for v in row} == {-1.0, 1.0}
    nb = build_document(OutputCodeClassifier(GaussianNB(), code_size=2, random_state=3).fit(X, y))["steps"][0]
    assert nb["response"] == "predict_proba" and {v for row in nb["code_book"] for v in row} == {0.0, 1.0}
    constant = OutputCodeClassifier(GaussianNB(), code_size=2, random_state=0).fit(X, y)
    with pytest.raises(ExportError, match="was constant in training"):
        build_document(constant)


def test_target_encoders_name_the_original_labels():
    from sklearn.multiclass import OneVsRestClassifier
    from sklearn.preprocessing import LabelBinarizer, LabelEncoder, MultiLabelBinarizer

    X, y = iris_frame()
    names = np.array(["setosa", "versicolor", "virginica"])[y]
    le = LabelEncoder().fit(names)
    model = LogisticRegression(max_iter=1000).fit(X, le.transform(names))
    doc = build_document(model, sample=X[:3], target_encoder=le)
    assert doc["output"]["classes"] == ["setosa", "versicolor", "virginica"]
    assert doc["sample"]["outputs"]["predict"] == le.inverse_transform(model.predict(X[:3])).tolist()
    # A model fitted on some of the encoder's classes only.
    few = LogisticRegression(max_iter=1000).fit(X[y > 0], le.transform(names[y > 0]))
    assert build_document(few, target_encoder=le)["output"]["classes"] == ["versicolor", "virginica"]
    with pytest.raises(ExportError, match="the model has class 3, which the encoder doesn't produce"):
        build_document(LogisticRegression().fit(X, y + 1), target_encoder=le)
    with pytest.raises(ExportError, match="target_encoder is for classifiers"):
        build_document(LinearRegression().fit(X, y), target_encoder=le)

    tags = [("a",) if v == 0 else ("b", "c") if v == 1 else ("c",) for v in y]
    mlb = MultiLabelBinarizer().fit(tags)
    ovr = build_document(OneVsRestClassifier(LogisticRegression(max_iter=1000)).fit(X, mlb.transform(tags)),
                         target_encoder=mlb)
    assert ovr["output"]["names"] == ["a", "b", "c"] and ovr["output"]["classes"] == [[0, 1]] * 3
    with pytest.raises(ExportError, match="writes a 0/1 column for each of its 3 classes"):
        build_document(model, target_encoder=mlb)
    with pytest.raises(ExportError, match="the classifier has one output: pass the encoder itself"):
        build_document(model, target_encoder=[le])
    lb = LabelBinarizer().fit(names)
    with pytest.raises(ExportError, match="writes a 0/1 column for each of its 3 classes"):
        build_document(model, target_encoder=lb)


def test_hist_gradient_boosting_links():
    from sklearn.ensemble import HistGradientBoostingRegressor

    X, y = iris_frame()
    for loss, link in [("squared_error", "identity"), ("quantile", "identity"), ("poisson", "log"), ("gamma", "log")]:
        kw = {"quantile": 0.5} if loss == "quantile" else {}
        model = HistGradientBoostingRegressor(loss=loss, max_iter=2, **kw).fit(X, y + 1)
        assert build_document(model)["steps"][0]["link"] == link


# --- Categories --------------------------------------------------------------


def churn_frame():
    X = pd.DataFrame(
        {
            "id": range(12),
            "plan": ["free", "pro", "team", None] * 3,
            "tier": [1, 2, 3] * 4,
            "age": np.linspace(20, 60, 12),
        }
    )
    return X, pd.Series(["stay", "churn"] * 6)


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

    X = pd.DataFrame({"c": ["b", "a", None, "a"]})
    enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1, encoded_missing_value=-2).fit(X)
    step = build_document(enc)["steps"][0]
    assert step["categories"] == [["a", "b", None]] and step["codes"] == [[0.0, 1.0, -2.0]]
    assert step["unknown_value"] == -1.0 and step["unknown_error"] is False


def test_refuses_boolean_categories():
    from sklearn.preprocessing import OneHotEncoder

    X = pd.DataFrame({"flag": np.array([True, False, True], dtype=object)})
    with pytest.raises(ExportError, match="boolean"):
        build_document(OneHotEncoder().fit(X))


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


def test_naive_bayes_documents():
    from sklearn.naive_bayes import BernoulliNB, ComplementNB, GaussianNB

    X, y = iris_frame()
    g = build_document(GaussianNB().fit(X, y))["steps"][0]
    assert len(g["theta"]) == 3 and len(g["norm"]) == 3
    b = build_document(BernoulliNB(binarize=3.0).fit(X, y))["steps"][0]
    assert b["binarize"] == 3.0 and len(b["coef"]) == 3
    c = build_document(ComplementNB().fit(X, y))["steps"][0]
    assert c["intercept"] == [0.0, 0.0, 0.0]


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


def test_sklearn_version_warning():
    from learnkit_export._export import _check_sklearn_version

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _check_sklearn_version("1.6.1")
        _check_sklearn_version("1.10.0")
        _check_sklearn_version("1.10.0.dev0")
    for version in ("1.5.2", "1.11.0", "2.0.0"):
        with pytest.warns(UserWarning, match=f"tested with scikit-learn 1.6 to 1.10, and this is {version}"):
            _check_sklearn_version(version)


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


def test_refuses_a_pca_fitted_on_float32():
    from sklearn.decomposition import PCA

    X = np.random.default_rng(2).normal(size=(40, 4)).astype(np.float32)
    with pytest.raises(ExportError, match="fitted on float32 data"):
        build_document(PCA(n_components=2).fit(X))


def test_a_transformer_pipeline_exports_transform_only():
    from sklearn.decomposition import PCA

    X, _ = iris_frame()
    doc = build_document(make_pipeline(StandardScaler(), PCA(n_components=2)).fit(X))
    assert doc["output"]["methods"] == ["transform"]


def test_kmeans_is_a_clustering_task():
    from sklearn.cluster import KMeans

    X, _ = iris_frame()
    model = make_pipeline(StandardScaler(), KMeans(n_clusters=3, n_init=1, random_state=0)).fit(X)
    doc = build_document(model, sample=X.iloc[:5])
    assert doc["output"] == {"task": "clustering", "methods": ["predict", "transform"]}
    assert doc["sample"]["outputs"]["predict"] == model.predict(X.iloc[:5]).tolist()


def test_refuses_a_kmeans_fitted_on_float32():
    from sklearn.cluster import KMeans

    X = np.random.default_rng(3).normal(size=(30, 2)).astype(np.float32)
    with pytest.raises(ExportError, match="fitted on float32 data"):
        build_document(KMeans(n_clusters=2, n_init=1, random_state=0).fit(X))


def test_voting_leaves_out_dropped_members_and_their_weights():
    from sklearn.ensemble import VotingClassifier
    from sklearn.naive_bayes import GaussianNB

    X, y = iris_frame()
    model = VotingClassifier(
        [("lr", LogisticRegression(max_iter=1000)), ("off", "drop"), ("nb", GaussianNB())],
        voting="soft",
        weights=[1, 9, 2],
    ).fit(X, y)
    step = build_document(model)["steps"][0]
    assert [m["name"] for m in step["estimators"]] == ["lr", "nb"]
    assert step["weights"] == [1.0, 2.0]


def test_voting_without_flatten_transform_has_no_transform():
    from sklearn.ensemble import VotingClassifier
    from sklearn.naive_bayes import GaussianNB

    X, y = iris_frame()
    model = VotingClassifier([("nb", GaussianNB())], voting="soft", flatten_transform=False).fit(X, y)
    assert "transform" not in build_document(model)["output"]["methods"]


def test_refuses_a_prefit_stacking_member_whose_predict_gives_labels():
    from sklearn.ensemble import StackingClassifier

    X, y = iris_frame()
    labels = np.array([10, 20, 30])[y]
    member = LogisticRegression(max_iter=1000).fit(X, labels)
    model = StackingClassifier([("lr", member)], final_estimator=LogisticRegression(), cv="prefit",
                               stack_method="predict").fit(X, labels)
    with pytest.raises(ExportError, match="not the ensemble's encoded labels"):
        build_document(model)


def test_refuses_an_unsupported_member_by_name():
    from sklearn.ensemble import VotingRegressor

    X, y = iris_frame()
    model = VotingRegressor([("iso", make_pipeline(Unknown(), Ridge()))]).fit(X, y)
    with pytest.raises(ExportError, match="VotingRegressor estimator 'iso' step 0 \\(Unknown\\) is not supported"):
        build_document(model)


def test_temperature_calibration_document():
    from sklearn.calibration import CalibratedClassifierCV

    X, y = iris_frame()
    try:
        model = CalibratedClassifierCV(LogisticRegression(max_iter=1000), method="temperature", cv=2).fit(X, y)
    except ValueError:
        pytest.skip("method='temperature' arrived in scikit-learn 1.8")
    step = build_document(model)["steps"][0]
    assert step["method"] == "temperature"
    for fold, cc in zip(step["calibrated"], model.calibrated_classifiers_):
        assert fold["beta"] == float(cc.calibrators[0].beta_)
        assert "calibrators" not in fold and fold["classes"] == [0, 1, 2]


def test_multilabel_one_vs_rest_refuses_a_constant_label():
    from sklearn.multiclass import OneVsRestClassifier

    X, _ = iris_frame()
    Y = np.stack([(X.iloc[:, 0] > 5.8).astype(int), np.ones(len(X), dtype=int)], axis=1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # "Label 1 is present in all training examples"
        model = OneVsRestClassifier(LogisticRegression(max_iter=1000)).fit(X, Y)
    with pytest.raises(ExportError, match="class '1' was constant in training"):
        build_document(model)


def test_transformed_target_writes_numpy_inverses_and_refuses_python_ones():
    from sklearn.compose import TransformedTargetRegressor

    X, y = iris_frame()
    model = TransformedTargetRegressor(Ridge(), func=np.log1p, inverse_func=np.expm1).fit(X, y)
    assert build_document(model)["steps"][0]["inverse"] == [{"op": "expm1"}]
    custom = TransformedTargetRegressor(Ridge(), func=lambda v: v * 2, inverse_func=lambda v: v / 2,
                                        check_inverse=False).fit(X, y)
    with pytest.raises(ExportError, match="is Python code the runtime can't run"):
        build_document(custom)


def test_a_multi_target_ridge_is_written_per_target():
    X, y = iris_frame()
    Y = np.column_stack([y, X.iloc[:, 0] * 2])
    model = Ridge().fit(X, Y)
    doc = build_document(model, sample=X.iloc[:3])
    assert doc["output"] == {"task": "regression", "methods": ["predict"], "targets": 2}
    step = doc["steps"][0]
    assert step["type"] == "MultiOutputRegressor" and [m["name"] for m in step["estimators"]] == ["0", "1"]
    assert step["estimators"][1]["steps"][0]["coef"] == model.coef_[1].tolist()
    assert np.asarray(doc["sample"]["outputs"]["predict"]).shape == (3, 2)


def test_one_vs_one_members_are_named_by_pair():
    from sklearn.multiclass import OneVsOneClassifier
    from sklearn.svm import SVC

    X, y = iris_frame()
    doc = build_document(OneVsOneClassifier(LogisticRegression(max_iter=500)).fit(X, y))
    step = doc["steps"][0]
    assert step["response"] == "decision_function"
    assert [m["name"] for m in step["estimators"]] == ["0 vs 1", "0 vs 2", "1 vs 2"]
    assert doc["output"]["methods"] == ["predict", "decision_function"]
    with pytest.raises(ExportError, match="precomputed kernel"):
        build_document(OneVsOneClassifier(SVC(kernel="precomputed")).fit(X @ X.T, y))


def test_metadata_is_written_as_plain_json(tmp_path):
    import hashlib

    from learnkit_export import file_sha256

    X, y = iris_frame()
    model = LogisticRegression(max_iter=500).fit(X, y)
    meta = {"version": "2026.12.1", "auc": 0.93, "trained_on": 150, "tags": ["churn", None], "ok": True}
    path = tmp_path / "m.lk.json"
    doc = export(model, path, metadata=meta)
    assert doc["metadata"] == meta and list(doc)[:5] == ["format", "schema_version", "exporter_version", "sklearn_version", "metadata"]
    assert file_sha256(path) == hashlib.sha256(path.read_bytes()).hexdigest()
    assert "metadata" not in build_document(model)
    for bad, match in [
        ({"auc": float("nan")}, "plain JSON"),
        ({"when": __import__("datetime").date(2026, 12, 17)}, "plain JSON"),
        ({"pair": (1, 2)}, "lists, not tuples"),
        ({1: "a"}, "string keys"),
        (["not", "a", "dict"], "must be a dict"),
    ]:
        with pytest.raises(ExportError, match=match):
            build_document(model, metadata=bad)


# ---------------------------------------------------------------------------
# Text
# ---------------------------------------------------------------------------

TEXTS = ["Refund my order", "where is my package?", "ΣΑΣ refund", "package late", "café crème", "refund now"]
INTENTS = ["refund", "shipping", "refund", "shipping", "other", "refund"]


def test_unicode_versions_match_the_runtime():
    """The exporter's Unicode versions are the runtime tables' (cpp/UnicodeTables.h)."""
    from learnkit_export._format import UNICODE_VERSIONS

    tables = (ROOT / "cpp" / "UnicodeTables.h").read_text()
    line = re.search(r"kVersions\[\] = \{([^}]*)\}", tables).group(1)
    assert tuple(re.findall(r'"([^"]+)"', line)) == UNICODE_VERSIONS


def test_text_pipeline_is_written_with_its_unicode_version():
    import unicodedata

    from sklearn.feature_extraction.text import CountVectorizer

    pipe = make_pipeline(CountVectorizer(ngram_range=(1, 2), stop_words=["my"]), LogisticRegression()).fit(TEXTS, INTENTS)
    doc = build_document(pipe, sample=TEXTS[:3], text_feature="message")
    assert doc["input"]["features"] == [{"name": "message", "type": "text"}]
    step = doc["steps"][0]
    assert step["unicode_version"] == unicodedata.unidata_version
    assert step["stop_words"] == ["my"] and step["ngram_range"] == [1, 2]
    assert step["vocabulary"] == list(pipe[0].get_feature_names_out())
    assert doc["sample"]["inputs"][0] == {"message": "Refund my order"}
    assert build_document(pipe)["input"]["features"] == [{"name": "text", "type": "text"}]


@pytest.mark.parametrize(
    "params, message",
    [
        ({"analyzer": "char"}, r"analyzer='char'\) is not supported"),
        ({"tokenizer": str.split, "token_pattern": None}, r"tokenizer=\.\.\.\) is Python code"),
        ({"preprocessor": str.lower}, r"preprocessor=\.\.\.\) is Python code"),
        ({"strip_accents": "unicode"}, r"strip_accents='unicode'\) is not supported"),
        ({"token_pattern": r"\w+"}, r"token_pattern='\\\\w\+'\) is not supported"),
    ],
)
def test_refuses_what_the_runtime_cannot_repeat(params, message):
    from sklearn.feature_extraction.text import CountVectorizer

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # token_pattern is unused with a tokenizer
        pipe = make_pipeline(CountVectorizer(**params), LogisticRegression()).fit(TEXTS, INTENTS)
    with pytest.raises(ExportError, match=message):
        build_document(pipe)


def test_refuses_a_python_with_an_unknown_unicode_version(monkeypatch):
    import unicodedata

    from sklearn.feature_extraction.text import CountVectorizer

    pipe = make_pipeline(CountVectorizer(), LogisticRegression()).fit(TEXTS, INTENTS)
    monkeypatch.setattr(unicodedata, "unidata_version", "17.0.0")
    with pytest.raises(ExportError, match=r"this Python has Unicode 17.0.0, but the runtime splits text by Unicode 13"):
        build_document(pipe)


def test_text_column_beside_others():
    from sklearn.compose import ColumnTransformer
    from sklearn.feature_extraction.text import CountVectorizer

    X = pd.DataFrame({"message": TEXTS, "spend": np.arange(6.0)})
    good = make_pipeline(
        ColumnTransformer([("text", CountVectorizer(), "message"), ("num", StandardScaler(), ["spend"])]),
        LogisticRegression(),
    ).fit(X, INTENTS)
    doc = build_document(good, sample=X)
    assert [f["type"] for f in doc["input"]["features"]] == ["text", "number"]


def test_tfidf_is_written_with_its_weights():
    from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer, TfidfVectorizer

    pipe = make_pipeline(TfidfVectorizer(sublinear_tf=True, norm="l1"), LogisticRegression()).fit(TEXTS, INTENTS)
    step = build_document(pipe)["steps"][0]
    assert step["type"] == "TfidfVectorizer" and step["norm"] == "l1" and step["sublinear_tf"] is True
    assert step["idf"] == list(pipe[0].idf_)
    plain = make_pipeline(TfidfVectorizer(use_idf=False, norm=None), LogisticRegression()).fit(TEXTS, INTENTS)
    assert build_document(plain)["steps"][0]["idf"] is None
    counts = make_pipeline(CountVectorizer(), TfidfTransformer(), LogisticRegression()).fit(TEXTS, INTENTS)
    assert [s["type"] for s in build_document(counts)["steps"]] == [
        "CountVectorizer", "TfidfTransformer", "LogisticRegression"]


def test_hashing_vectorizer_is_written_with_its_settings():
    from sklearn.feature_extraction.text import HashingVectorizer

    pipe = make_pipeline(HashingVectorizer(n_features=2**10, alternate_sign=False, norm="l1"),
                         LogisticRegression()).fit(TEXTS, INTENTS)
    step = build_document(pipe)["steps"][0]
    assert step["type"] == "HashingVectorizer"
    assert (step["n_features"], step["alternate_sign"], step["norm"]) == (1024, False, "l1")
    assert "vocabulary" not in step


@pytest.mark.parametrize("settings, message", [
    ({"n_features": 2**21}, "n_features=2097152"),
    ({"dtype": np.float32}, "dtype=float32"),
])
def test_hashing_vectorizer_refusals(settings, message):
    from sklearn.feature_extraction.text import HashingVectorizer

    # HashingVectorizer keeps nothing from fit: fit small, then change it.
    pipe = make_pipeline(HashingVectorizer(n_features=16), LogisticRegression()).fit(TEXTS, INTENTS)
    pipe[0].set_params(**settings)
    with pytest.raises(ExportError, match=re.escape(message)):
        build_document(pipe)


def test_packed_arrays_decode_to_the_plain_values():
    from learnkit_export._packed import PACK_MIN, pack_arrays

    floats = [i / 7 for i in range(PACK_MIN)]
    big_ints = [100_000 + i for i in range(PACK_MIN)]
    doc, count = pack_arrays({
        "floats": floats,
        "big_ints": big_ints,
        "small_ints": list(range(PACK_MIN)),  # shorter as JSON: stays
        "short": [0.123456789] * (PACK_MIN - 1),  # under the threshold: stays
        "nan": [None] + floats,  # None stays None
        "bools": [True] * PACK_MIN,
        "matrix": [floats[:8]] * 4,
        "ragged": [floats, floats[:3]],
        "nested": [{"coef": floats}],
    })
    assert count == 5
    assert doc["small_ints"] == list(range(PACK_MIN))
    assert doc["short"] == [0.123456789] * (PACK_MIN - 1)
    assert doc["nan"][0] is None and doc["bools"][0] is True
    assert doc["ragged"][0]["packed"] == "f64" and doc["ragged"][1] == floats[:3]

    def decode(p):
        dtype = "<i4" if p["packed"] == "i32" else "<f8"
        return np.frombuffer(base64.b64decode(p["base64"]), dtype=dtype).reshape(p["shape"]).tolist()

    assert doc["floats"]["packed"] == "f64" and decode(doc["floats"]) == floats
    assert doc["big_ints"]["packed"] == "i32" and decode(doc["big_ints"]) == big_ints
    assert doc["matrix"]["shape"] == [4, 8] and decode(doc["matrix"]) == [floats[:8]] * 4
    assert decode(doc["nested"][0]["coef"]) == floats


def test_packed_export_is_schema_2_only_when_something_is_packed(tmp_path):
    X, y = iris_frame()
    small = LogisticRegression(max_iter=500).fit(X, y)  # 3 x 4 coefficients: too few to pack
    assert build_document(small, packed=True)["schema_version"] == 1
    data = load_breast_cancer(as_frame=True)
    forest = RandomForestClassifier(n_estimators=3, max_depth=6, random_state=0).fit(data.data, data.target)
    doc = build_document(forest, packed=True)
    assert doc["schema_version"] == 2
    assert build_document(forest)["schema_version"] == 1
    assert '"packed"' in json.dumps(doc) and '"packed"' not in json.dumps(build_document(forest))


def test_runtime_reads_packed_files(tmp_path):
    binary = ROOT / "build" / "test" / "learnkit_test"
    if not binary.exists():
        pytest.skip("run `npm run test:cpp` first to build the C++ tests")
    data = load_breast_cancer(as_frame=True)
    models = {
        "forest": RandomForestClassifier(n_estimators=5, max_depth=6, random_state=0),
        "scaled_kmeans": make_pipeline(StandardScaler(), KMeans(n_clusters=6, n_init=1, random_state=0)),
    }
    for name, model in models.items():
        model.fit(data.data, data.target)
        doc = export(model, tmp_path / f"{name}.lk.json", sample=data.data.iloc[::25], packed=True)
        assert doc["schema_version"] == 2, name
    result = subprocess.run([str(binary), "--fixtures", str(tmp_path)], capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr


def test_neighbors_documents():
    X, y = load_iris(return_X_y=True)
    doc = build_document(KNeighborsClassifier(n_neighbors=4, p=3, weights="distance").fit(X, y))
    step = doc["steps"][0]
    assert step["metric"] == "minkowski" and step["p"] == 3.0 and step["weights"] == "distance"
    assert step["n_neighbors"] == 4 and len(step["points"]) == 150 and step["labels"][:2] == [0, 0]
    # p 1, 2 and infinity are written as the named metrics.
    for p, metric in [(1, "manhattan"), (2, "euclidean"), (math.inf, "chebyshev")]:
        assert build_document(KNeighborsClassifier(p=p).fit(X, y))["steps"][0]["metric"] == metric
    radius = build_document(RadiusNeighborsClassifier(radius=1.0, outlier_label="most_frequent").fit(X, y))
    assert radius["steps"][0]["radius"] == 1.0 and radius["steps"][0]["outlier_class"] == 0
    assert build_document(RadiusNeighborsClassifier().fit(X, y))["steps"][0]["outlier_class"] is None
    reg = build_document(KNeighborsRegressor(metric="cosine").fit(X, X[:, 0]))["steps"][0]
    assert reg["metric"] == "cosine" and reg["targets"][:2] == [5.1, 4.9] and "labels" not in reg


@pytest.mark.parametrize(
    "model, message",
    [
        (KNeighborsClassifier(weights=lambda d: d), "weights="),
        (KNeighborsClassifier(metric="haversine", algorithm="brute"), "metric='haversine'"),
        (KNeighborsClassifier(p=0.5, algorithm="brute"), "p >= 1"),
        (KNeighborsClassifier(metric="minkowski", metric_params={"w": np.ones(4)}), "metric_params"),
        (RadiusNeighborsClassifier(outlier_label="nowhere"), "not one of the classes"),
    ],
)
def test_neighbors_refusals(model, message):
    X, y = load_iris(return_X_y=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(X, y.astype(str) if isinstance(model, RadiusNeighborsClassifier) else y)
    with pytest.raises(ExportError, match=re.escape(message)):
        build_document(model)


def test_neighbors_refuse_float32_and_several_targets():
    X, y = load_iris(return_X_y=True)
    with pytest.raises(ExportError, match="float32"):
        build_document(KNeighborsRegressor().fit(X.astype(np.float32), y))
    with pytest.raises(ExportError, match="several targets"):
        build_document(KNeighborsRegressor().fit(X, np.column_stack([y, y])))
    doc = build_document(KNeighborsClassifier().fit(X, np.column_stack([y, y % 2])))
    assert doc["steps"][0]["type"] == "MultiOutputClassifier" and doc["output"]["classes"] == [[0, 1, 2], [0, 1]]


def test_nearest_neighbors_document():
    X, _ = load_iris(return_X_y=True)
    model = make_pipeline(StandardScaler(), NearestNeighbors(n_neighbors=3, metric="manhattan", radius=0.7)).fit(X)
    doc = build_document(model, sample=X[:4])
    step = doc["steps"][-1]
    assert doc["output"] == {"task": "neighbors", "methods": ["kneighbors"]}
    assert step["type"] == "NearestNeighbors" and step["metric"] == "manhattan" and step["n_neighbors"] == 3
    assert step["radius"] == 0.7 and "weights" not in step and len(step["points"]) == 150
    # The sample: per row, the distances, then the indices (a pipeline
    # doesn't pass kneighbors on, so through its preprocessing).
    distances, indices = model[-1].kneighbors(model[:-1].transform(X[:4]))
    assert doc["sample"]["outputs"]["kneighbors"] == np.hstack([distances, indices]).tolist()


def test_kneighbors_is_not_listed_by_other_models():
    # The runtime adds it; a runtime before 0.11 would refuse a file listing it.
    X, y = load_iris(return_X_y=True)
    assert "kneighbors" not in build_document(KNeighborsClassifier().fit(X, y))["output"]["methods"]
    assert "kneighbors" not in build_document(LocalOutlierFactor(novelty=True).fit(X))["output"]["methods"]


def test_runtime_runs_neighbors(tmp_path):
    binary = ROOT / "build" / "test" / "learnkit_test"
    if not binary.exists():
        pytest.skip("run `npm run test:cpp` first to build the C++ tests")
    X, y = load_breast_cancer(return_X_y=True)
    models = {
        "knn": make_pipeline(StandardScaler(), KNeighborsClassifier(weights="distance")),
        "radius": make_pipeline(StandardScaler(), RadiusNeighborsRegressor(radius=5.0, weights="distance")),
        "lof": make_pipeline(StandardScaler(), LocalOutlierFactor(n_neighbors=12, novelty=True)),
        "nearest": make_pipeline(StandardScaler(), NearestNeighbors(n_neighbors=6, algorithm="brute")),
    }
    for name, model in models.items():
        # Float targets: with integer ones, scikit-learn's NaN for a row with
        # no neighbours is cast to an integer.
        model.fit(X[::2], y[::2].astype(float))
        export(model, tmp_path / f"{name}.lk.json", sample=X[1::10], packed=True)
    result = subprocess.run([str(binary), "--fixtures", str(tmp_path)], capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr


def test_local_outlier_factor_document():
    X, _ = load_iris(return_X_y=True)
    model = LocalOutlierFactor(n_neighbors=200, novelty=True, contamination=0.1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # n_neighbors above the sample count
        model.fit(X)
    doc = build_document(model)
    step = doc["steps"][0]
    assert doc["output"]["task"] == "anomaly_detection"
    assert set(doc["output"]["methods"]) == {"predict", "decision_function", "score_samples"}
    assert step["n_neighbors"] == 149 and "weights" not in step
    assert step["k_distance"] == model._distances_fit_X_[:, -1].tolist() and step["lrd"] == model._lrd.tolist()
    assert step["offset"] == model.offset_


def test_refuses_a_local_outlier_factor_without_novelty():
    X, _ = load_iris(return_X_y=True)
    with pytest.raises(ExportError, match="novelty=True"):
        build_document(LocalOutlierFactor().fit(X))


def test_svm_documents():
    from sklearn.svm import SVC, SVR, OneClassSVM

    X, y = load_iris(return_X_y=True)
    model = SVC(gamma="scale").fit(X, y)
    step = build_document(model)["steps"][0]
    assert step["gamma"] == model._gamma and step["kernel"] == "rbf"
    assert step["n_support"] == model._n_support.tolist() and len(step["support_vectors"]) == sum(step["n_support"])
    assert step["rho"] == (-model._intercept_).tolist() and step["prob_a"] is None
    assert build_document(model)["output"]["methods"] == ["predict", "decision_function"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # probability=True is deprecated in 1.9
        prob = build_document(SVC(probability=True, random_state=0).fit(X, y))
    assert "predict_proba" in prob["output"]["methods"] and len(prob["steps"][0]["prob_a"]) == 3
    reg = build_document(SVR(kernel="poly", degree=2).fit(X, y))["steps"][0]
    assert reg["degree"] == 2 and isinstance(reg["rho"], float) and "offset" not in reg
    one = build_document(OneClassSVM().fit(X))
    assert one["output"]["task"] == "anomaly_detection" and "offset" in one["steps"][0]


def test_svm_refusals():
    import scipy.sparse as sp
    from sklearn.svm import SVC, SVR

    X, y = load_iris(return_X_y=True)
    with pytest.raises(ExportError, match="kernel='precomputed'"):
        build_document(SVC(kernel="precomputed").fit(X @ X.T, y))
    with pytest.raises(ExportError, match="kernel="):
        build_document(SVR(kernel=lambda a, b: a @ b.T).fit(X, y))
    with pytest.raises(ExportError, match="sparse"):
        build_document(SVR().fit(sp.csr_matrix(X), y))


def test_runtime_runs_svms(tmp_path):
    from sklearn.svm import NuSVC, NuSVR

    binary = ROOT / "build" / "test" / "learnkit_test"
    if not binary.exists():
        pytest.skip("run `npm run test:cpp` first to build the C++ tests")
    X, y = load_iris(return_X_y=True)
    for name, model in {"nu_svc": NuSVC(kernel="poly"), "nu_svr": NuSVR(kernel="sigmoid", gamma=0.05)}.items():
        model.fit(X, y.astype(float) if name == "nu_svr" else y)
        export(model, tmp_path / f"{name}.lk.json", sample=X[::5], packed=True)
    result = subprocess.run([str(binary), "--fixtures", str(tmp_path)], capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr


def test_mlp_documents():
    from sklearn.neural_network import MLPClassifier, MLPRegressor

    X, y = load_iris(return_X_y=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # convergence
        clf = MLPClassifier(hidden_layer_sizes=(5, 4), max_iter=20, random_state=0).fit(X, y)
        reg = MLPRegressor(hidden_layer_sizes=(3,), max_iter=20, random_state=0).fit(X, np.column_stack([y, y]))
    step = build_document(clf)["steps"][0]
    assert step["activation"] == "relu" and step["out_activation"] == "softmax"
    assert [len(layer["intercept"]) for layer in step["layers"]] == [5, 4, 3]
    assert step["layers"][0]["coef"] == clf.coefs_[0].tolist()
    doc = build_document(reg)
    assert doc["output"]["targets"] == 2 and doc["output"]["methods"] == ["predict"]


def test_mlp_refusals():
    from sklearn.neural_network import MLPClassifier, MLPRegressor

    X, y = load_iris(return_X_y=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        float32 = MLPRegressor(max_iter=5, random_state=0).fit(X.astype(np.float32), y.astype(np.float32))
    with pytest.raises(ExportError, match="float32"):
        build_document(float32)


def _booster_libraries():
    """xgboost and lightgbm, or skip: they're optional."""
    try:
        import lightgbm
        import xgboost
    except (ImportError, OSError) as e:  # OSError: no OpenMP runtime on macOS
        pytest.skip(f"xgboost and lightgbm aren't usable here: {e}")
    return xgboost, lightgbm


def test_booster_refusals():
    xgboost, lightgbm = _booster_libraries()
    X, y = load_breast_cancer(return_X_y=True)
    small = dict(n_estimators=3, max_depth=2)
    with pytest.raises(ExportError, match="missing=0"):
        build_document(xgboost.XGBClassifier(missing=0.0, **small).fit(X, y))
    with pytest.raises(ExportError, match="objective 'binary:hinge' isn't supported"):
        build_document(xgboost.XGBClassifier(objective="binary:hinge", **small).fit(X, y))
    # pandas categories must reach the booster as the app's rows hold them.
    frame = pd.DataFrame({"a": pd.Categorical(["x", "y"] * 50), "b": np.arange(100.0)})
    from sklearn.compose import ColumnTransformer

    keep = ColumnTransformer([("keep", "passthrough", ["a", "b"])], verbose_feature_names_out=False)
    piped = make_pipeline(keep.set_output(transform="pandas"), xgboost.XGBClassifier(enable_categorical=True, **small))
    with pytest.raises(ExportError, match="pandas categorical columns must be the first step"):
        build_document(piped.fit(frame, np.arange(100) % 2))
    with pytest.raises(ExportError, match="LGBMRegressor with objective 'binary' isn't supported"):
        build_document(lightgbm.LGBMRegressor(objective="binary", verbose=-1, **small).fit(X, y))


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


def _catboost():
    """catboost, or skip: it's optional."""
    try:
        import catboost
    except (ImportError, OSError) as e:
        pytest.skip(f"catboost isn't usable here: {e}")
    return catboost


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
    with pytest.raises(ExportError, match="CatBoostRegressor with loss_function 'RMSEWithUncertainty' isn't supported"):
        build_document(catboost.CatBoostRegressor(loss_function="RMSEWithUncertainty", **small).fit(X[["price"]], y))
    moved = catboost.CatBoostClassifier(**small).fit(X[["price"]], y)
    moved.set_probability_threshold(0.3)
    with pytest.raises(ExportError, match="a probability threshold of 0.3 isn't supported"):
        build_document(moved)
    words = X.assign(note=np.where(y == 1, "fine thanks", "too dear by far"))
    texts = catboost.CatBoostClassifier(text_features=["note"], cat_features=["shop"], **small).fit(words, y)
    with pytest.raises(ExportError, match="CatBoostClassifier with text features isn't supported"):
        build_document(texts)
    with pytest.raises(UnsupportedStepError, match="CatBoostRanker"):
        build_document(catboost.CatBoostRanker(**small).fit(X[["price"]], y, group_id=np.arange(len(y)) // 10))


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


@pytest.mark.parametrize("version, fields", [("1.6.1", {"ties": "last", "zero_sum": "nan"}),
                                             ("1.7.2", {"ties": "last"}), ("1.8.0", {}), ("1.10.0", {})])
def test_one_vs_rest_records_old_tie_rules(monkeypatch, version, fields):
    # scikit-learn before 1.8 takes the last of tied classes; before 1.7 its
    # predict_proba divides a row summing to 0 by 0.
    from sklearn.multiclass import OneVsRestClassifier
    from learnkit_export._steps import _base

    X, y = load_iris(return_X_y=True)
    model = OneVsRestClassifier(LogisticRegression(max_iter=500)).fit(X, y)
    monkeypatch.setattr(_base, "sklearn_version", lambda: version)
    step = build_document(model)["steps"][0]
    assert {k: step[k] for k in ("ties", "zero_sum") if k in step} == fields


def test_refuses_float32_arithmetic():
    # A vectorizer's float32 output, and a linear model fitted on float32 data
    # (its coef_ stays float32 and it computes in float32), don't match.
    from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

    texts = ["a cat", "a dog", "the cat sat", "dogs and cats"] * 5
    labels = [0, 1, 0, 1] * 5
    for vec in (TfidfVectorizer(dtype=np.float32), CountVectorizer(dtype=np.float32)):
        with pytest.raises(ExportError, match=r"\(dtype=float32\) is not supported: use float64"):
            build_document(vec.fit(texts))
    X, y = load_iris(return_X_y=True)
    logistic = LogisticRegression(max_iter=500).fit(X.astype(np.float32), y)
    if logistic.coef_.dtype == np.float32:  # before 1.9.1, LogisticRegression fits in float64 anyway
        with pytest.raises(ExportError, match="LogisticRegression was fitted on float32 data"):
            build_document(logistic)
    else:
        build_document(logistic)
    with pytest.raises(ExportError, match="Ridge was fitted on float32 data"):
        build_document(Ridge().fit(X.astype(np.float32), y))


def test_sample_float32_bools_and_positions(tmp_path):
    binary = ROOT / "build" / "test" / "learnkit_test"
    X, y = load_breast_cancer(return_X_y=True)
    # A float32 sample: scikit-learn's outputs of its values as float64, which
    # the runtime reads (a StandardScaler keeps float32 otherwise).
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(X, y)
    doc = build_document(model, sample=X[:5].astype(np.float32))
    # The same batch (BLAS may round one row and five differently).
    assert doc["sample"]["outputs"]["predict_proba"] == model.predict_proba(
        X[:5].astype(np.float32).astype(np.float64)).tolist()
    # Boolean columns (pd.get_dummies) are 0 and 1.
    df = pd.DataFrame({"a": [True, False] * 10, "b": np.arange(20.0)})
    bools = build_document(LinearRegression().fit(df, df.b * 2), sample=df.iloc[:2])
    assert bools["sample"]["inputs"][0] == {"a": 1, "b": 0.0}
    # A model fitted on an array takes a DataFrame sample's columns by position.
    plain = build_document(StandardScaler().fit(X), sample=pd.DataFrame(X[:2], columns=[f"c{i}" for i in range(30)]))
    assert list(plain["sample"]["inputs"][0]) == [f"x{i}" for i in range(30)]
    with pytest.raises(ExportError, match="sample has no column 'b'"):
        build_document(LinearRegression().fit(df, df.b), sample=df[["a"]])
    if binary.exists():
        for name, d in [("f32", doc), ("bools", bools), ("plain", plain)]:
            (tmp_path / f"{name}.lk.json").write_text(json.dumps(d))
        result = subprocess.run([str(binary), "--fixtures", str(tmp_path)], capture_output=True, text=True)
        assert result.returncode == 0, result.stdout + result.stderr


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


def test_refuses_pipelines_the_runtime_refuses():
    from sklearn.cluster import KMeans
    from sklearn.compose import make_column_transformer
    from sklearn.preprocessing import OneHotEncoder
    from sklearn.feature_extraction.text import TfidfVectorizer

    X, y = load_iris(return_X_y=True)
    with pytest.raises(ExportError, match=r"step 0 \(KMeans\) is a clustering model in the middle of the pipeline"):
        build_document(make_pipeline(KMeans(3, n_init=3, random_state=0), LogisticRegression(max_iter=500)).fit(X, y))
    # One column as text in one branch and categories in another.
    df = pd.DataFrame({"t": ["a cat", "a dog", "cat dog", "the cat"] * 10, "n": np.arange(40.0)})
    labels = np.arange(40) % 2
    both = make_pipeline(
        make_column_transformer((TfidfVectorizer(), "t"), (OneHotEncoder(handle_unknown="ignore"), ["t"])),
        LogisticRegression(),
    ).fit(df, labels)
    with pytest.raises(ExportError, match="column 't' is read as text by 'tfidfvectorizer' and as category by"):
        build_document(both)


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


def test_glm_links():
    from sklearn.linear_model import PoissonRegressor, TweedieRegressor

    X, _ = iris_frame()
    y = X["petal length (cm)"] + 1
    X = X.drop(columns="petal length (cm)")
    assert build_document(PoissonRegressor().fit(X, y))["steps"][0]["link"] == "log"
    assert build_document(TweedieRegressor(power=0).fit(X, y))["steps"][0]["link"] == "identity"
    assert build_document(TweedieRegressor(power=0, link="log").fit(X, y))["steps"][0]["link"] == "log"
    assert "link" not in build_document(Ridge().fit(X, y))["steps"][0]


def test_score_fields():
    """0.20: the GLMs' deviance power, a LogisticRegressionCV's own scoring and
    a natively multi-output classifier's flag, which score needs."""
    from sklearn.linear_model import GammaRegressor, LogisticRegressionCV, PoissonRegressor, TweedieRegressor
    from sklearn.tree import DecisionTreeClassifier

    X, labels = iris_frame()
    y = X["petal length (cm)"] + 1
    X = X.drop(columns="petal length (cm)")
    assert build_document(PoissonRegressor().fit(X, y))["steps"][0]["power"] == 1.0
    assert build_document(GammaRegressor().fit(X, y))["steps"][0]["power"] == 2.0
    assert build_document(TweedieRegressor(power=1.5).fit(X, y))["steps"][0]["power"] == 1.5
    assert "power" not in build_document(Ridge().fit(X, y))["steps"][0]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert "scoring" not in build_document(LogisticRegressionCV(cv=2, max_iter=50).fit(X, labels))["steps"][0]
        cv = LogisticRegressionCV(cv=2, max_iter=50, scoring="neg_log_loss").fit(X, labels)
    assert build_document(cv)["steps"][0]["scoring"] == "neg_log_loss"
    two = np.column_stack([labels, labels])
    assert build_document(DecisionTreeClassifier(max_depth=2).fit(X, two))["steps"][0]["native"] is True


def test_dummy_classifier_refuses_random_strategies():
    from sklearn.dummy import DummyClassifier

    X, y = iris_frame()
    for strategy in ("stratified", "uniform"):
        with pytest.raises(ExportError, match=f"strategy='{strategy}' draws at random"):
            export(DummyClassifier(strategy=strategy).fit(X, y))
    doc = build_document(DummyClassifier(strategy="constant", constant=1).fit(X, y))
    assert doc["steps"][0] == {"type": "DummyClassifier", "proba": [0.0, 1.0, 0.0], "predict": 1}


def test_ridge_classifier_multilabel():
    from sklearn.linear_model import RidgeClassifier

    X, y = iris_frame()
    Y = np.column_stack([y == 0, X.iloc[:, 0] > 5.8]).astype(int)  # two labels: a decision each
    model = RidgeClassifier().fit(X, Y)
    doc = build_document(model, sample=X.iloc[:4])
    assert doc["schema_version"] == 3
    assert doc["output"]["classes"] == [[0, 1], [0, 1]]
    assert len(doc["steps"][0]["coef"]) == 2
    assert doc["sample"]["outputs"]["predict"] == model.predict(X.iloc[:4]).tolist()


def test_ransac_is_written_as_its_estimator():
    from sklearn.linear_model import RANSACRegressor

    X, _ = iris_frame()
    y = X.pop("petal length (cm)")
    model = RANSACRegressor(make_pipeline(StandardScaler(), Ridge()), min_samples=40, random_state=0).fit(X, y)
    doc = build_document(model, sample=X.iloc[:5])
    assert [s["type"] for s in doc["steps"]] == ["StandardScaler", "Ridge"]
    assert [f["name"] for f in doc["input"]["features"]] == list(X.columns)
    np.testing.assert_allclose(doc["sample"]["outputs"]["predict"], model.predict(X.iloc[:5]))


def test_refuses_a_one_class_svm_fitted_on_float32():
    # Its coef_ stays float32, and scikit-learn then scores float32 rows in
    # float32 (a float32 encoder before it gives such rows).
    from sklearn.linear_model import SGDOneClassSVM
    from sklearn.preprocessing import OneHotEncoder

    X, _ = load_iris(return_X_y=True)
    with pytest.raises(ExportError, match="SGDOneClassSVM was fitted on float32 data"):
        build_document(SGDOneClassSVM(random_state=0).fit(X.astype(np.float32)))
    df = pd.DataFrame({"c": ["x", "y", "z", "x"] * 10, "d": ["p", "q"] * 20})
    encoded = make_pipeline(OneHotEncoder(dtype=np.float32, sparse_output=False), SGDOneClassSVM(random_state=0))
    with pytest.raises(ExportError, match="SGDOneClassSVM was fitted on float32 data"):
        build_document(encoded.fit(df))
    build_document(SGDOneClassSVM(random_state=0).fit(X))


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


def test_refuses_a_sample_with_strings_where_the_model_reads_numbers():
    # A Dummy model fits on anything, and scikit-learn reads number-like
    # strings as numbers; the runtime refuses a file with either.
    from sklearn.dummy import DummyClassifier, DummyRegressor

    df = pd.DataFrame({"city": ["a", "b", "c", "a"] * 5, "n": np.arange(20.0)})
    for model in (DummyClassifier().fit(df, np.arange(20) % 2), DummyRegressor().fit(df, np.arange(20.0))):
        with pytest.raises(ExportError, match=r"sample column 'city' holds a string \('a'\)"):
            build_document(model, sample=df.iloc[:5])
    numbers = pd.DataFrame({"a": ["1.5", "2.5", "3.5", "4.5"] * 5, "n": np.arange(20.0)})
    with pytest.raises(ExportError, match=r"sample column 'a' holds a string \('1.5'\)"):
        build_document(Ridge().fit(numbers, np.arange(20.0)), sample=numbers.iloc[:5])


def test_refuses_a_classifier_fitted_on_one_class():
    from sklearn.dummy import DummyClassifier
    from sklearn.tree import DecisionTreeClassifier

    X, y = load_iris(return_X_y=True)
    for model in (DummyClassifier(), DecisionTreeClassifier()):
        with pytest.raises(ExportError, match=r"was fitted on one class \(0\)"):
            build_document(model.fit(X, np.zeros(len(X), dtype=int)))
def test_searches_are_written_as_their_best_estimator():
    from sklearn.model_selection import GridSearchCV

    X, y = iris_frame()
    search = GridSearchCV(make_pipeline(StandardScaler(), LogisticRegression()), {"logisticregression__C": [0.1, 1]},
                          cv=3).fit(X, y)
    doc = build_document(search, sample=X.iloc[:5])
    assert [s["type"] for s in doc["steps"]] == ["StandardScaler", "LogisticRegression"]
    assert doc["steps"][1]["coef"] == search.best_estimator_[-1].coef_.tolist()
    with pytest.raises(ExportError, match="refit=False"):
        export(GridSearchCV(LogisticRegression(), {"C": [0.1, 1]}, cv=3, refit=False).fit(X, y))


def test_fixed_threshold_document():
    from sklearn.model_selection import FixedThresholdClassifier

    X, y = load_breast_cancer(return_X_y=True, as_frame=True)
    labels = y.map({0: "malignant", 1: "benign"})
    model = FixedThresholdClassifier(make_pipeline(StandardScaler(), LinearSVC()), threshold=0.25,
                                     pos_label="benign", response_method="decision_function").fit(X, labels)
    step = build_document(model)["steps"][0]
    assert {k: step[k] for k in ("type", "response", "threshold", "pos_label")} == {
        "type": "FixedThresholdClassifier", "response": "decision_function", "threshold": 0.25, "pos_label": 0}
    assert [s["type"] for s in step["estimator"]["steps"]] == ["StandardScaler", "LinearSVC"]


def test_adaboost_document():
    from sklearn.ensemble import AdaBoostClassifier

    X, y = load_iris(return_X_y=True)
    model = AdaBoostClassifier(n_estimators=7, random_state=0).fit(X, y)
    step = build_document(model)["steps"][0]
    assert step["type"] == "AdaBoostClassifier" and len(step["estimators"]) == len(model.estimators_)
    assert step["weights"] == model.estimator_weights_[: len(model.estimators_)].tolist()
    assert step["norm"] == float(model.estimator_weights_.sum())


def test_bagging_members_keep_their_features_and_classes():
    from sklearn.ensemble import BaggingClassifier
    from sklearn.naive_bayes import GaussianNB

    X, y = load_iris(return_X_y=True)
    # A pipeline doesn't take sample_weight, so each member is fitted on its
    # draw alone and can miss a class.
    model = BaggingClassifier(make_pipeline(StandardScaler(), GaussianNB()), n_estimators=8, max_samples=6,
                              max_features=0.5, random_state=0)
    model.fit(X, y)
    step = build_document(model)["steps"][0]
    for member, est, features in zip(step["estimators"], model.estimators_, model.estimators_features_):
        assert member["features"] == list(features)
        assert member["classes"] == est[-1].classes_.tolist()
    assert any(len(m["classes"]) < 3 for m in step["estimators"])  # a bootstrap that missed a class
    assert step["log_proba"] == "members"


def test_nearest_centroid_records_how_predict_decides():
    from sklearn.neighbors import NearestCentroid

    X, y = load_breast_cancer(return_X_y=True)
    assert build_document(NearestCentroid().fit(X, y))["steps"][0]["uniform"] is True
    assert build_document(NearestCentroid(priors="empirical").fit(X, y))["steps"][0]["uniform"] is False


def test_isotonic_regression_refuses_float32():
    from sklearn.isotonic import IsotonicRegression

    x = np.linspace(0, 1, 20)
    model = IsotonicRegression().fit(x.astype(np.float32).reshape(-1, 1), x ** 2)
    with pytest.raises(ExportError, match="float32"):
        build_document(model)
    doc = build_document(IsotonicRegression(out_of_bounds="nan").fit(x.reshape(-1, 1), x ** 2))
    assert doc["input"]["features"] == [{"name": "x0", "type": "number"}]
    assert "low" not in doc["steps"][0] and doc["output"]["methods"] == ["predict", "transform"]


def test_random_trees_embedding_lists_the_encoders_leaves():
    from sklearn.ensemble import RandomTreesEmbedding

    X, _ = load_iris(return_X_y=True)
    model = RandomTreesEmbedding(n_estimators=4, max_depth=3, random_state=0).fit(X)
    doc = build_document(model)
    step = doc["steps"][0]
    assert step["leaves"] == [c.tolist() for c in model.one_hot_encoder_.categories_]
    assert all(t["value"] == [] for t in step["trees"])
    assert doc["output"] == {**doc["output"], "task": "transform", "methods": ["transform"]}


def test_transformer_weights():
    from sklearn.compose import ColumnTransformer
    from sklearn.pipeline import FeatureUnion
    from sklearn.preprocessing import MinMaxScaler, StandardScaler

    X, _ = iris_frame()
    ct = ColumnTransformer([("a", StandardScaler(), [0, 1]), ("b", "passthrough", [2])],
                           transformer_weights={"a": 2.0}).fit(X)
    doc = build_document(ct, sample=X.iloc[:3])
    assert doc["schema_version"] == 4
    assert [t.get("weight") for t in doc["steps"][0]["transformers"]] == [2.0, None]
    unweighted = build_document(ColumnTransformer([("a", StandardScaler(), [0, 1])]).fit(X))
    assert unweighted["schema_version"] == 1

    union = FeatureUnion([("s", StandardScaler()), ("m", MinMaxScaler()), ("d", "drop")],
                         transformer_weights={"m": 0.5}).fit(X)
    doc = build_document(union, sample=X.iloc[:3])
    assert doc["schema_version"] == 1  # an older runtime refuses the step, so no new version
    step = doc["steps"][0]
    assert step["type"] == "FeatureUnion" and [t["name"] for t in step["transformers"]] == ["s", "m"]
    assert "columns" not in step["transformers"][0] and step["transformers"][1]["weight"] == 0.5
    with pytest.raises(ExportError, match="drops every transformer"):
        export(FeatureUnion([("d", "drop")]).fit(X))


def test_bagging_regressor_refuses_several_targets():
    from sklearn.ensemble import BaggingRegressor
    from sklearn.tree import DecisionTreeRegressor

    X, y = iris_frame()
    Y = np.column_stack([y, -y])
    model = BaggingRegressor(DecisionTreeRegressor(max_depth=3), n_estimators=3, random_state=0).fit(X, Y)
    with pytest.raises(ExportError, match="several target columns"):
        build_document(model)


def test_refuses_float32_fits_computed_in_float32():
    from sklearn.neighbors import KNeighborsRegressor
    from sklearn.preprocessing import PowerTransformer

    X, y = iris_frame()
    with pytest.raises(ExportError, match="float32"):
        build_document(PowerTransformer().fit(X.to_numpy(np.float32)))
    with pytest.raises(ExportError, match="float32"):
        build_document(KNeighborsRegressor().fit(X, y.to_numpy(np.float32)))


def test_isotonic_inside_a_wrapper_is_refused():
    from sklearn.isotonic import IsotonicRegression
    from sklearn.multioutput import MultiOutputRegressor

    x = np.linspace(0, 1, 30)[:, None]
    model = MultiOutputRegressor(IsotonicRegression()).fit(x, np.column_stack([x[:, 0], -x[:, 0]]))
    with pytest.raises(ExportError, match="IsotonicRegression inside a wrapper"):
        build_document(model)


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
    with pytest.raises(ExportError, match="dtype"):
        build_document(DictVectorizer(dtype=np.float32).fit(X))
    with pytest.raises(ExportError, match="list of strings"):
        build_document(DictVectorizer().fit(X), sample=[{"city": ["a", "b"]}])


def test_projections_refuse_float32_fits():
    from sklearn.decomposition import FastICA

    X, _ = iris_frame()
    model = FastICA(n_components=2, random_state=0).fit(X.to_numpy(dtype=np.float32))
    with pytest.raises(ExportError, match="FastICA was fitted on float32 data"):
        build_document(model)


def test_lda_lsqr_has_no_transform():
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

    X, y = iris_frame()
    doc = build_document(LinearDiscriminantAnalysis(solver="lsqr").fit(X, y))
    assert "transform" not in doc["output"]["methods"] and doc["steps"][0]["transform"] is None


def test_pls_with_several_targets_predicts_each():
    from sklearn.cross_decomposition import PLSRegression

    X, _ = iris_frame()
    Y = np.column_stack([X.iloc[:, 0] * 2, X.iloc[:, 1] - 1])
    doc = build_document(PLSRegression(n_components=2).fit(X.iloc[:, 2:], Y))
    assert doc["output"]["targets"] == 2 and doc["output"]["methods"] == ["predict"]


def test_kernel_steps_refuse_what_the_runtime_cant_compute():
    from sklearn.cluster import FeatureAgglomeration
    from sklearn.decomposition import KernelPCA
    from sklearn.kernel_approximation import Nystroem

    X, _ = iris_frame()
    with pytest.raises(ExportError, match="KernelPCA\\(kernel='precomputed'\\) is not supported"):
        K = X.to_numpy() @ X.to_numpy().T
        build_document(KernelPCA(n_components=2, kernel="precomputed").fit(K))
    with pytest.raises(ExportError, match="kernel_params"):
        build_document(Nystroem(kernel="poly", kernel_params={"degree": 2}, n_components=5, random_state=0).fit(X))
    with pytest.raises(ExportError, match="pooling_func='var'"):
        build_document(FeatureAgglomeration(n_clusters=2, pooling_func=np.var).fit(X))


def test_feature_agglomeration_is_a_transformer():
    from sklearn.cluster import FeatureAgglomeration

    X, y = iris_frame()
    doc = build_document(make_pipeline(FeatureAgglomeration(n_clusters=2), LogisticRegression()).fit(X, y))
    assert [s["type"] for s in doc["steps"]] == ["FeatureAgglomeration", "LogisticRegression"]


def test_sparse_coding_refuses_lasso_cd():
    from sklearn.decomposition import SparseCoder

    coder = SparseCoder(dictionary=np.eye(3), transform_algorithm="lasso_cd")
    with pytest.raises(ExportError, match="'lasso_lars', which finds the same lasso solution exactly"):
        build_document(coder.fit(np.ones((2, 3))))


def test_shuffled_nmf_needs_an_integer_random_state():
    from sklearn.decomposition import NMF

    X, _ = iris_frame()
    with pytest.raises(ExportError, match="needs an integer random_state"):
        build_document(NMF(n_components=2, shuffle=True, random_state=np.random.RandomState(0)).fit(X))
    doc = build_document(NMF(n_components=2, shuffle=True, random_state=3, max_iter=50).fit(X))
    assert len(doc["steps"][0]["permutations"]) == 50


def test_nmf_sample_is_scored_row_by_row():
    # scikit-learn's NMF transform of a batch depends on the batch; the
    # runtime's answer is the row's alone, so the sample is scored that way.
    from sklearn.decomposition import NMF

    X, y = iris_frame()
    model = make_pipeline(NMF(n_components=3, random_state=0, max_iter=500), LogisticRegression()).fit(X, y)
    rows = X.iloc[::15]
    doc = build_document(model, sample=rows)
    one_by_one = np.vstack([model.predict_proba(rows.iloc[[i]]) for i in range(len(rows))])
    assert np.array_equal(np.array(doc["sample"]["outputs"]["predict_proba"]), one_by_one)


def test_gaussian_processes_refuse_what_the_runtime_cannot_repeat():
    from sklearn.gaussian_process import GaussianProcessClassifier, GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import Matern, PairwiseKernel

    X, y = iris_frame()
    one_vs_one = GaussianProcessClassifier(multi_class="one_vs_one", random_state=0).fit(X, y)
    with pytest.raises(ExportError, match="one_vs_one has no predict_proba"):
        build_document(one_vs_one)
    bessel = GaussianProcessRegressor(Matern(nu=0.7), optimizer=None).fit(X, y)
    with pytest.raises(ExportError, match=r"Matern\(nu=0.7\) is not supported"):
        build_document(bessel)
    pairwise = GaussianProcessRegressor(PairwiseKernel(metric="laplacian"), optimizer=None).fit(X, y)
    with pytest.raises(ExportError, match="kernel PairwiseKernel is not supported"):
        build_document(pairwise)


def test_covariance_documents():
    from sklearn.covariance import EllipticEnvelope, LedoitWolf

    X, _ = iris_frame()
    doc = build_document(make_pipeline(StandardScaler(), LedoitWolf()).fit(X), sample=X.iloc[:5])
    assert doc["output"] == {"task": "covariance", "methods": ["mahalanobis"]}
    assert len(doc["sample"]["outputs"]["mahalanobis"]) == 5
    envelope = build_document(EllipticEnvelope(random_state=0).fit(X))
    assert envelope["output"]["methods"] == ["predict", "decision_function", "score_samples", "mahalanobis"]


def test_bayesian_ridge_std_centres_from_scikit_learn_1_9():
    from sklearn.linear_model import ARDRegression, BayesianRidge

    X, y = iris_frame()
    std = build_document(BayesianRidge().fit(X, y))["steps"][0]["std"]
    assert std["columns"] is None and len(std["sigma"]) == X.shape[1]
    centred = tuple(int(v) for v in sklearn.__version__.split(".")[:2]) >= (1, 9)
    assert (std["center"] is not None) == centred
    ard = ARDRegression().fit(X, y)
    kept = build_document(ard)["steps"][0]["std"]["columns"]
    assert kept == [int(i) for i in np.flatnonzero(ard.lambda_ < ard.threshold_lambda)]


def test_gaussian_process_classifier_sample_uses_the_lower_triangle(tmp_path):
    # SciPy 1.18's cholesky(lower=True) leaves values above the diagonal
    # from 33 points up; scikit-learn's predict_proba reads them.
    from sklearn.gaussian_process import GaussianProcessClassifier

    binary = ROOT / "build" / "test" / "learnkit_test"
    if not binary.exists():
        pytest.skip("run `npm run test:cpp` first to build the C++ tests")
    X, y = iris_frame()
    model = make_pipeline(StandardScaler(), GaussianProcessClassifier(random_state=0)).fit(X, y)
    doc = build_document(model, sample=X.iloc[::10])
    proba = np.asarray(doc["sample"]["outputs"]["predict_proba"], dtype=float)
    assert np.isfinite(proba).all()
    export(model, tmp_path / "gpc.lk.json", sample=X.iloc[::10])
    result = subprocess.run([str(binary), "--fixtures", str(tmp_path)], capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr


def test_binary_files_hold_each_list_in_its_narrowest_type(tmp_path):
    from learnkit_export import to_binary

    X, y = load_breast_cancer(return_X_y=True, as_frame=True)  # trees with lists past RAW_MIN
    model = RandomForestClassifier(n_estimators=3, random_state=0).fit(X, y)
    path = tmp_path / "forest.lkb"
    doc = export(model, path, sample=X.iloc[:5])
    data = path.read_bytes()
    assert data == to_binary(doc) and data[:4] == b"LKB1"
    length = int.from_bytes(data[4:8], "little")
    header = json.loads(data[8 : 8 + length])
    assert header["schema_version"] >= 2 and header["sample"] == doc["sample"]
    tree = header["steps"][0]["trees"][0]
    assert tree["feature"]["raw"] == "i8" and tree["threshold"]["raw"] in ("f32", "f64")
    assert all(ref["offset"] % 8 == 0 for ref in tree.values() if isinstance(ref, dict))
    assert (8 + length + (-(8 + length)) % 8) % 8 == 0
    # .lk.json stays JSON; binary=True writes binary to any path.
    export(model, tmp_path / "forest.lk.json")
    assert (tmp_path / "forest.lk.json").read_bytes()[:1] == b"{"
    export(model, tmp_path / "forest.bin", binary=True)
    assert (tmp_path / "forest.bin").read_bytes()[:4] == b"LKB1"


def test_every_fixture_as_a_binary_file_matches_its_json(tmp_path):
    """Converts every parity fixture (packed ones too) and checks each against
    its JSON in learnkit_test, bit for bit."""
    import shutil

    from learnkit_export import to_binary

    binary = ROOT / "build" / "test" / "learnkit_test"
    if not binary.exists():
        pytest.skip("run `npm run test:cpp` first to build the C++ tests")
    fixtures = sorted((ROOT / "test" / "fixtures").glob("*.lk.json"))
    for f in fixtures:
        shutil.copy(f, tmp_path / f.name)
        expected = f.with_name(f.name.replace(".lk.json", ".expected.json"))
        if expected.exists():
            shutil.copy(expected, tmp_path / expected.name)
        doc = json.loads(f.read_text())
        (tmp_path / f.name.replace(".lk.json", ".lkb")).write_bytes(to_binary(doc))
    result = subprocess.run([str(binary), "--fixtures", str(tmp_path)], capture_output=True, text=True)
    assert result.returncode == 0, result.stdout[-4000:] + result.stderr[-2000:]
    assert f"{len(fixtures)} as binary files" in result.stdout


def _runtime_checks(folder):
    binary = ROOT / "build" / "test" / "learnkit_test"
    if not binary.exists():
        pytest.skip("run `npm run test:cpp` first to build the C++ tests")
    result = subprocess.run([str(binary), "--fixtures", str(folder)], capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr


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


def test_gaussian_process_classifier_in_a_wrapper_is_scored_on_the_lower_triangle(tmp_path):
    # As test_gaussian_process_classifier_sample_uses_the_lower_triangle,
    # for a classifier that isn't the model's last step.
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.ensemble import BaggingClassifier, StackingClassifier, VotingClassifier
    from sklearn.gaussian_process import GaussianProcessClassifier
    from sklearn.multiclass import OneVsRestClassifier
    from sklearn.naive_bayes import GaussianNB
    from learnkit_export._export import _gpc_models

    X, y = iris_frame()
    gpc = lambda: GaussianProcessClassifier(optimizer=None)  # noqa: E731
    wrappers = {
        "ovr": OneVsRestClassifier(gpc()),
        "bagging": BaggingClassifier(gpc(), n_estimators=2, random_state=0),
        "calibrated": CalibratedClassifierCV(gpc(), cv=2),
        "stacking": StackingClassifier([("gp", gpc()), ("nb", GaussianNB())], cv=2),
        "voting": VotingClassifier([("gp", make_pipeline(StandardScaler(), gpc()))], voting="soft"),
    }
    for name, model in wrappers.items():
        model.fit(X, y)
        assert _gpc_models(model), name
        export(model, tmp_path / f"{name}.lk.json", sample=X.iloc[::5])
    assert len(_gpc_models(wrappers["ovr"])) == 3 and _gpc_models(LogisticRegression().fit(X, y)) == []
    _runtime_checks(tmp_path)


def test_a_whole_number_sample_is_scored_as_doubles(tmp_path):
    # scikit-learn truncates an integer input in these; the app passes doubles.
    from sklearn.kernel_approximation import AdditiveChi2Sampler
    from sklearn.mixture import GaussianMixture

    X = (iris_frame()[0] * 10).round().astype(np.int64)
    chi2 = AdditiveChi2Sampler().fit(X)
    doc = build_document(chi2, sample=X.iloc[:5])
    assert doc["sample"]["outputs"]["transform"] == chi2.transform(X.iloc[:5].astype(float)).tolist()
    assert doc["sample"]["inputs"][0] == {c: int(v) for c, v in X.iloc[0].items()}  # the inputs as given
    mixture = GaussianMixture(2, random_state=0).fit(X)
    for name, sample in (("frame", X.iloc[::9]), ("array", X.to_numpy()[::9]), ("lists", X.to_numpy()[::9].tolist())):
        fitted = mixture if name == "frame" else GaussianMixture(2, random_state=0).fit(X.to_numpy())
        doc = export(fitted, tmp_path / f"mixture_{name}.lk.json", sample=sample)
        expected = fitted.score_samples(np.asarray(sample, dtype=float))
        assert np.array_equal(np.ravel(doc["sample"]["outputs"]["score_samples"]), expected)
    _runtime_checks(tmp_path)


def test_count_sketch_noise_that_later_steps_read_is_refused(tmp_path):
    # With 4 features and 12 components some columns are never reached:
    # scikit-learn's FFT leaves about 1e-16 there, and a scaler fitted on
    # that divides by it.
    from sklearn.kernel_approximation import PolynomialCountSketch
    from sklearn.preprocessing import MinMaxScaler
    from learnkit_export._export import _count_sketch_dead_columns

    X, y = iris_frame()
    sketch = lambda: PolynomialCountSketch(n_components=12, random_state=0)  # noqa: E731
    dead = _count_sketch_dead_columns(sketch().fit(X))
    assert dead and np.abs(sketch().fit(X).transform(X)[:, dead]).max() < 1e-12
    for scaler in (StandardScaler(), MinMaxScaler()):
        with pytest.raises(ExportError, match="rounding noise"):
            build_document(make_pipeline(sketch(), scaler).fit(X), sample=X.iloc[::10])
    # Steps that don't magnify the noise, the sketch alone, and no sample.
    export(make_pipeline(sketch(), LogisticRegression(max_iter=2000)).fit(X, y), tmp_path / "logistic.lk.json",
           sample=X.iloc[::10])
    export(sketch().fit(X), tmp_path / "alone.lk.json", sample=X.iloc[::10])
    build_document(make_pipeline(sketch(), StandardScaler()).fit(X))
    wide = load_breast_cancer(as_frame=True).data
    assert _count_sketch_dead_columns(PolynomialCountSketch(n_components=12, random_state=0).fit(wide)) == []
    _runtime_checks(tmp_path)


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


def test_feature_hasher_rows():
    """0.20: FeatureHasher's samples go in the file as given, under
    hashed_feature when it comes first; inside a ColumnTransformer, its
    column is hashed."""
    from sklearn.compose import ColumnTransformer
    from sklearn.feature_extraction import FeatureHasher

    rows = [{"city": "paris", "visits": 3}, {"dog": 1.5}, {}] * 10
    y = np.arange(30) % 2
    doc = build_document(
        make_pipeline(FeatureHasher(n_features=16), LogisticRegression()).fit(rows, y),
        sample=rows[:3],
        hashed_feature="tags",
    )
    assert doc["input"] == {"features": [{"name": "tags", "type": "hashed"}]}
    assert doc["steps"][0] == {"type": "FeatureHasher", "n_features": 16, "input_type": "dict", "alternate_sign": True}
    assert doc["sample"]["inputs"][:2] == [{"tags": {"city": "paris", "visits": 3}}, {"tags": {"dog": 1.5}}]
    frame = pd.DataFrame({"n": np.arange(30.0), "words": [["a", "b"], ["c"], []] * 10})
    ct = ColumnTransformer([("h", FeatureHasher(n_features=8, input_type="string"), "words")], remainder="passthrough")
    doc = build_document(make_pipeline(ct, LinearRegression()).fit(frame, np.arange(30.0)), sample=frame.iloc[:2])
    assert doc["input"]["features"] == [{"name": "n", "type": "number"}, {"name": "words", "type": "hashed"}]
    assert doc["sample"]["inputs"][0] == {"n": 0.0, "words": ["a", "b"]}
    with pytest.raises(ExportError, match="FeatureHasher\\(dtype=float32\\) is not supported"):
        build_document(make_pipeline(FeatureHasher(dtype=np.float32), LogisticRegression()).fit(rows, y))
