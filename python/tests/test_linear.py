"""Linear models, naive Bayes, GLMs, isotonic regression and score."""

import warnings

import numpy as np
import pytest
import sklearn
from sklearn.datasets import load_iris
from sklearn.linear_model import LinearRegression, Ridge, SGDClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from learnkit_export import ExportError, build_document, export

from support import iris_frame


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
    assert build_document(model)["output"]["classes"] == [False, True]  # 0.22
    model = LinearSVC().fit(X, (y == 2).astype(int))
    step = build_document(model)["steps"][0]
    assert len(step["coef"]) == 1 and len(step["intercept"]) == 1


def test_multi_output_linear_regression_is_written_per_target():
    X, y = iris_frame()
    model = LinearRegression().fit(X, np.c_[y, y * 2])
    doc = build_document(model)
    assert doc["output"]["targets"] == 2
    assert [m["steps"][0]["intercept"] for m in doc["steps"][0]["estimators"]] == model.intercept_.tolist()


def test_naive_bayes_documents():
    from sklearn.naive_bayes import BernoulliNB, ComplementNB, GaussianNB

    X, y = iris_frame()
    g = build_document(GaussianNB().fit(X, y))["steps"][0]
    assert len(g["theta"]) == 3 and len(g["norm"]) == 3
    b = build_document(BernoulliNB(binarize=3.0).fit(X, y))["steps"][0]
    assert b["binarize"] == 3.0 and len(b["coef"]) == 3
    c = build_document(ComplementNB().fit(X, y))["steps"][0]
    assert c["intercept"] == [0.0, 0.0, 0.0]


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


def test_a_classifier_fitted_on_one_class_is_a_constant():
    # 0.22: written as the DummyClassifier it amounts to; predict_proba only
    # where scikit-learn's is one column of 1.
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.tree import DecisionTreeClassifier

    X, y = load_iris(return_X_y=True)
    one = np.zeros(len(X), dtype=int)
    doc = build_document(make_pipeline(StandardScaler(), DecisionTreeClassifier()).fit(X, one))
    assert doc["steps"][-1] == {"type": "DummyClassifier", "proba": [1.0], "predict": 0}
    assert doc["output"]["classes"] == [0] and doc["output"]["methods"] == ["predict", "predict_proba"]
    doc = build_document(HistGradientBoostingClassifier(max_iter=3).fit(X, one))
    assert doc["output"]["methods"] == ["predict"]


def test_boolean_labels():
    from sklearn.linear_model import LogisticRegression

    X, y = load_iris(return_X_y=True)
    doc = build_document(LogisticRegression(max_iter=500).fit(X, y == 2), sample=X[:3])
    assert doc["schema_version"] == 5 and doc["output"]["classes"] == [False, True]
    assert doc["sample"]["outputs"]["predict"] == [False, False, False]


def test_isotonic_regression_refuses_float32():
    from sklearn.isotonic import IsotonicRegression

    x = np.linspace(0, 1, 20)
    model = IsotonicRegression().fit(x.astype(np.float32).reshape(-1, 1), x ** 2)
    with pytest.raises(ExportError, match="float32"):
        build_document(model)
    doc = build_document(IsotonicRegression(out_of_bounds="nan").fit(x.reshape(-1, 1), x ** 2))
    assert doc["input"]["features"] == [{"name": "x0", "type": "number"}]
    assert "low" not in doc["steps"][0] and doc["output"]["methods"] == ["predict", "transform"]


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
