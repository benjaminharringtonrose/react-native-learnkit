"""Steps that hold whole pipelines: voting, stacking, bagging, multi-output, chains, wrappers."""

import warnings

import numpy as np
import pytest
from sklearn.datasets import load_breast_cancer, load_diabetes, load_iris
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from learnkit_export import ExportError, build_document, export

from support import Unknown, iris_frame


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
    # A column constant in training (0.22): a DummyClassifier with "decision".
    constant = OutputCodeClassifier(GaussianNB(), code_size=2, random_state=0).fit(X, y)
    doc = build_document(constant)
    dummies = [m["steps"] for m in doc["steps"][0]["estimators"] if m["steps"][0]["type"] == "DummyClassifier"]
    assert dummies and doc["schema_version"] == 5 and doc["steps"][0]["response"] == "predict_proba"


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


def test_multilabel_one_vs_rest_writes_a_constant_label():
    from sklearn.multiclass import OneVsRestClassifier

    X, _ = iris_frame()
    Y = np.stack([(X.iloc[:, 0] > 5.8).astype(int), np.ones(len(X), dtype=int)], axis=1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # "Label 1 is present in all training examples"
        model = OneVsRestClassifier(LogisticRegression(max_iter=1000)).fit(X, Y)
    member = build_document(model)["steps"][0]["estimators"][1]  # 0.22
    assert member["steps"] == [{"type": "DummyClassifier", "proba": [0.0, 1.0], "predict": 1, "decision": 1.0}]


def test_transformed_target_writes_numpy_inverses_and_refuses_python_ones():
    from sklearn.compose import TransformedTargetRegressor

    X, y = iris_frame()
    model = TransformedTargetRegressor(Ridge(), func=np.log1p, inverse_func=np.expm1).fit(X, y)
    assert build_document(model)["steps"][0]["inverse"] == [{"op": "expm1"}]
    custom = TransformedTargetRegressor(Ridge(), func=lambda v: v * 2, inverse_func=lambda v: v / 2,
                                        check_inverse=False).fit(X, y)
    with pytest.raises(ExportError, match="is Python code the runtime can't run"):
        build_document(custom)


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


def test_ransac_is_written_as_its_estimator():
    from sklearn.linear_model import RANSACRegressor

    X, _ = iris_frame()
    y = X.pop("petal length (cm)")
    model = RANSACRegressor(make_pipeline(StandardScaler(), Ridge()), min_samples=40, random_state=0).fit(X, y)
    doc = build_document(model, sample=X.iloc[:5])
    assert [s["type"] for s in doc["steps"]] == ["StandardScaler", "Ridge"]
    assert [f["name"] for f in doc["input"]["features"]] == list(X.columns)
    np.testing.assert_allclose(doc["sample"]["outputs"]["predict"], model.predict(X.iloc[:5]))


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


def test_bagging_regressor_of_several_targets():
    from sklearn.ensemble import BaggingRegressor
    from sklearn.tree import DecisionTreeRegressor

    X, y = iris_frame()
    Y = np.column_stack([y, -y])
    model = BaggingRegressor(DecisionTreeRegressor(max_depth=3), n_estimators=3, random_state=0).fit(X, Y)
    doc = build_document(model)
    assert doc["steps"][-1]["targets"] == 2 and doc["output"]["targets"] == 2
    assert doc["schema_version"] == 5


def test_radius_outlier_label_inside_ensembles():
    from sklearn.ensemble import StackingClassifier, VotingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.neighbors import RadiusNeighborsClassifier

    X, y = iris_frame()

    def members():
        return [("radius", RadiusNeighborsClassifier(radius=0.8, outlier_label=-1)),
                ("logistic", LogisticRegression(max_iter=500))]

    def radius_step(doc):
        return next(m["steps"][-1] for m in doc["steps"][-1]["estimators"] if m["name"] == "radius")

    soft = build_document(VotingClassifier(members(), voting="soft").fit(X, y))
    assert radius_step(soft)["outlier_zeros"] and radius_step(soft)["outlier_class"] is None
    stacked = StackingClassifier(members(), stack_method="predict", cv=3).fit(X, y)
    assert radius_step(build_document(stacked))["outlier_value"] == -1.0
    # Hard voting decodes the outlier label as a class, which scikit-learn
    # can't do either.
    with pytest.raises(ExportError, match="outlier_label") as e:
        build_document(VotingClassifier(members(), voting="hard").fit(X, y))
    assert e.value.reason == "invalid"


def test_isotonic_inside_a_wrapper_is_refused():
    from sklearn.isotonic import IsotonicRegression
    from sklearn.multioutput import MultiOutputRegressor

    x = np.linspace(0, 1, 30)[:, None]
    model = MultiOutputRegressor(IsotonicRegression()).fit(x, np.column_stack([x[:, 0], -x[:, 0]]))
    with pytest.raises(ExportError, match="IsotonicRegression inside a wrapper"):
        build_document(model)


def test_target_transformers_as_steps():
    """0.22: a target transformer other than a scaler or a numpy function is
    written as steps the runtime inverts."""
    from sklearn.compose import TransformedTargetRegressor
    from sklearn.linear_model import LinearRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import FunctionTransformer, PowerTransformer, StandardScaler

    X, y = load_diabetes(return_X_y=True)
    doc = build_document(TransformedTargetRegressor(LinearRegression(), transformer=PowerTransformer()).fit(X, y))
    step = doc["steps"][-1]
    assert [s["type"] for s in step["transformer"]] == ["PowerTransformer"] and "inverse" not in step
    assert doc["schema_version"] == 5
    pipe = make_pipeline(FunctionTransformer(np.log1p, np.expm1), StandardScaler())
    step = build_document(TransformedTargetRegressor(LinearRegression(), transformer=pipe, check_inverse=False)
                          .fit(X, y))["steps"][-1]
    assert [s["type"] for s in step["transformer"]] == ["FunctionTransformer", "StandardScaler"]
    # A scaler keeps its operations (older runtimes read them).
    step = build_document(TransformedTargetRegressor(LinearRegression(), transformer=StandardScaler()).fit(X, y))
    assert "inverse" in step["steps"][-1] and step["schema_version"] < 5


def test_temperature_fold_without_a_class_is_invalid():
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.model_selection import KFold

    if "temperature" not in CalibratedClassifierCV._parameter_constraints["method"][0].options:
        pytest.skip("method='temperature' arrived in scikit-learn 1.8")
    X, y = load_iris(return_X_y=True)  # sorted: each unshuffled fold's training rows lack a class
    model = CalibratedClassifierCV(LogisticRegression(max_iter=500), method="temperature", cv=KFold(3))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(X, y)
    with pytest.raises(ExportError, match="fewer columns than classes") as e:
        build_document(model)
    assert e.value.reason == "invalid"
