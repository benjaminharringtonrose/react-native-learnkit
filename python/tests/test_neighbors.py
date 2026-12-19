"""Nearest neighbours and LocalOutlierFactor."""

import math
import re
import subprocess
import warnings

import numpy as np
import pytest
from sklearn.datasets import load_breast_cancer, load_iris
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

from learnkit_export import ExportError, build_document, export

from support import ROOT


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
        (KNeighborsClassifier(metric=lambda a, b: 0.0, algorithm="brute"), "Python function"),
        # A label outside the classes (0.22) must be of their type.
        (RadiusNeighborsClassifier(outlier_label=-1), "must be of the classes' type"),
    ],
)
def test_neighbors_refusals(model, message):
    X, y = load_iris(return_X_y=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(X, y.astype(str) if isinstance(model, RadiusNeighborsClassifier) else y)
    with pytest.raises(ExportError, match=re.escape(message)):
        build_document(model)


def test_neighbors_refuse_float32_and_take_several_targets():
    X, y = load_iris(return_X_y=True)
    with pytest.raises(ExportError, match="float32"):
        build_document(KNeighborsRegressor().fit(X, y.astype(np.float32)))
    # Points fitted as float32: scikit-learn's distances are float64, so no mark.
    assert "fit_dtype" not in build_document(KNeighborsRegressor().fit(X.astype(np.float32), y))["steps"][0]
    # Several targets (0.22): a copy per target, each with its column.
    doc = build_document(KNeighborsRegressor().fit(X, np.column_stack([y, -y])))
    copies = doc["steps"][0]["estimators"]
    assert doc["steps"][0]["type"] == "MultiOutputRegressor" and doc["output"]["targets"] == 2
    assert copies[1]["steps"][0]["targets"] == (-y).astype(float).tolist()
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


def test_nearest_centroid_records_how_predict_decides():
    from sklearn.neighbors import NearestCentroid

    X, y = load_breast_cancer(return_X_y=True)
    assert build_document(NearestCentroid().fit(X, y))["steps"][0]["uniform"] is True
    assert build_document(NearestCentroid(priors="empirical").fit(X, y))["steps"][0]["uniform"] is False


def test_other_metrics_and_distance_metric_objects():
    from sklearn.metrics import DistanceMetric

    X, y = load_iris(return_X_y=True)
    # 0.22: every metric scikit-learn's searches take, under its own name.
    for metric in ("braycurtis", "canberra", "hamming", "jaccard", "sqeuclidean", "correlation", "yule"):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            step = build_document(KNeighborsClassifier(metric=metric).fit(X, y))["steps"][0]
        assert step["metric"] == metric
    # Weighted Minkowski (schema_version 5: an older runtime would ignore w);
    # p below 1.
    doc = build_document(KNeighborsClassifier(p=1, metric_params={"w": np.array([1.0, 2, 3, 4])}).fit(X, y))
    assert doc["steps"][0]["metric"] == "minkowski" and doc["steps"][0]["w"] == [1, 2, 3, 4]
    assert doc["schema_version"] == 5
    assert build_document(KNeighborsClassifier(p=0.5, algorithm="brute").fit(X, y))["steps"][0]["p"] == 0.5
    # A DistanceMetric, by its class and parameters.
    obj = DistanceMetric.get_metric("seuclidean", V=np.array([1.0, 2, 3, 4]))
    step = build_document(KNeighborsClassifier(metric=obj).fit(X, y))["steps"][0]
    assert step["metric"] == "seuclidean" and step["V"] == [1, 2, 3, 4]
    # Precomputed: no points, a column per training point.
    D = np.abs(X[:, :1] - X[:, :1].T)
    doc = build_document(KNeighborsClassifier(metric="precomputed").fit(D, y))
    assert doc["steps"][0]["metric"] == "precomputed" and "points" not in doc["steps"][0]
    assert len(doc["input"]["features"]) == len(X)
    # nan_euclidean keeps missing training values.
    Xm = X.copy()
    Xm[0, 1] = np.nan
    step = build_document(KNeighborsClassifier(metric="nan_euclidean").fit(Xm, y))["steps"][0]
    assert step["points"][0][1] is None
