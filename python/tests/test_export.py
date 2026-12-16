import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import sklearn
from sklearn.datasets import load_iris
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import learnkit_export
from learnkit_export import ExportError, UnsupportedStepError, build_document, export
from learnkit_export import _steps

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def toy_registry(monkeypatch):
    """Registers placeholder exporters so the document shape can be tested
    before M1 adds real ones. The runtime would reject these files."""
    monkeypatch.setattr(_steps, "_EXPORTERS", dict(_steps._EXPORTERS))
    for name in ("LinearRegression", "LogisticRegression", "HistGradientBoostingRegressor"):
        _steps.register(name)(lambda step: {"type": type(step).__name__})


def iris_frame():
    data = load_iris(as_frame=True)
    return data.data, data.target


def test_versions_match_the_runtime():
    model_h = (ROOT / "cpp" / "Model.h").read_text()
    assert f"kSchemaVersion = {learnkit_export.SCHEMA_VERSION};" in model_h
    pkg = json.loads((ROOT / "package.json").read_text())
    assert pkg["version"] == learnkit_export.__version__


def test_refuses_unsupported_steps_by_name():
    X, y = iris_frame()
    pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500)).fit(X, y)
    with pytest.raises(UnsupportedStepError, match=r"step 0 \(StandardScaler\) is not supported"):
        export(pipe)


def test_refuses_unfitted_models():
    with pytest.raises(ExportError, match="not fitted"):
        export(LinearRegression())


def test_classifier_document(toy_registry, tmp_path):
    X, y = iris_frame()
    model = LogisticRegression(max_iter=500).fit(X, y)
    path = tmp_path / "iris.lk.json"
    doc = export(model, path, sample=X.iloc[:3])

    assert doc["format"] == "learnkit"
    assert doc["schema_version"] == 1
    assert doc["sklearn_version"] == sklearn.__version__
    assert [f["name"] for f in doc["input"]["features"]] == list(X.columns)
    assert doc["steps"] == [{"type": "LogisticRegression"}]
    assert doc["output"]["task"] == "classification"
    assert doc["output"]["classes"] == [0, 1, 2]
    assert doc["output"]["methods"] == ["predict", "predict_proba", "decision_function"]

    sample = doc["sample"]
    assert len(sample["inputs"]) == 3 and set(sample["inputs"][0]) == set(X.columns)
    np.testing.assert_array_equal(sample["outputs"]["predict_proba"], model.predict_proba(X.iloc[:3]))
    assert json.loads(path.read_text()) == doc


def test_numpy_input_gets_generated_names(toy_registry):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(20, 3))
    X[0, 1] = np.nan
    model = HistGradientBoostingRegressor(max_iter=5).fit(X, rng.normal(size=20))
    doc = build_document(model, sample=X[:2])
    assert [f["name"] for f in doc["input"]["features"]] == ["x0", "x1", "x2"]
    assert doc["output"] == {"task": "regression", "methods": ["predict"]}
    assert doc["sample"]["inputs"][0]["x1"] is None  # NaN is written as null


def test_runtime_reads_what_the_exporter_writes(toy_registry, tmp_path):
    """The C++ loader accepts the exporter's header, input, output and sample.

    The steps are emptied because the runtime has no step kinds yet (M0); from
    M1 on, the parity fixtures cover whole files.
    """
    binary = ROOT / "build" / "test" / "learnkit_test"
    if not binary.exists():
        pytest.skip("run `npm run test:cpp` first to build the C++ tests")
    X, y = iris_frame()
    for name, model in [("clf", LogisticRegression(max_iter=500).fit(X, y)), ("reg", LinearRegression().fit(X, y))]:
        doc = build_document(model, sample=X.iloc[:2])
        doc["steps"] = []
        export_path = tmp_path / f"{name}.lk.json"
        export_path.write_text(json.dumps(doc))
        result = subprocess.run([str(binary), "--load", str(export_path)], capture_output=True, text=True)
        assert result.returncode == 0, result.stdout + result.stderr


def test_pandas_categories_are_plain_strings(toy_registry):
    X = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0], "b": [0.5, 0.1, 0.2, 0.9]})
    y = np.array(["no", "yes", "no", "yes"])
    model = LogisticRegression().fit(X, y)
    doc = build_document(model)
    assert doc["output"]["classes"] == ["no", "yes"]
