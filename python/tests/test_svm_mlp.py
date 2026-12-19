"""Kernel SVMs and multi-layer perceptrons."""

import subprocess
import warnings

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import load_iris
from sklearn.pipeline import make_pipeline

from learnkit_export import ExportError, build_document, export

from support import ROOT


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
    # 0.22: fitted on a sparse matrix, it exports with its support vectors in full.
    dense, sparse = build_document(SVR().fit(X, y)), build_document(SVR().fit(sp.csr_matrix(X), y))
    assert sparse["steps"][0]["support_vectors"] == dense["steps"][0]["support_vectors"]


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
