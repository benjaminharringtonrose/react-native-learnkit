"""Projections, kernel maps, solvers, clustering, Gaussian processes and covariance."""

import subprocess

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from learnkit_export import ExportError, build_document, export

from support import ROOT, _runtime_checks, iris_frame


def test_marks_a_pca_fitted_on_float32():
    # 0.22: scikit-learn projects in float32; the step says so, and the file
    # needs a 0.22 runtime (schema 5) to hold its sample to float32's precision.
    from sklearn.decomposition import PCA

    X = np.random.default_rng(2).normal(size=(40, 4)).astype(np.float32)
    doc = build_document(PCA(n_components=2).fit(X), sample=X[:5])
    assert doc["steps"][0]["fit_dtype"] == "float32" and doc["schema_version"] == 5
    assert "fit_dtype" not in build_document(PCA(n_components=2).fit(X.astype(np.float64)))["steps"][0]


def test_kmeans_is_a_clustering_task():
    from sklearn.cluster import KMeans

    X, _ = iris_frame()
    model = make_pipeline(StandardScaler(), KMeans(n_clusters=3, n_init=1, random_state=0)).fit(X)
    doc = build_document(model, sample=X.iloc[:5])
    assert doc["output"] == {"task": "clustering", "methods": ["predict", "transform"]}
    assert doc["sample"]["outputs"]["predict"] == model.predict(X.iloc[:5]).tolist()


def test_scores_a_float32_kmeans_sample_on_float32_rows():
    # KMeans fitted on float32 refuses float64 rows: the sample is scored as
    # float32, as its owner calls it.
    from sklearn.cluster import KMeans

    X = np.random.default_rng(3).normal(size=(30, 2)).astype(np.float32)
    model = KMeans(n_clusters=2, n_init=1, random_state=0).fit(X)
    # A float64 sample: written and scored as float32.
    doc = build_document(model, sample=X[:6].astype(np.float64) + 1e-9)
    assert doc["steps"][0]["fit_dtype"] == "float32"
    assert [list(r.values()) for r in doc["sample"]["inputs"]] == X[:6].astype(np.float64).tolist()
    assert doc["sample"]["outputs"]["transform"] == model.transform(X[:6]).astype(np.float64).tolist()


def test_projections_fitted_on_float32():
    from sklearn.decomposition import FastICA

    X, _ = iris_frame()
    model = FastICA(n_components=2, random_state=0).fit(X.to_numpy(dtype=np.float32))
    assert build_document(model)["steps"][0]["fit_dtype"] == "float32"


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


def test_kernel_steps_refuse_what_the_runtime_cant_compute_and_read_kernel_params():
    from sklearn.cluster import FeatureAgglomeration
    from sklearn.decomposition import KernelPCA
    from sklearn.kernel_approximation import Nystroem

    X, _ = iris_frame()
    with pytest.raises(ExportError, match="KernelPCA\\(kernel='precomputed'\\) is not supported"):
        K = X.to_numpy() @ X.to_numpy().T
        build_document(KernelPCA(n_components=2, kernel="precomputed").fit(K))
    # kernel_params (0.22): read, with gamma, degree and coef0 over them.
    doc = build_document(Nystroem(kernel="poly", kernel_params={"degree": 2, "coef0": 3}, coef0=0.5, n_components=5,
                                  random_state=0).fit(X))
    assert doc["steps"][0]["degree"] == 2 and doc["steps"][0]["coef0"] == 0.5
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
    with pytest.raises(ExportError, match="depend on the version and can't be matched. Use 'lasso_lars'"):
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
    # one_vs_one (0.22): a OneVsOneClassifier of the binary models, predict only.
    one_vs_one = GaussianProcessClassifier(multi_class="one_vs_one", random_state=0).fit(X, y)
    doc = build_document(one_vs_one)
    assert doc["steps"][-1]["type"] == "OneVsOneClassifier" and len(doc["steps"][-1]["estimators"]) == 3
    assert doc["output"]["methods"] == ["predict"]
    # Any nu from 0.22 (the Bessel function), up to 100.
    assert build_document(GaussianProcessRegressor(Matern(nu=0.7), optimizer=None).fit(X, y))
    bessel = GaussianProcessRegressor(Matern(nu=0.7), optimizer=None).fit(X, y)
    bessel.kernel_ = Matern(nu=101.0)  # scikit-learn's own fit overflows past about 100
    with pytest.raises(ExportError, match=r"Matern\(nu=101.0\) is not supported"):
        build_document(bessel)
    # PairwiseKernel (0.22), with poly's degree and coef0 from its kwargs.
    pairwise = GaussianProcessRegressor(PairwiseKernel(
        metric="polynomial", gamma=0.5, pairwise_kernels_kwargs={"degree": 2}), optimizer=None).fit(X, y)
    assert build_document(pairwise)["steps"][-1]["kernel"] == {
        "kind": "pairwise", "metric": "poly", "gamma": 0.5, "degree": 2.0, "coef0": 1.0}
    callable_metric = GaussianProcessRegressor(PairwiseKernel(metric=lambda a, b, gamma=None: float(a @ b)), optimizer=None)
    callable_metric.fit(X, y)
    with pytest.raises(ExportError, match="Python function") as e:
        build_document(callable_metric)
    assert e.value.reason == "python_code"


def test_covariance_documents():
    from sklearn.covariance import EllipticEnvelope, LedoitWolf

    X, _ = iris_frame()
    doc = build_document(make_pipeline(StandardScaler(), LedoitWolf()).fit(X), sample=X.iloc[:5])
    assert doc["output"] == {"task": "covariance", "methods": ["mahalanobis"]}
    assert len(doc["sample"]["outputs"]["mahalanobis"]) == 5
    envelope = build_document(EllipticEnvelope(random_state=0).fit(X))
    assert envelope["output"]["methods"] == ["predict", "decision_function", "score_samples", "mahalanobis"]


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
