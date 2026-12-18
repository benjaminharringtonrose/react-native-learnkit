#!/usr/bin/env python3
"""Writes test/compat/<version>/: model files exported by each released
learnkit-export, each with a parity sample, so the runtime's tests load what
every exporter ever wrote (learnkit_test's fourth argument).

    python scripts/generate_compat_files.py            # versions without a folder yet
    python scripts/generate_compat_files.py 0.11.0     # one version (after its release)

Each version runs in a throwaway environment (`uv run --with
learnkit-export==<version>`), with scikit-learn 1.10. A version exports the
models it supports; the rest are skipped, so a version's folder shows what it
could write. The files are committed and not regenerated: they stand for the
files apps already ship. The released versions are the CHANGELOG's headings.

Run it with the repository's Python (.venv/bin/python): macOS's system
Python sets __PYVENV_LAUNCHER__, which breaks uv's environments.
"""

import argparse
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "test" / "compat"
SKLEARN = "1.10.0"


def released_versions():
    text = (ROOT / "CHANGELOG.md").read_text()
    versions = re.findall(r"^## (\d+\.\d+\.\d+)\s*$", text, flags=re.M)
    return sorted(set(versions), key=lambda v: tuple(int(p) for p in v.split(".")))


def run_version(version):
    out = OUT / version
    out.mkdir(parents=True, exist_ok=True)
    with_boosters = tuple(int(p) for p in version.split(".")) >= (0, 9, 0)
    cmd = ["uv", "run", "--no-project", "--python", "3.12", "--with", f"learnkit-export=={version}",
           "--with", f"scikit-learn=={SKLEARN}", "--with", "pandas"]
    if with_boosters:
        cmd += ["--with", "xgboost", "--with", "lightgbm"]
    cmd += ["python", str(Path(__file__).resolve()), "--write", str(out)]
    # Outside the repository, so uv doesn't use its .venv.
    env = {k: v for k, v in os.environ.items() if k not in ("VIRTUAL_ENV", "__PYVENV_LAUNCHER__")}
    subprocess.run(cmd, check=True, cwd=tempfile.gettempdir(), env={**env, "PYTHONWARNINGS": "ignore"})


# --- inside the version's environment -----------------------------------------


def models():
    """(name, model, X, y) for each model; X and y are small and fixed."""
    import numpy as np
    import pandas as pd
    from sklearn.compose import ColumnTransformer
    from sklearn.cluster import FeatureAgglomeration
    from sklearn.cross_decomposition import PLSRegression
    from sklearn.decomposition import (NMF, DictionaryLearning, FastICA, KernelPCA, LatentDirichletAllocation,
                                       SparsePCA)
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    from sklearn.feature_extraction import DictVectorizer
    from sklearn.kernel_approximation import Nystroem, PolynomialCountSketch
    from sklearn.datasets import load_diabetes, load_iris
    from sklearn.ensemble import (AdaBoostClassifier, BaggingRegressor, GradientBoostingRegressor, IsolationForest,
                                  RandomForestClassifier, VotingClassifier)
    from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
    from sklearn.impute import KNNImputer, SimpleImputer
    from sklearn.linear_model import LogisticRegression, PoissonRegressor, Ridge, RidgeClassifierCV
    from sklearn.naive_bayes import CategoricalNB, GaussianNB
    from sklearn.manifold import Isomap, LocallyLinearEmbedding
    from sklearn.neighbors import KNeighborsClassifier, KNeighborsTransformer, NearestNeighbors
    from sklearn.multioutput import ClassifierChain, MultiOutputClassifier
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import FeatureUnion, make_pipeline
    from sklearn.preprocessing import OneHotEncoder, QuantileTransformer, SplineTransformer, StandardScaler
    from sklearn.svm import SVC
    from sklearn.tree import DecisionTreeClassifier, ExtraTreeRegressor

    iris = load_iris(as_frame=True)
    Xi, yi = iris.data, iris.target
    diabetes = load_diabetes(as_frame=True)
    Xd, yd = diabetes.data, diabetes.target

    rng = np.random.RandomState(3)
    n = 300
    churn = pd.DataFrame({
        "plan": rng.choice(["basic", "pro", "team"], n),
        "region": rng.choice(["us", "eu", "apac"], n),
        "age": rng.randint(18, 80, n).astype(float),
        "spend": rng.gamma(2.0, 20.0, n),
    })
    churn.loc[rng.rand(n) < 0.1, "spend"] = np.nan
    yc = ((churn["plan"] == "basic") & (churn["spend"].fillna(0) < 40) | (rng.rand(n) < 0.15)).astype(int)
    churn_pipe = make_pipeline(
        ColumnTransformer([
            ("cat", OneHotEncoder(handle_unknown="ignore"), ["plan", "region"]),
            ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), ["age", "spend"]),
        ]),
        LogisticRegression(max_iter=1000),
    )

    texts = [f"{a} {b} order {i % 7}" for i, (a, b) in enumerate(zip(
        rng.choice(["where", "refund", "late", "great", "broken"], 200),
        rng.choice(["is", "my", "please", "thanks", "again"], 200)))]
    yt = [int(t.split()[0] in ("where", "late")) for t in texts]

    diabetes_missing = Xd.mask(rng.rand(*Xd.shape) < 0.05)
    orders = []
    for i in range(200):
        row = {"items": float(rng.randint(1, 6)), "channel": str(rng.choice(["web", "app", "store"]))}
        if rng.rand() < 0.7:
            row["discount"] = float(rng.choice([0.0, 0.1, 0.2]))
        if rng.rand() < 0.5:
            row["region"] = str(rng.choice(["us", "eu"]))
        orders.append(row)
    yo = [int(o["channel"] == "app" or o.get("discount", 0) > 0.1) for o in orders]

    def fixed_threshold(pipe):
        from sklearn.base import clone
        from sklearn.model_selection import FixedThresholdClassifier

        return FixedThresholdClassifier(clone(pipe), threshold=0.3)

    out = [
        ("churn_column_transformer_logistic", churn_pipe, churn, yc),
        ("iris_random_forest", RandomForestClassifier(n_estimators=8, max_depth=4, random_state=0), Xi, yi),
        ("iris_gaussian_nb", GaussianNB(), Xi, yi),
        ("diabetes_gradient_boosting", GradientBoostingRegressor(n_estimators=20, max_depth=3, random_state=0),
         Xd, yd),
        ("diabetes_imputer_scaler", make_pipeline(SimpleImputer(), StandardScaler()), Xd, None),
        ("diabetes_isolation_forest", IsolationForest(n_estimators=16, random_state=0), Xd, None),
        ("iris_voting", VotingClassifier([("lr", LogisticRegression(max_iter=1000)),
                                          ("tree", DecisionTreeClassifier(max_depth=3, random_state=0))],
                                         voting="soft"), Xi, yi),
        ("messages_tfidf_logistic", make_pipeline(TfidfVectorizer(ngram_range=(1, 2)), LogisticRegression()),
         texts, yt),
        ("iris_knn", make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)), Xi, yi),
        ("iris_svc", make_pipeline(StandardScaler(), SVC(probability=True, random_state=0)), Xi, yi),
        ("iris_mlp", make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(8,), max_iter=500,
                                                                   random_state=0)), Xi, yi),
        # From 0.11 (older exporters refuse it).
        ("iris_nearest_neighbors", make_pipeline(StandardScaler(), NearestNeighbors(n_neighbors=5, radius=1.0)),
         Xi, None),
        # From 0.12.
        ("diabetes_poisson", make_pipeline(StandardScaler(), PoissonRegressor(alpha=0.1)), Xd, yd),
        ("iris_ridge_classifier_cv", make_pipeline(StandardScaler(), RidgeClassifierCV()), Xi, yi),
        # From 0.13.
        ("diabetes_extra_tree", ExtraTreeRegressor(max_depth=6, random_state=0), Xd, yd),
        ("churn_fixed_threshold", fixed_threshold(churn_pipe), churn, yc),
        # From 0.14.
        ("iris_adaboost", AdaBoostClassifier(n_estimators=10, random_state=0), Xi, yi),
        ("diabetes_bagging", BaggingRegressor(n_estimators=5, max_samples=0.8, random_state=0), Xd, yd),
        ("iris_categorical_nb", CategoricalNB(), (Xi * 2).round().astype(int), yi),
        # From 0.15 (schema_version 3).
        ("iris_multi_output_forest", RandomForestClassifier(n_estimators=4, max_depth=3, random_state=0), Xi,
         np.column_stack([yi, (Xi.iloc[:, 0] > 5.8).astype(int)])),
        ("iris_multi_output_logistic", MultiOutputClassifier(LogisticRegression(max_iter=1000)), Xi,
         np.column_stack([yi, (Xi.iloc[:, 0] > 5.8).astype(int)])),
        ("iris_classifier_chain", ClassifierChain(LogisticRegression(max_iter=1000), order=[1, 0]), Xi,
         np.column_stack([(yi == 0).astype(int), (Xi.iloc[:, 0] > 5.8).astype(int)])),
        # From 0.16 (transformer_weights: schema_version 4).
        ("diabetes_knn_imputer_spline", make_pipeline(KNNImputer(n_neighbors=3), SplineTransformer(n_knots=4),
                                                      Ridge()), diabetes_missing, yd),
        ("diabetes_feature_union_quantile",
         make_pipeline(FeatureUnion([("q", QuantileTransformer(n_quantiles=50)), ("s", StandardScaler())]),
                       Ridge()), Xd, yd),
        ("churn_weighted_columns", make_pipeline(
            ColumnTransformer([
                ("cat", OneHotEncoder(handle_unknown="ignore"), ["plan", "region"]),
                ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), ["age", "spend"]),
            ], transformer_weights={"cat": 0.5, "num": 2.0}),
            LogisticRegression(max_iter=1000)), churn, yc),
        ("orders_dict_vectorizer", make_pipeline(DictVectorizer(), LogisticRegression(max_iter=1000)), orders, yo),
        # From 0.17.
        ("iris_lda_logistic", make_pipeline(LinearDiscriminantAnalysis(n_components=2),
                                            LogisticRegression(max_iter=1000)), Xi, yi),
        ("iris_lda", LinearDiscriminantAnalysis(), Xi, yi),
        ("diabetes_pls_two_targets", PLSRegression(n_components=3), Xd, np.column_stack([yd, 100 * Xd["s1"]])),
        ("diabetes_fast_ica", FastICA(n_components=3, random_state=0), Xd, None),
        ("iris_kernel_pca_inverse", KernelPCA(n_components=3, kernel="rbf", gamma=0.5, fit_inverse_transform=True),
         Xi, None),
        ("iris_nystroem_logistic", make_pipeline(StandardScaler(), Nystroem(n_components=20, random_state=0),
                                                 LogisticRegression(max_iter=1000)), Xi, yi),
        ("diabetes_count_sketch_ridge", make_pipeline(StandardScaler(), PolynomialCountSketch(
            n_components=32, degree=2, random_state=0), Ridge()), Xd, yd),
        ("diabetes_feature_agglomeration", FeatureAgglomeration(n_clusters=4), Xd, None),
        # From 0.18.
        ("iris_nmf", NMF(n_components=2, init="nndsvda", max_iter=500, random_state=0), Xi, None),
        ("iris_nmf_mu_logistic", make_pipeline(NMF(n_components=3, solver="mu", beta_loss="kullback-leibler",
                                                   init="nndsvda", max_iter=500, random_state=0),
                                               LogisticRegression(max_iter=1000)), Xi, yi),
        ("iris_dictionary_learning_omp", DictionaryLearning(n_components=3, transform_algorithm="omp",
                                                            transform_n_nonzero_coefs=2, random_state=0),
         Xi, None),
        ("diabetes_sparse_pca", SparsePCA(n_components=3, random_state=0), Xd, None),
        ("messages_lda_topics", make_pipeline(CountVectorizer(), LatentDirichletAllocation(n_components=3,
                                                                                         random_state=0)),
         texts, None),
        ("iris_isomap_logistic", make_pipeline(Isomap(n_neighbors=8, n_components=2),  # its geodesics are n x n
                                               LogisticRegression(max_iter=1000)), Xi.iloc[::3], yi.iloc[::3]),
        ("iris_locally_linear", LocallyLinearEmbedding(n_neighbors=8, n_components=2, random_state=0), Xi, None),
        ("iris_kneighbors_transformer", KNeighborsTransformer(n_neighbors=4, mode="distance"), Xi, None),
    ]
    try:
        import lightgbm
        import xgboost
        out += [
            ("iris_xgboost", xgboost.XGBClassifier(n_estimators=10, max_depth=3, random_state=0), Xi, yi),
            ("diabetes_lightgbm", lightgbm.LGBMRegressor(n_estimators=10, num_leaves=8, random_state=0,
                                                         verbose=-1), Xd, yd),
        ]
    except ImportError:
        pass
    return out


def load_openmp():
    """XGBoost and LightGBM load OpenMP from Homebrew's folder on macOS.
    scikit-learn's wheel has a copy; uv doesn't pass DYLD_* on to the
    environment's Python, so this restarts it once with DYLD_LIBRARY_PATH set.
    Before learnkit_export, which imports them."""
    if sys.platform != "darwin" or os.environ.get("LEARNKIT_COMPAT_OPENMP") == "1":
        return
    import sklearn

    dylibs = Path(sklearn.__file__).parent / ".dylibs"
    if dylibs.exists():
        env = {**os.environ, "DYLD_LIBRARY_PATH": str(dylibs), "LEARNKIT_COMPAT_OPENMP": "1"}
        os.execve(sys.executable, [sys.executable, *sys.argv], env)


OFF_TRAINING = {"iris_isomap_logistic", "iris_locally_linear", "iris_kneighbors_transformer"}


def write(out_dir):
    import inspect
    import warnings

    load_openmp()

    import learnkit_export
    from learnkit_export import export

    warnings.simplefilter("ignore")
    out_dir = Path(out_dir)
    version = learnkit_export.__version__
    packs = "packed" in inspect.signature(export).parameters
    binary = hasattr(learnkit_export, "to_binary")  # .lkb files, from 0.19
    written, skipped = [], []
    for name, model, X, y in models():
        model.fit(X, y) if y is not None else model.fit(X)
        sample = X[::15][:12] if isinstance(X, list) else X.iloc[::15][:12]
        if name in OFF_TRAINING:  # a training row is its own nearest point: a tie scikit-learn's rounding decides
            sample = sample * 1.02 + 0.05
        variants = [(name, {})]
        if packs and name == "iris_knn":
            variants.append((name + "_packed", {"packed": True}))
        for file_name, options in variants:
            try:
                doc = export(model, out_dir / f"{file_name}.lk.json", sample=sample, **options)
                written.append(file_name)
                # The binary twin, checked against the JSON file bit for bit.
                if binary and name in ("iris_random_forest", "iris_knn") and not options:
                    (out_dir / f"{file_name}.lkb").write_bytes(learnkit_export.to_binary(doc))
                    written.append(file_name + ".lkb")
            except Exception as e:  # what this version can't export
                skipped.append(f"{file_name} ({type(e).__name__})")
    print(f"learnkit-export {version}: wrote {len(written)}, skipped {len(skipped)}: {', '.join(skipped) or '-'}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("versions", nargs="*", help="versions to write (default: released ones without a folder)")
    parser.add_argument("--write", metavar="DIR", help=argparse.SUPPRESS)  # inside a version's environment
    args = parser.parse_args(argv)
    if args.write:
        write(args.write)
        return 0
    versions = args.versions or [v for v in released_versions() if not (OUT / v).exists()]
    for v in versions:
        run_version(v)
    return 0


if __name__ == "__main__":
    sys.exit(main())
