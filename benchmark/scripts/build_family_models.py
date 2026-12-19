"""Builds the models for the benchmark's sections added for 1.0: one model
per family the library has gained since v0.8 (boosting, XGBoost, LightGBM,
MLP, Gaussian processes, mixtures, decompositions, solver transforms,
preprocessing chains, ensembles), all on the same 16-feature problem, and
binary (.lkb) copies of the two large models for the load comparison.

    python scripts/build_family_models.py

Seeded, so the files come out the same every run. Needs no ONNX packages.
"""

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.cluster import KMeans
from sklearn.datasets import make_classification
from sklearn.decomposition import NMF, PCA
from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis
from sklearn.ensemble import (
    AdaBoostClassifier,
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    IsolationForest,
    RandomForestClassifier,
    RandomForestRegressor,
    StackingClassifier,
    VotingClassifier,
)
from sklearn.feature_selection import SelectKBest
from sklearn.gaussian_process import GaussianProcessClassifier, GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel
from sklearn.impute import KNNImputer
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import Isomap
from sklearn.mixture import GaussianMixture
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier, LocalOutlierFactor
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler, PolynomialFeatures, QuantileTransformer, SplineTransformer, StandardScaler
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

from learnkit_export import build_document, export

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "src" / "models" / "families"
ASSETS = HERE.parent / "assets" / "models"


def families(X, y, target):
    """(name, method, model, training rows): the method is the one timed."""
    small, tiny = slice(0, 1000), slice(0, 400)
    missing = X.mask(np.random.default_rng(5).random(X.shape) < 0.1)
    yield "LogisticRegression", "predict_proba", make_pipeline(StandardScaler(), LogisticRegression(max_iter=500)), X, y
    yield "GaussianNB", "predict_proba", GaussianNB(), X, y
    yield "DecisionTreeClassifier", "predict_proba", DecisionTreeClassifier(max_depth=10, random_state=0), X, y
    yield "RandomForestClassifier (100 trees)", "predict_proba", RandomForestClassifier(100, max_depth=10, random_state=0), X, y
    yield "ExtraTreesClassifier (100 trees)", "predict_proba", ExtraTreesClassifier(100, max_depth=10, random_state=0), X, y
    yield "GradientBoostingClassifier (100 x 3)", "predict_proba", GradientBoostingClassifier(n_estimators=100, random_state=0), X, y
    yield "HistGradientBoostingClassifier (100 x 3)", "predict_proba", HistGradientBoostingClassifier(max_iter=100, random_state=0), X, y
    yield "AdaBoostClassifier (50 stumps)", "predict_proba", AdaBoostClassifier(n_estimators=50, random_state=0), X, y
    yield "IsolationForest (100 trees)", "score_samples", IsolationForest(random_state=0), X, None
    try:
        from xgboost import XGBClassifier

        yield "XGBClassifier (100 x 3)", "predict_proba", XGBClassifier(n_estimators=100, max_depth=6, random_state=0), X, y
    except ImportError:
        print("xgboost isn't installed: skipped")
    try:
        from lightgbm import LGBMClassifier

        yield "LGBMClassifier (100 x 3)", "predict_proba", LGBMClassifier(n_estimators=100, random_state=0, verbose=-1), X, y
    except ImportError:
        print("lightgbm isn't installed: skipped")
    yield "MLPClassifier (64, 32)", "predict_proba", make_pipeline(
        StandardScaler(), MLPClassifier((64, 32), max_iter=300, random_state=0)), X, y
    yield "QuadraticDiscriminantAnalysis", "predict_proba", QuadraticDiscriminantAnalysis(reg_param=0.01), X, y
    yield "GaussianMixture (8 full)", "predict_proba", GaussianMixture(8, random_state=0), X, None
    yield "GaussianProcessClassifier (400 points)", "predict_proba", GaussianProcessClassifier(
        1.0 * RBF(3.0), random_state=0), X[tiny], y[tiny]
    yield "GaussianProcessRegressor (1,000 points)", "predict", GaussianProcessRegressor(
        1.0 * RBF(3.0) + WhiteKernel(0.5), random_state=0), X[small], target[small]
    yield "KernelRidge (rbf, 1,000 points)", "predict", KernelRidge(kernel="rbf", gamma=0.05), X[small], target[small]
    yield "LocalOutlierFactor (5,000 points)", "score_samples", LocalOutlierFactor(novelty=True), X, None
    yield "KMeans (8)", "predict", KMeans(8, n_init=3, random_state=0), X, None
    yield "PCA (8)", "transform", PCA(8), X, None
    yield "NMF (8, solver per row)", "transform", make_pipeline(MinMaxScaler(clip=True), NMF(8, max_iter=400, random_state=0)), X, None
    yield "Isomap (500 points)", "transform", Isomap(n_components=2), X[slice(0, 500)], None
    yield "KNNImputer + logistic (10% missing)", "predict_proba", make_pipeline(
        KNNImputer(), StandardScaler(), LogisticRegression(max_iter=500)), missing[small], y[small]
    yield "Quantile + polynomial + select + logistic", "predict_proba", make_pipeline(
        QuantileTransformer(n_quantiles=200, random_state=0), PolynomialFeatures(2), SelectKBest(k=40),
        LogisticRegression(max_iter=500)), X, y
    yield "SplineTransformer + logistic", "predict_proba", make_pipeline(
        SplineTransformer(n_knots=6), LogisticRegression(max_iter=500)), X, y
    yield "CalibratedClassifierCV (LinearSVC)", "predict_proba", CalibratedClassifierCV(
        make_pipeline(StandardScaler(), LinearSVC(random_state=0))), X, y
    yield "VotingClassifier (forest, logistic, NB)", "predict_proba", VotingClassifier([
        ("rf", RandomForestClassifier(50, max_depth=8, random_state=0)),
        ("lr", make_pipeline(StandardScaler(), LogisticRegression(max_iter=500))),
        ("nb", GaussianNB())], voting="soft"), X, y
    yield "StackingClassifier (forest, k-NN, NB)", "predict_proba", StackingClassifier([
        ("rf", RandomForestClassifier(50, max_depth=8, random_state=0)),
        ("knn", make_pipeline(StandardScaler(), KNeighborsClassifier(10))),
        ("nb", GaussianNB())], final_estimator=LogisticRegression(max_iter=500)), X, y


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ASSETS.mkdir(parents=True, exist_ok=True)
    for old in OUT.glob("*"):
        old.unlink()
    Xa, ya = make_classification(n_samples=6000, n_features=16, n_informative=10, n_classes=3, random_state=3)
    names = [f"f{i}" for i in range(16)]
    X, y = pd.DataFrame(Xa[:5000], columns=names), ya[:5000]
    held = pd.DataFrame(Xa[5000:], columns=names)
    target = Xa[:5000, 0] * 2 + np.sin(Xa[:5000, 1]) + Xa[:5000, 2] * Xa[:5000, 3]

    index = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for i, (name, method, model, Xf, yf) in enumerate(families(X, y, target)):
            model.fit(Xf) if yf is None else model.fit(Xf, yf)
            sample = held[:20]
            if "missing" in name:
                sample = sample.mask(np.random.default_rng(6).random(sample.shape) < 0.1)
            file = f"m{i:02d}.lk.json"
            export(model, OUT / file, sample=sample, packed=True)
            index.append((name, method, file))
            print(f"{name}: {(OUT / file).stat().st_size / 1024:.0f} KB")

    lines = ["// One model per family, on one 16-feature problem, and 1,000 held-out rows.",
             "// Generated by scripts/build_family_models.py; don't edit.",
             "import type { ModelSource } from 'react-native-learnkit';", ""]
    lines += [f"import m{i} from './{file}';" for i, (_, _, file) in enumerate(index)]
    lines += ["", "export const familyModels: { name: string; method: string; file: ModelSource }[] = ["]
    lines += [f"  {{ name: {json.dumps(name)}, method: {json.dumps(method)}, file: m{i} }}," for i, (name, method, _) in enumerate(index)]
    lines += ["];", "", f"export const familyRows: number[][] = {json.dumps(np.round(Xa[5000:], 6).tolist())};", ""]
    (OUT / "index.ts").write_text("\n".join(lines))

    # Binary copies of the two large models, for the JSON-against-binary loads.
    rng = np.random.default_rng(11)
    Xb = pd.DataFrame(rng.normal(size=(20000, 8)), columns=[f"f{i}" for i in range(8)])
    yb = Xb.f0 * 2 + np.sin(Xb.f1 * 3) + Xb.f2 * Xb.f3 + rng.normal(0, 0.3, len(Xb))
    forest = RandomForestRegressor(n_estimators=75, min_samples_leaf=2, max_depth=14, random_state=0).fit(Xb, yb)
    export(forest, ASSETS / "bigForestBinary.lkb", sample=Xb[:20])
    # The same forest as plain and packed JSON assets, so all three are read from a file.
    (ASSETS / "bigForestJson.lkmodel").write_text(json.dumps(build_document(forest, sample=Xb[:20]), separators=(",", ":")))
    (ASSETS / "bigForestPacked.lkmodel").write_text(
        json.dumps(build_document(forest, sample=Xb[:20], packed=True), separators=(",", ":")))

    rng = np.random.default_rng(13)
    Xn = pd.DataFrame(rng.normal(size=(150_000, 32)), columns=[f"f{i}" for i in range(32)])
    yn = (Xn.f0 + Xn.f1 * Xn.f2 > 0).astype(int)
    export(KNeighborsClassifier(n_neighbors=5).fit(Xn, yn), ASSETS / "bigNeighborsBinary.lkb", sample=Xn[:5])
    for f in sorted(ASSETS.iterdir()):
        print(f"{f.name}: {f.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
