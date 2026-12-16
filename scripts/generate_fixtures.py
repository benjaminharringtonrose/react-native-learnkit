#!/usr/bin/env python3
"""Writes the parity fixtures: one .lk.json per supported configuration.

Each fixture is a fitted scikit-learn model or pipeline exported with
learnkit-export, with a parity sample embedded: input rows and every output
sklearn gave for them. The C++ tests (`learnkit_test --fixtures <dir>`) and
`model.selfTest()` on the device check the runtime against those outputs.

    python scripts/generate_fixtures.py               # writes test/fixtures/
    python scripts/generate_fixtures.py --out DIR     # somewhere else

test/fixtures/ is committed, generated with the scikit-learn version named in
test/fixtures/README.md. CI also regenerates the fixtures with every
supported sklearn version and runs the C++ tests on them
(python/tests/test_fixtures.py). Don't hand-edit the files.
"""

import argparse
import inspect
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer, load_diabetes, load_iris
from sklearn.ensemble import (
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    IsolationForest,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import (
    ElasticNet,
    Lasso,
    LinearRegression,
    LogisticRegression,
    Ridge,
    SGDClassifier,
    SGDRegressor,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MaxAbsScaler, MinMaxScaler, RobustScaler, StandardScaler
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from learnkit_export import export

ROOT = Path(__file__).resolve().parents[1]
SAMPLE_ROWS = 40


def frame(loader):
    data = loader(as_frame=True)
    return data.data, data.target


def iris():
    return frame(load_iris)


def cancer():
    return frame(load_breast_cancer)


def diabetes():
    return frame(load_diabetes)


def iris_named():
    """Iris with string class labels."""
    X, y = iris()
    return X, y.map({0: "setosa", 1: "versicolor", 2: "virginica"})


def with_missing(seed=0, rate=0.15):
    """Breast cancer data with values knocked out at random."""
    X, y = cancer()
    rng = np.random.default_rng(seed)
    X = X.mask(rng.random(X.shape) < rate)
    return X, y


def with_empty_column():
    """Missing values, plus a column with no value at all in training."""
    X, y = with_missing(seed=1)
    X = X.iloc[:, :8].copy()
    X["never_seen"] = np.nan
    return X, y


def with_sentinel():
    """Missing values marked with -1 instead of NaN."""
    X, y = with_missing(seed=2)
    return X.iloc[:, :10].fillna(-1.0), y


def numpy_regression():
    """Plain arrays, no feature names: the columns become x0, x1, ..."""
    rng = np.random.default_rng(3)
    X = rng.normal(size=(300, 5)) * [1, 10, 100, 0.1, 1000]
    y = X @ [0.5, -0.2, 0.03, 4.0, 0.001] + rng.normal(size=300)
    return X, y


def diabetes_missing():
    X, y = diabetes()
    rng = np.random.default_rng(4)
    return X.mask(rng.random(X.shape) < 0.1), y


def with_nan(X):
    """A few rows of X with NaN in some columns: missing values at predict
    time for a model fitted without any."""
    rows = X.iloc[:6].copy()
    for i in range(len(rows)):
        rows.iloc[i, i % rows.shape[1]] = np.nan
        rows.iloc[i, (3 * i + 1) % rows.shape[1]] = np.nan
    return rows


def take(X, rows):
    return X.iloc[rows] if isinstance(X, pd.DataFrame) else X[rows]


def sample_rows(model, X, extra=None):
    """SAMPLE_ROWS rows spread over X, plus `extra` (rows outside the training
    range), minus rows a classifier puts almost exactly on a decision
    boundary, where float rounding could flip the label."""
    n = len(X)
    rows = take(X, np.linspace(0, n - 1, SAMPLE_ROWS).astype(int))
    if extra is not None:
        rows = pd.concat([rows, extra]) if isinstance(rows, pd.DataFrame) else np.vstack([rows, extra])
    if hasattr(model, "decision_function"):
        d = np.asarray(model.decision_function(rows))
        if d.ndim == 1:
            margin = np.abs(d)
        else:
            top = np.sort(d, axis=1)
            margin = top[:, -1] - top[:, -2]
        rows = take(rows, margin > 1e-6)
    return rows


def has_param(cls, name):
    return name in inspect.signature(cls).parameters


def fixtures():
    """(name, model, X, y, extra sample rows or None). Models are unfitted."""
    out = []

    def add(name, model, data, extra=None):
        out.append((name, model, data, extra))

    # Scalers alone (transform) and in front of an estimator.
    add("standard_scaler", StandardScaler(), diabetes())
    add("standard_scaler_no_mean", StandardScaler(with_mean=False), diabetes())
    add("min_max_scaler", MinMaxScaler(), iris())
    add(
        "min_max_scaler_clip",
        MinMaxScaler(feature_range=(-1, 1), clip=True),
        iris(),
        extra=lambda X: X.iloc[:5] * 3 - 2,
    )
    add("max_abs_scaler", MaxAbsScaler(), diabetes())
    if has_param(MaxAbsScaler, "clip"):
        add("max_abs_scaler_clip", MaxAbsScaler(clip=True), diabetes(), extra=lambda X: X.iloc[:5] * 4)
    add("robust_scaler", RobustScaler(quantile_range=(10, 90)), diabetes())
    add("robust_scaler_no_centering", RobustScaler(with_centering=False), diabetes())

    # SimpleImputer.
    add("simple_imputer_mean_indicator", SimpleImputer(strategy="mean", add_indicator=True), with_missing())
    add("simple_imputer_median", SimpleImputer(strategy="median"), with_missing())
    add("simple_imputer_most_frequent", SimpleImputer(strategy="most_frequent"), with_missing())
    add("simple_imputer_constant", SimpleImputer(strategy="constant", fill_value=-7.5), with_missing())
    add("simple_imputer_drops_empty", SimpleImputer(strategy="mean", add_indicator=True), with_empty_column())
    add("simple_imputer_keeps_empty", SimpleImputer(strategy="mean", keep_empty_features=True), with_empty_column())
    add("simple_imputer_sentinel", SimpleImputer(missing_values=-1.0, strategy="median"), with_sentinel())

    # Linear regressors.
    add("linear_regression", LinearRegression(), diabetes())
    add("linear_regression_no_intercept", LinearRegression(fit_intercept=False), numpy_regression())
    add("ridge", make_pipeline(StandardScaler(), Ridge(alpha=2.0)), diabetes())
    add("lasso", make_pipeline(RobustScaler(), Lasso(alpha=0.1)), diabetes())
    add("elastic_net", make_pipeline(MinMaxScaler(), ElasticNet(alpha=0.01, l1_ratio=0.3)), diabetes())
    add("sgd_regressor", make_pipeline(StandardScaler(), SGDRegressor(random_state=0)), diabetes())

    # Logistic regression.
    add("logistic_binary", make_pipeline(StandardScaler(), LogisticRegression()), cancer())
    add("logistic_multinomial", LogisticRegression(max_iter=1000), iris())
    add("logistic_string_labels", make_pipeline(MaxAbsScaler(), LogisticRegression()), iris_named())
    add("logistic_liblinear", make_pipeline(StandardScaler(), LogisticRegression(solver="liblinear", random_state=0)), cancer())
    if has_param(LogisticRegression, "multi_class"):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            add("logistic_ovr", LogisticRegression(multi_class="ovr", max_iter=1000), iris())
            add(
                "logistic_multinomial_binary",
                make_pipeline(StandardScaler(), LogisticRegression(multi_class="multinomial")),
                cancer(),
            )

    # SGD classifiers and LinearSVC.
    add("sgd_log_loss", make_pipeline(StandardScaler(), SGDClassifier(loss="log_loss", random_state=0)), iris())
    add(
        "sgd_modified_huber_binary",
        make_pipeline(StandardScaler(), SGDClassifier(loss="modified_huber", random_state=0)),
        cancer(),
    )
    add(
        "sgd_modified_huber_multiclass",
        make_pipeline(StandardScaler(), SGDClassifier(loss="modified_huber", random_state=0)),
        iris(),
    )
    add("sgd_hinge", make_pipeline(StandardScaler(), SGDClassifier(random_state=0)), iris_named())
    add("linear_svc_binary", make_pipeline(StandardScaler(), LinearSVC(random_state=0)), cancer())
    add("linear_svc_multiclass", make_pipeline(StandardScaler(), LinearSVC(random_state=0)), iris())
    add(
        "linear_svc_crammer_singer",
        make_pipeline(StandardScaler(), LinearSVC(multi_class="crammer_singer", random_state=0)),
        iris(),
    )

    # Decision trees, random forests and extra trees.
    add("decision_tree_classifier", DecisionTreeClassifier(max_depth=5, random_state=0), iris(), extra=with_nan)
    add("decision_tree_regressor", DecisionTreeRegressor(max_depth=6, random_state=0), diabetes(), extra=with_nan)
    add("decision_tree_missing", DecisionTreeClassifier(max_depth=6, random_state=0), with_missing())
    add(
        "random_forest_classifier",
        RandomForestClassifier(n_estimators=10, max_depth=6, random_state=0),
        cancer(),
        extra=with_nan,
    )
    add(
        "random_forest_string_labels",
        RandomForestClassifier(n_estimators=5, max_depth=4, random_state=0),
        iris_named(),
    )
    add(
        "random_forest_regressor",
        RandomForestRegressor(n_estimators=10, max_depth=6, random_state=0),
        diabetes(),
        extra=with_nan,
    )
    add(
        "random_forest_missing",
        RandomForestRegressor(n_estimators=5, max_depth=5, random_state=0),
        diabetes_missing(),
    )
    add("extra_trees_classifier", ExtraTreesClassifier(n_estimators=10, max_depth=6, random_state=0), iris())
    add("extra_trees_regressor", ExtraTreesRegressor(n_estimators=10, max_depth=6, random_state=0), diabetes())

    # Gradient boosting.
    add("gradient_boosting_binary", GradientBoostingClassifier(n_estimators=20, random_state=0), cancer())
    add("gradient_boosting_multiclass", GradientBoostingClassifier(n_estimators=20, random_state=0), iris_named())
    add(
        "gradient_boosting_exponential",
        GradientBoostingClassifier(loss="exponential", n_estimators=20, random_state=0),
        cancer(),
    )
    add("gradient_boosting_regressor", GradientBoostingRegressor(n_estimators=30, random_state=0), diabetes())
    add(
        "gradient_boosting_huber_zero_init",
        GradientBoostingRegressor(loss="huber", init="zero", n_estimators=30, subsample=0.8, random_state=0),
        diabetes(),
    )

    # Histogram gradient boosting.
    add("hist_gradient_boosting_binary", HistGradientBoostingClassifier(max_iter=20, random_state=0), with_missing())
    add(
        "hist_gradient_boosting_multiclass",
        HistGradientBoostingClassifier(max_iter=20, random_state=0),
        iris_named(),
        extra=with_nan,
    )
    add("hist_gradient_boosting_regressor", HistGradientBoostingRegressor(max_iter=30, random_state=0), diabetes_missing())
    add(
        "hist_gradient_boosting_poisson",
        HistGradientBoostingRegressor(loss="poisson", max_iter=30, random_state=0),
        diabetes(),
        extra=with_nan,
    )

    # IsolationForest.
    add("isolation_forest", IsolationForest(n_estimators=20, random_state=0), cancer(), extra=with_nan)
    add(
        "isolation_forest_subsampled",
        IsolationForest(n_estimators=20, max_features=0.5, contamination=0.1, random_state=0),
        diabetes(),
    )

    # Whole pipelines with missing values.
    add(
        "pipeline_impute_scale_logistic",
        make_pipeline(SimpleImputer(add_indicator=True), StandardScaler(), LogisticRegression(max_iter=1000)),
        with_missing(),
    )
    add(
        "pipeline_impute_gradient_boosting",
        make_pipeline(SimpleImputer(strategy="median"), GradientBoostingClassifier(n_estimators=10, random_state=0)),
        with_missing(),
    )
    add(
        "pipeline_scale_isolation_forest",
        make_pipeline(StandardScaler(), IsolationForest(n_estimators=10, random_state=0)),
        diabetes(),
    )
    add(
        "pipeline_nested",
        make_pipeline(make_pipeline(SimpleImputer(strategy="median"), RobustScaler()), Ridge()),
        (with_missing()[0], with_missing()[1].astype(float)),
    )
    return out


def generate(out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("*.lk.json"):
        old.unlink()
    names = []
    with warnings.catch_warnings():
        # Convergence warnings from the small max_iter defaults, and the
        # imputer's warning about the empty column, are expected here.
        warnings.simplefilter("ignore")
        for name, model, (X, y), extra in fixtures():
            model.fit(X, None if isinstance(model, IsolationForest) else y)
            rows = sample_rows(model, X, extra(X) if extra else None)
            export(model, out_dir / f"{name}.lk.json", sample=rows)
            names.append(name)
    return names


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=ROOT / "test" / "fixtures", help="output directory")
    args = parser.parse_args(argv)
    names = generate(args.out)
    print(f"wrote {len(names)} fixtures to {args.out}")


if __name__ == "__main__":
    sys.exit(main())
