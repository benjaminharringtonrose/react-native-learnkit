---
title: Supported models
group: Reference
---

# Supported models

**Status: M2 (trees).** The scalers, `SimpleImputer`, `Pipeline`, the
linear models and the tree models below run on the device and match scikit-learn on every parity
fixture. Exporting anything else raises `UnsupportedStepError` naming the
step, and loading a file with an unknown step fails with
`step N (...) is not supported`.

The table is the plan for v0.1, by milestone. A row moves to "supported" when
the runtime runs it and the parity fixtures for it pass. Parameters and
formulas for each step are in [Model file format](model-format.md#steps).

| Component | Methods | Milestone | Status |
| --- | --- | --- | --- |
| `StandardScaler`, `MinMaxScaler`, `RobustScaler`, `MaxAbsScaler` | `transform` | M1 | supported |
| `SimpleImputer` (numeric columns; `add_indicator`, `keep_empty_features`) | `transform` | M1 | supported |
| `Pipeline`, including nested pipelines | all | M1 | supported |
| `LinearRegression`, `Ridge`, `Lasso`, `ElasticNet` (single target) | `predict` | M1 | supported |
| `LogisticRegression` (binary, multinomial, one-vs-rest) | `predict`, `predict_proba`, `decision_function` | M1 | supported |
| `SGDClassifier`, `SGDRegressor`, `LinearSVC` | `predict`, `decision_function`, `predict_proba` where sklearn has it | M1 | supported |
| `DecisionTreeClassifier`, `DecisionTreeRegressor` | `predict`, `predict_proba`, `apply` | M2 | supported |
| `RandomForestClassifier`, `RandomForestRegressor`, `ExtraTreesClassifier`, `ExtraTreesRegressor` | `predict`, `predict_proba`, `apply` | M2 | supported |
| `GradientBoostingClassifier`, `GradientBoostingRegressor` (default or `"zero"` init) | `predict`, `predict_proba`, `decision_function`, `apply` | M2 | supported |
| `HistGradientBoostingClassifier`, `HistGradientBoostingRegressor` (numeric features) | `predict`, `predict_proba`, `decision_function` | M2 | supported |
| `IsolationForest` | `predict`, `score_samples`, `decision_function` | M2 | supported |
| `OneHotEncoder`, `OrdinalEncoder` | `transform` | M3 | planned |
| `ColumnTransformer` | all | M3 | planned |
| `GaussianNB`, `BernoulliNB`, `MultinomialNB` | `predict`, `predict_proba` | M3 | planned |

In the app, `predict`, `predictProba`, `decisionFunction` (each with an
`*Async` form) and `selfTest` are available. `transform`, `apply` and
`scoreSamples` run in the C++ core, and the parity fixtures check them, but
they reach JavaScript in M4 (`selfTest` already checks them).

Tree models take missing values and infinities exactly where the fitted
sklearn model does: `HistGradientBoosting*` and `IsolationForest` take both,
`DecisionTree*` and the forests take NaN when sklearn's version supports it,
`GradientBoosting*` takes neither.

Not supported yet: `SimpleImputer` on string columns and categorical splits
in tree models (M3), multi-output models, and `OneVsRestClassifier`
wrappers.

At run time, `supportedSteps()` returns what the installed runtime can run,
and `learnkit_export.supported_steps()` what the exporter can write.
