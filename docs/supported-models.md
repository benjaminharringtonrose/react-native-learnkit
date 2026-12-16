---
title: Supported models
group: Reference
---

# Supported models

**Status: M1 (linear path).** The scalers, `SimpleImputer`, `Pipeline` and the
linear models below run on the device and match scikit-learn on every parity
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
| `DecisionTreeClassifier`, `DecisionTreeRegressor` | `predict`, `predict_proba`, `apply` | M2 | planned |
| `RandomForest*`, `ExtraTrees*` | `predict`, `predict_proba`, `apply` | M2 | planned |
| `GradientBoosting*` | `predict`, `predict_proba`, `decision_function` | M2 | planned |
| `HistGradientBoosting*` | `predict`, `predict_proba`, `decision_function` | M2 | planned |
| `IsolationForest` | `predict`, `score_samples`, `decision_function` | M2 | planned |
| `OneHotEncoder`, `OrdinalEncoder` | `transform` | M3 | planned |
| `ColumnTransformer` | all | M3 | planned |
| `GaussianNB`, `BernoulliNB`, `MultinomialNB` | `predict`, `predict_proba` | M3 | planned |

In the app, M1 exposes `predict`, `predictProba`, `decisionFunction` (each
with an `*Async` form) and `selfTest`. `transform` runs in the C++ core, and
the parity fixtures check it, but it reaches JavaScript in M4.

Not supported yet: `SimpleImputer` on string columns (M3), multi-output
regression, and `OneVsRestClassifier` wrappers.

At run time, `supportedSteps()` returns what the installed runtime can run,
and `learnkit_export.supported_steps()` what the exporter can write.
