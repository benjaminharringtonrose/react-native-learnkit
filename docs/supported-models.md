---
title: Supported models
group: Reference
---

# Supported models

**Status: M0 (scaffold).** The runtime and the exporter read and write the
model file format, but no scikit-learn steps are registered yet. Exporting any
model raises `UnsupportedStepError`, and loading a file with steps fails with
`step N (...) is not supported`.

The table is the plan for v0.1, by milestone. A row moves to "supported" when
the runtime runs it and the parity fixtures for it pass.

| Component | Methods | Milestone | Status |
| --- | --- | --- | --- |
| `StandardScaler`, `MinMaxScaler`, `RobustScaler`, `MaxAbsScaler` | `transform` | M1 | planned |
| `SimpleImputer` | `transform` | M1 | planned |
| `Pipeline` | all | M1 | planned |
| `LinearRegression`, `Ridge`, `Lasso`, `ElasticNet` | `predict` | M1 | planned |
| `LogisticRegression` | `predict`, `predict_proba`, `decision_function` | M1 | planned |
| `SGDClassifier`, `SGDRegressor`, `LinearSVC` | `predict`, `decision_function`, `predict_proba` where sklearn has it | M1 | planned |
| `DecisionTreeClassifier`, `DecisionTreeRegressor` | `predict`, `predict_proba`, `apply` | M2 | planned |
| `RandomForest*`, `ExtraTrees*` | `predict`, `predict_proba`, `apply` | M2 | planned |
| `GradientBoosting*` | `predict`, `predict_proba`, `decision_function` | M2 | planned |
| `HistGradientBoosting*` | `predict`, `predict_proba`, `decision_function` | M2 | planned |
| `IsolationForest` | `predict`, `score_samples`, `decision_function` | M2 | planned |
| `OneHotEncoder`, `OrdinalEncoder` | `transform` | M3 | planned |
| `ColumnTransformer` | all | M3 | planned |
| `GaussianNB`, `BernoulliNB`, `MultinomialNB` | `predict`, `predict_proba` | M3 | planned |

At run time, `supportedSteps()` returns what the installed runtime can run,
and `learnkit_export.supported_steps()` what the exporter can write.
