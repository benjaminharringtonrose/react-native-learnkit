---
title: Supported models
group: Reference
---

# Supported models

**Status: M4 (React Native API).** Every component in the table runs on the
device and matches scikit-learn on every parity fixture. Exporting anything else raises `UnsupportedStepError` naming the
step, and loading a file with an unknown step fails with
`step N (...) is not supported`.

The table is the plan for v0.1, by milestone. A row moves to "supported" when
the runtime runs it and the parity fixtures for it pass. Parameters and
formulas for each step are in [Model file format](model-format.md#steps).

| Component | Methods | Milestone | Status |
| --- | --- | --- | --- |
| `StandardScaler`, `MinMaxScaler`, `RobustScaler`, `MaxAbsScaler` | `transform` | M1 | supported |
| `SimpleImputer` (numeric and string columns; `add_indicator`, `keep_empty_features`) | `transform` | M1, M3 | supported |
| `Pipeline`, including nested pipelines | all | M1 | supported |
| `LinearRegression`, `Ridge`, `Lasso`, `ElasticNet` (single target) | `predict` | M1 | supported |
| `LogisticRegression` (binary, multinomial, one-vs-rest) | `predict`, `predict_proba`, `decision_function` | M1 | supported |
| `SGDClassifier`, `SGDRegressor`, `LinearSVC` | `predict`, `decision_function`, `predict_proba` where sklearn has it | M1 | supported |
| `DecisionTreeClassifier`, `DecisionTreeRegressor`, with categorical features from scikit-learn 1.10 (also in the forests) | `predict`, `predict_proba`, `apply` | M2, M3 | supported |
| `RandomForestClassifier`, `RandomForestRegressor`, `ExtraTreesClassifier`, `ExtraTreesRegressor` | `predict`, `predict_proba`, `apply` | M2 | supported |
| `GradientBoostingClassifier`, `GradientBoostingRegressor` (default or `"zero"` init) | `predict`, `predict_proba`, `decision_function`, `apply` | M2 | supported |
| `HistGradientBoostingClassifier`, `HistGradientBoostingRegressor`, including categorical features | `predict`, `predict_proba`, `decision_function` | M2, M3 | supported |
| `IsolationForest` | `predict`, `score_samples`, `decision_function` | M2 | supported |
| `OneHotEncoder`, `OrdinalEncoder` (string and number categories; `drop`, infrequent categories, every `handle_unknown`) | `transform` | M3 | supported |
| `ColumnTransformer` (`remainder` `"drop"`, `"passthrough"` or a transformer) | all | M3 | supported |
| `GaussianNB`, `BernoulliNB`, `MultinomialNB`, `ComplementNB` | `predict`, `predict_proba` | M3 | supported |

In the app, each method is a camel-cased call with an `*Async` form:
`predict`, `predictProba`, `decisionFunction`, `transform`, `scoreSamples`
and `apply`, plus `selfTest`. As in scikit-learn, `transform` belongs to a
pipeline of transformers only; its output keeps category strings as strings
(a string the model never saw passes through as itself).

Tree models take missing values and infinities exactly where the fitted
sklearn model does: `HistGradientBoosting*` and `IsolationForest` take both,
`DecisionTree*` and the forests take NaN when sklearn's version supports it,
`GradientBoosting*` takes neither.

Category features take strings in row objects; a `Float64Array` can't hold
them. A string the model never saw follows the encoder's `handle_unknown`.

Not supported yet: `FunctionTransformer` with a function (never: it is
arbitrary Python), multi-output models, `CategoricalNB`, and
`OneVsRestClassifier` wrappers.

At run time, `supportedSteps()` returns what the installed runtime can run,
and `learnkit_export.supported_steps()` what the exporter can write.
