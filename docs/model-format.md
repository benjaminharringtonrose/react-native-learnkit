---
title: Model file format
group: Reference
---

# Model file format (`.lk.json`, schema version 5)

A `.lk.json` file is a fitted scikit-learn model or `Pipeline`, written by
`learnkit-export` and read by the C++ runtime (`cpp/Model.cpp`). It is
strict JSON (numbers, strings, names and structure, never code), so an app
can `import` it and Metro parses it like any other JSON file. The app never
loads a pickle.

The exporter (`python/learnkit_export`) and the runtime are tested against
each other, and both check `schema_version`.

## Example

```json
{
  "format": "learnkit",
  "schema_version": 1,
  "exporter_version": "0.0.1",
  "sklearn_version": "1.10.0",
  "input": {
    "features": [
      { "name": "tenure_months", "type": "number" },
      { "name": "monthly_spend", "type": "number" }
    ]
  },
  "steps": [
    { "type": "SimpleImputer", "missing_values": null, "statistics": [14.5, 52.1],
      "keep_empty_features": false, "indicator": null },
    { "type": "StandardScaler", "mean": [14.5, 52.1], "scale": [9.2, 20.7] },
    { "type": "LogisticRegression", "coef": [[-1.31, 0.42]], "intercept": [-0.8], "proba": "logistic" }
  ],
  "output": {
    "task": "classification",
    "classes": ["stay", "churn"],
    "methods": ["predict", "predict_proba", "decision_function"]
  },
  "sample": {
    "inputs": [{ "tenure_months": 14, "monthly_spend": null }],
    "outputs": {
      "predict": ["stay"],
      "predict_proba": [[0.67, 0.33]],
      "decision_function": [-0.73]
    }
  }
}
```

## Fields

| Field | Type | Required | Meaning |
| --- | --- | --- | --- |
| `format` | `"learnkit"` | yes | Identifies the file |
| `schema_version` | integer | yes | Version of this spec, a whole number from 1; the lowest one the file needs ([Compatibility](#compatibility)): 1, 2 for a file with [packed arrays](#packed-arrays), 3 for a classifier with several outputs, 4 for a `ColumnTransformer` with weights, or 5 for a text vectorizer with a character analyzer or `strip_accents`, a CatBoost classifier's `probability_threshold`, a step fitted on float32 data (`fit_dtype`), or the other 0.22 additions listed under [Compatibility](#compatibility), or 6 for an XGBoost model's `sorted_quantiles`. The runtime refuses a file newer than it reads |
| `exporter_version` | string | yes | `learnkit-export` version that wrote the file |
| `sklearn_version` | string | yes | scikit-learn version the model was fitted with |
| `metadata` | object | no | From 0.6. The app's own fields, written at export and read as `model.metadata`. Any JSON object; the runtime only checks that it is one |
| `input.features` | array | yes | One entry per input column, in order, at least one: `name` (unique, not empty, from `feature_names_in_`, or `x0`, `x1`, ... for array input) and `type`: `"number"` (a number or `null`; from 0.22 also `true` or `false`, read as 1 and 0 as numpy reads them, so a boolean column, and an encoder fitted on one, whose categories are written as 0 and 1, takes either), `"category"` (a string or `null`), `"text"` (a string, read by a text vectorizer) or, from 0.20, `"hashed"` (an object or array, read by a `FeatureHasher`). The first step that reads a column decides its type ([Categories](#categories), [Text](#text), [Hashed features](#hashed-features)). A pipeline fitted on a list of strings, with a vectorizer first, has one text feature named by the exporter's `text_feature` (`"text"` by default); one with a `FeatureHasher` first has one hashed feature named by `hashed_feature` (`"features"` by default). A category feature may list `categories`: the strings its encoder was fitted with (`categories_`, through any steps before the encoder), for apps to offer; the runtime doesn't read them (only a category feature may have the list). A number, category or hashed feature may be `optional` (`true`; from 0.16): a row may leave it out, which reads as 0 for a number, as a string the model doesn't know for a category, and (from 0.22) as an empty list for a hashed feature ([Dicts](#dicts)). Columns a leading `ColumnTransformer` drops are left out, and its column indices count only the columns kept |
| `steps` | array | yes | Pipeline steps in order, at least one: any number of transformers, then at most one final estimator. Each is `{ "type": <sklearn class name>, ...fitted parameters }` ([Steps](#steps)). A nested `Pipeline` is flattened |
| `output.task` | string | yes | `classification`, `regression`, `anomaly_detection`, `transform`, `clustering`, `neighbors` (0.11), `density` (0.19) or `covariance` (0.19). It must agree with the final step: a classifier, a regressor, an anomaly detector (`IsolationForest`), a clusterer (`KMeans`, `GaussianMixture`), `NearestNeighbors`, `KernelDensity`, a covariance estimator (`EmpiricalCovariance`), or none (`transform`) |
| `output.classes` | array | classifiers only | `classes_` of the final estimator, strings or numbers, or from 0.22 booleans (`schema_version` 5: a runtime before it would read them as 0 and 1; never mixed with other labels), which the app gets as `true` and `false`. One class (0.22) for a classifier fitted on one, written as a `DummyClassifier`. For a classifier with several outputs (`schema_version` 3; a final `MultiOutputClassifier` or `ClassifierChain` step, or a multilabel `OneVsRestClassifier`, `MLPClassifier` or (from 0.16) `RidgeClassifier`, each label `[0, 1]`), a list per output: `[["no", "yes"], [1, 2, 3]]`. `predict` then gives a label per output, and the sample's `predict` an array per row; `predict_proba` gives each output's probabilities one after another (a `ClassifierChain` and a multilabel model, as scikit-learn does, give each output's positive-class probability) |
| `output.names` | array | no | From 0.15. Each output's name, strings or numbers, for a model with several outputs: one per `output.classes` list or per target. The exporter writes it for a multilabel model fitted on a `MultiLabelBinarizer`'s (or a multiclass `LabelBinarizer`'s) columns: their `classes_` |
| `output.targets` | number | no | From 0.5. Values `predict` gives per row, a whole number from 1 to 2²⁰; 1 when absent. More than 1 only for regression, and it must match the final step (a `MultiOutputRegressor` with that many estimators). A classifier with several outputs has no `targets`: its outputs are `output.classes`' lists |
| `output.methods` | array | yes | Methods the model supports, at least one: any of `predict`, `predict_proba`, `decision_function`, `transform`, `score_samples`, `apply`, `kneighbors` (0.11; written only for `NearestNeighbors`, whose only method it is), and `mahalanobis` (0.19; the covariance estimators and `EllipticEnvelope`). The runtime refuses a file that lists a method it can't compute for the model. A file doesn't list `predict_log_proba`, `inverse_transform`, `decision_path`, or `kneighbors` for any model but `NearestNeighbors`: the runtime offers them where scikit-learn has them ([Methods the runtime adds](#methods-the-runtime-adds)) |
| `sample` | object | no | Parity sample (absent or `null`: none): `inputs` (rows keyed by feature name, every feature present but an `optional` one a row leaves out, `null` for missing, a boolean column's values as 0 and 1) and `outputs` (one array per method, each one of `output.methods`, one entry per input row, shaped as scikit-learn returns them; an entry may be nested, as `GradientBoosting*.apply`'s stages × trees, and is read in row-major order). `selfTest()` runs it |

A reader ignores a field it doesn't know, here and in a step: that is how optional fields
arrive without breaking older runtimes, and why a field an older runtime must not ignore
raises the file's `schema_version` ([Compatibility](#compatibility)).

## Methods the runtime adds

Some of scikit-learn's methods are computed from what a file already holds, so files don't list them and their outputs aren't in a sample: a runtime that predates them refuses a file naming a method it doesn't know. Any file, from any exporter version, gets them in a runtime that has them.

| Method | Where | How |
|---|---|---|
| `predict_log_proba` (0.11) | the file lists `predict_proba`, and the final step is `LogisticRegression`, `LogisticRegressionCV`, `DummyClassifier`, `SGDClassifier`, `DecisionTreeClassifier`, `ExtraTreeClassifier`, `RandomForestClassifier`, `ExtraTreesClassifier`, `GradientBoostingClassifier`, `MLPClassifier`, `SVC` or `NuSVC` | `log(predict_proba)` per value, as scikit-learn's `np.log(self.predict_proba(X))` (`log(0)` is `-inf`) |
| `predict_log_proba` (0.11) | the final step is `GaussianNB`, `MultinomialNB`, `BernoulliNB` or `ComplementNB` | `jll - logsumexp(jll)`, scikit-learn's own formula, from the joint log likelihood `predict_proba` uses |
| `predict_log_proba` (0.13) | the final step is `FixedThresholdClassifier` or `TunedThresholdClassifierCV` whose estimator's final step is in one of the rows above | its estimator's `predict_log_proba` |
| `predict_log_proba` (0.14) | the file lists `predict_proba`, and the final step is `AdaBoostClassifier` | `log(predict_proba)`, as above |
| `predict_log_proba` (0.14) | the final step is `CategoricalNB`, `NearestCentroid` (Euclidean) or `BaggingClassifier` | `CategoricalNB`: as the other naive Bayes models. `NearestCentroid`: scikit-learn's log-softmax of the scores (`s - max(s)`, then minus `log(sum(exp(...)))`). `BaggingClassifier`: see [Ensembles](format/ensembles.md#ensembles) |
| `predict_log_proba` (0.17) | the final step is `LinearDiscriminantAnalysis` | `log(predict_proba)`, a probability of 0 raised to the smallest normal number first, as scikit-learn does |
| `predict_joint_log_proba` (0.14) | the final step is `GaussianNB`, `MultinomialNB`, `BernoulliNB`, `ComplementNB` or `CategoricalNB`, after any other steps (scikit-learn's `Pipeline` doesn't pass it on; the runtime does) | the joint log likelihood `jll` of [Naive Bayes](format/linear.md#naive-bayes), one value per class |
| `predict_std` (0.19) | the final step is `GaussianProcessRegressor`, or a `BayesianRidge` or `ARDRegression` whose step has `std`, after any other steps | `predict(X, return_std=True)`'s standard deviation, `targets` values per row: [Gaussian processes](format/probabilistic.md#gaussian-processes), and for the linear models `sqrt((xs @ sigma * xs).sum() + 1 / alpha)` over `std.columns`, `xs` the row less `std.center` |
| `predict_cov` (0.19) | the final step is `GaussianProcessRegressor`, after any other steps | `predict(X, return_cov=True)`'s covariance between every pair of a call's rows (rows × rows × targets), so it depends on all the rows passed together. A sample's expected output gives row `i`'s covariance with each row, `j * targets + t` |
| `inverse_transform` (0.11) | a pipeline of transformers, each with an inverse (below), whose `transform` writes numbers only | each step's inverse, last step first, as scikit-learn's `Pipeline.inverse_transform` runs them |
| `kneighbors` (0.11) | the final step is `KNeighborsClassifier`, `KNeighborsRegressor` or `LocalOutlierFactor`, after any other steps | the `n_neighbors` nearest stored points, as [Nearest neighbours](format/neighbors.md#nearest-neighbours) finds them |
| `radius_neighbors` (0.11) | the final step is `RadiusNeighborsClassifier`, `RadiusNeighborsRegressor` or `NearestNeighbors`, after any other steps | every stored point within `radius`, as [Nearest neighbours](format/neighbors.md#nearest-neighbours) finds them |
| `staged_predict`, `staged_predict_proba`, `staged_decision_function` (0.11) | the final step is `GradientBoostingClassifier` or `HistGradientBoostingClassifier` (all three), or `GradientBoostingRegressor` or `HistGradientBoostingRegressor` (`staged_predict`), after any other steps | `predict`, `predict_proba` or `decision_function` after each stage, as [Boosting](format/trees.md#trees) adds the stages |
| `staged_predict`, `staged_predict_proba`, `staged_decision_function` (0.14) | the final step is `AdaBoostClassifier` (all three) or `AdaBoostRegressor` (`staged_predict`), after any other steps | the method's values after each member, as [Ensembles](format/ensembles.md#ensembles) describes |
| `decision_path` (0.11) | the final step is `DecisionTreeClassifier`, `DecisionTreeRegressor`, `ExtraTreeClassifier`, `ExtraTreeRegressor`, `RandomForestClassifier`, `RandomForestRegressor`, `ExtraTreesClassifier` or `ExtraTreesRegressor`, after any other steps | the nodes each tree's walk visits, as `predict` walks it |
| `score` (0.20) | where scikit-learn's model has `score`: below | `score(X, y, sample_weight)`: one number for a call's rows |

`score` is scikit-learn's `score(X, y, sample_weight=None)`, for the rows of one call together. What it computes depends on the model, as in scikit-learn:

| Model | `score` | `y` | Weights |
|---|---|---|---|
| a classifier (task `classification`) | accuracy: the share of rows whose `predict` is `y` (every output of a row, for several outputs), as `accuracy_score`; a `y` label the model doesn't know counts as wrong. With several outputs, scikit-learn's `accuracy_score` takes only 0/1 columns, so the runtime refuses other labels as it does; a `MultiOutputClassifier` (not `native`, below) takes any labels, as its own `score` | a label per row, as `predict` gives them | yes |
| a regressor (task `regression`) | R², as `r2_score` (several targets: their average, `uniform_average`); NaN for fewer than two rows; 1 when `y` is constant and predicted exactly, 0 when it is constant and not (`force_finite`). A prediction of NaN is refused, as `r2_score` refuses it | a value (an array of `targets` values) per row | yes |
| `PoissonRegressor`, `GammaRegressor`, `TweedieRegressor` whose step has `power` | D², the share of deviance explained: `1 - (dev + c) / (dev_null + c)` over the half Tweedie deviance of `power` (with the link's form for `power` 0 and 1, as scikit-learn's losses), `dev_null` the deviance of predicting the (weighted) mean of `y`. `y` must be in the loss's range: any value for `power` 0, at least 0 below 2, above 0 from 2 | a value per row | yes |
| `KMeans`, `MiniBatchKMeans`, `BisectingKMeans` | minus the inertia: the (weighted) sum of each row's squared distance to its nearest centre | none | yes |
| `GaussianMixture`, `BayesianGaussianMixture` | the mean of `score_samples` | none | no |
| `KernelDensity` | the sum of `score_samples` | none | no |
| `PCA`, `FactorAnalysis` ending a model of transformers, whose step has `score_samples` (0.22) | the mean of `score_samples`, the Gaussian log-likelihood ([PCA](format/preprocessing.md#pca-incrementalpca)) | none | no |
| `EllipticEnvelope` | accuracy against `y`'s `1` and `-1`, as a classifier's | `1` (inlier) or `-1` per row | yes |
| the covariance estimators (task `covariance`) | the Gaussian log-likelihood of the rows' own covariance (`X - location`, divided by the rows) under the model: `(-sum(test_cov * precision) + logdet(precision) - p log(2π)) / 2` | none | no |

`score` is absent for a GLM file without `power` (written before 0.20), a `LogisticRegressionCV` with its own `scoring`, and models scikit-learn gives no `score` (clusterers without `predict`'s distances such as `AffinityPropagation`, `MeanShift` and `Birch`, `IsolationForest`, `LocalOutlierFactor`, `OneClassSVM`, `NearestNeighbors`, transformers). Its result is within the parity tolerance of scikit-learn's; an XGBoost regressor's R², which scikit-learn computes in its float32 predictions' type, within float32's precision.

`decision_path` gives, per row, each tree's path: its node ids (scikit-learn's numbering, as `apply`'s) from the root, 0, to the leaf. scikit-learn returns a sparse indicator matrix over every tree's nodes (and, for a forest, each tree's first column); the runtime writes the nodes the indicator marks instead, which holds the same information. In a `Float64Array`, each tree has a slot of its depth + 1 values, the path then `-1`s, the trees side by side.

`inverse_transform` reads rows of `transform`'s output and writes the model's features. Each step's inverse is scikit-learn's, in the same order of operations, and takes what scikit-learn's `check_array` lets in (the scalers, `PowerTransformer` and `OrdinalEncoder` take NaN; none takes an infinity but `SimpleImputer`, which checks nothing):

| Step | Inverse |
|---|---|
| `StandardScaler`, `RobustScaler` | `x = x * scale`, then `x = x + mean` (`center`), each when present. Bit-identical |
| `MinMaxScaler` | `x = x - min`, then `x = x / scale`. Clipping isn't undone. Bit-identical |
| `MaxAbsScaler` | `x = x * scale`. Bit-identical |
| `QuantileTransformer` | for `"normal"`, scipy's `norm.cdf` first (cephes' `ndtr` with the maths library's `erf` and `erfc`); then the quantiles' first value below `1e-7` (`"normal"`) or at 0 (`"uniform"`), the last above `1 - 1e-7` or at 1, and `interp(x, references, quantiles)` between. NaN passes through. Within the parity tolerance |
| `FunctionTransformer` | `inverse_func` on each value, or the values unchanged when it is `null`. Bit-identical for the functions `func` is; else within the parity tolerance |
| `PowerTransformer` | the standardizing undone as `StandardScaler`'s, then scipy's `inv_boxcox` (`exp(log1p(lambda * x) / lambda)`, `exp(x)` for lambda 0) or scikit-learn's Yeo-Johnson inverse (`np.power`) |
| `KBinsDiscretizer` | for `"onehot"`, each block's first largest column (a block of zeros is an error); the bin, truncated to an integer, becomes its centre `(edges[b + 1] + edges[b]) * 0.5`, rounded to float32 when `float32`. A bin outside the column's bins is an error |
| `OneHotEncoder` | each block's first largest column gives its category; a block of zeros gives the dropped category, or missing with `handle_unknown` other than `"error"`, or is an error. Not with infrequent categories (a column several categories set), where scikit-learn gives `"infrequent_sklearn"` |
| `OrdinalEncoder` | the missing category's code gives it back (missing), `unknown_value` gives missing, and any other code, truncated, is the category at that index. A code outside the categories is an error. Not with infrequent categories |
| `SimpleImputer` | only with `indicator` (`add_indicator=True`): the values back in their columns, a column flagged missing becomes missing, a dropped column 0. scikit-learn takes the columns flagged in every row of a call to be the dropped ones; the runtime knows them, so a row's answer doesn't depend on its batch. The two differ only when every row of a call flags a column that was kept, or leaves a dropped one unflagged |
| `VarianceThreshold`, `Select*`, `GenericUnivariateSelect`, `RFE`, `RFECV`, `SequentialFeatureSelector` | the kept columns back in place, 0 in the others. A leading selector's dropped columns aren't features of the file, so they aren't in the output |
| `PCA`, `IncrementalPCA` | `x[j] = sum over i of y[i] * components[i][j]`, then `+ mean[j]`; whitened, each component times `inverse_scale[i]` first. Within the parity tolerance (BLAS). Needs `mean` (files from 0.11) |
| `TruncatedSVD` | `x[j] = sum over i of y[i] * components[i][j]`. Within the parity tolerance |
| `FastICA`, `GaussianRandomProjection`, `SparseRandomProjection` | the projection's `inverse` maps, then `* scale` and `+ mean` where present ([Projections](format/decomposition.md#projections)). Within the parity tolerance |
| `KernelPCA` | with `fit_inverse_transform=True` only: its `inverse` kernel map ([Kernel maps](format/decomposition.md#kernel-maps-and-approximations)). Within the parity tolerance |
| `FeatureAgglomeration` | each column gets its cluster's value. Exact |
| `SparsePCA`, `MiniBatchSparsePCA` (0.18) | `x[j] = sum over i of y[i] * components[i][j]`, then `+ mean[j]`. Within the parity tolerance |
| `NMF`, `MiniBatchNMF` (0.18) | `x[j] = sum over i of W[i] * components[i][j]`. Within the parity tolerance |
| `SparseCoder`, `DictionaryLearning`, `MiniBatchDictionaryLearning` (0.18) | the code (with `split_sign`, its positive half less its negative half) `@ dictionary`. Within the parity tolerance |

The other transformers have no `inverse_transform` in scikit-learn (`Binarizer`, `Normalizer`, `PolynomialFeatures`, `ColumnTransformer`, `TargetEncoder`, `TfidfTransformer`, `HashingVectorizer`, the clusterers' distances). The text vectorizers have one that returns each row's terms, which the runtime doesn't offer.

The repository checks them against scikit-learn on every fixture that has them (`test/fixtures/*.expected.json`), within the [parity rule](#parity) (`decision_path` exactly); `inverse_transform` on scikit-learn's `transform` output for the sample.

## Numbers

- Numbers are written with Python's `repr`, the shortest text that reads back
  to the same double, so the runtime sees exactly the fitted values.
- JSON has no NaN, so `null` in a numeric position means NaN: a missing
  sample input, `SimpleImputer` `missing_values` of NaN, a statistic for a
  column that had no values, a transform output that passed a NaN through.
- Infinite parameters can't be written; the exporter refuses them. The one
  exception is a tree split threshold, written as the string `"inf"` or
  `"-inf"` ([Trees](format/trees.md#trees)).
- The runtime's parser also reads the tokens `NaN`, `Infinity` and
  `-Infinity`, but `learnkit-export` never writes them.
- Other numbers are never written as strings; the runtime rejects them.

### Packed arrays

From `schema_version` 2, any array of numbers under `steps` may be written
packed: its values as base64 (RFC 4648, padded) of little-endian binary.

```json
{ "packed": "f64", "shape": [4], "base64": "AAAAAAAA8D8AAAAAAAAAQAAAAAAAAAhAAAAAAAAAEEA=" }
```

| Field | Meaning |
| --- | --- |
| `packed` | The element type: `"f64"` (float64), `"f32"` (float32, widened to float64) or `"i32"` (int32) |
| `shape` | `[n]` for a list of `n` numbers, or `[rows, columns]` for a list of `rows` lists of `columns` numbers each, in row-major order. Every size is at least 1, and their product is the number of values the data holds |
| `base64` | The values |

An object with a `packed` field is a packed array, and has only these three
fields. The runtime reads it as exactly the plain list it stands for, so
any step field that takes a list of numbers (or a list of lists) takes a
packed one, with the same bits. NaN is a NaN value; `null` can't appear.

`export(..., packed=True)` packs the long lists that come out shorter
packed: float arrays such as coefficients, stored points and weights
(about 45% smaller, and faster to load) but not small whole numbers such as
tree node indices, which are shorter as JSON. A file with nothing packed
keeps `schema_version` 1. `learnkit-export` doesn't write `f32` yet.

## Binary files

A binary model file (`.lkb`, react-native-learnkit 0.19 and later) is the
same document with its long lists of numbers moved out of the JSON, stored
as raw little-endian values the loader copies rather than parses. For a
large tree ensemble that is most of the load time: a 400-tree forest of 2.2
million nodes (98 MB of JSON) loads in 69 ms instead of 283 ms on a Mac, and
the file is 13% smaller.

| Bytes | Content |
| --- | --- |
| 0–3 | `LKB1`: the magic and the container version (`1`) |
| 4–7 | The header's length in bytes, a little-endian uint32 |
| 8– | The header: a learnkit document in UTF-8 JSON, as described on this page |
| | Zero bytes up to the next multiple of 8, counted from the file's start |
| | The buffer, to the end of the file |

In the header, any array of numbers under `steps` may be a raw array: an
object that points into the buffer.

```json
{ "raw": "i16", "shape": [2, 3], "offset": 64 }
```

| Field | Meaning |
| --- | --- |
| `raw` | The element type: `"f64"`, `"f32"`, `"i32"`, `"i16"` or `"i8"` (float64, float32, and signed integers of 32, 16 and 8 bits), each read as float64 |
| `shape` | `[n]` or `[rows, columns]`, row-major, as for [packed arrays](#packed-arrays) |
| `offset` | Where the values start, in bytes from the buffer's start: a multiple of the element's size |

Each raw array has bytes of its own: together a file's raw arrays may take
no more bytes than the buffer holds, so what a file unpacks to is bounded by
its size. The runtime refuses a file whose arrays ask for more (two arrays
over the same bytes).

A raw array has only these three fields, and is read as exactly the plain
list it stands for, so steps see the same values as from JSON. The loader
checks that every array lies inside the buffer; a raw array in a JSON file
is refused. The header's `schema_version` follows the rules below; the
exporter writes at least 2. A runtime before 0.19 refuses a binary file
with "JSON parse error".

`learnkit-export` writes one for a path ending in `.lkb`, or with
`binary=True` (`to_binary(document)` gives the bytes). It stores every list
of 16 or more numbers, and every rectangular list of lists, in the
narrowest type that holds its values exactly: tree node indices and
features as int8 or int16, thresholds as float32 where float32 holds them
exactly, and float64 otherwise.

## Categories

A `"category"` feature takes strings. Every string a step was fitted with
(an encoder's categories, a `SimpleImputer` statistic or `missing_values`)
is known to the model; an input string it doesn't know is an unknown
category, which each encoder handles as its `handle_unknown` says. Strings
reach only the steps that take them: encoders, `SimpleImputer` and
`ColumnTransformer`. A file that sends a string column to any other step is
refused when it loads.

`null` is the missing value for both types. In a category list, `null` is
the missing-value category (NaN or None in scikit-learn; the exporter refuses a
list with both). A `Float64Array` input can't hold strings, so models with
category features take row objects.

In a sample's `transform` output, a column of strings holds strings.

## Dicts

A pipeline that starts with a `DictVectorizer` was fitted on dicts. Each of
their keys is an input feature, marked `optional`: a key that holds strings
is a `"category"` feature (its `categories` are the strings seen in
fitting), one that holds numbers a `"number"` feature. A row, in the app and
in the sample, may leave any of them out, as a dict may: a left-out number
reads as 0 and a left-out category as an unknown string, which is what
scikit-learn's `transform` makes of an absent key. Keys the model doesn't
know are ignored. The exporter refuses a key that held both numbers and
strings, and keys that aren't strings.

From 0.22 a key may hold lists of strings (`{"tags": ["sale", "gift"]}`),
each string counted in its `key=value` column as scikit-learn counts them.
scikit-learn names a list's strings and a single string the same way, so
the exporter goes by the sample: a key that holds a list in any sample row
is a `"hashed"` feature (optional), which takes a list in the app (a JSON
array, as a `FeatureHasher`'s value travels; a string there becomes a list
of one in the sample). Left out or `null`, the list is empty. Runtimes
before 0.22 refuse such a file (an optional hashed feature).

## Text

A `"text"` feature takes a string, a whole document: a vectorizer splits it
into words and counts them. Text reaches only the vectorizers and the steps
that pass columns on to them (`ColumnTransformer`, the ensembles); a file
that sends it to any other step is refused when it loads. A text value can't
be missing (scikit-learn refuses `None` and NaN there too), and a
`Float64Array` can't hold one.

The runtime splits text as Python does, without a regular expression
library: `str.lower()` (full lowercase mappings and the Greek final sigma
rule), then the maximal runs of `\w` characters as Python's `re` defines
them. Python's Unicode version depends on the Python (3.10 has 13.0.0, 3.14
has 16.0.0), so a vectorizer records the version of the Python that exported
it in `unicode_version`, and the runtime uses that version's rules. It knows
13.0.0, 14.0.0, 15.0.0, 15.1.0 and 16.0.0; a file with another version is
refused. Its tables are generated by asking each Python about every code
point (`scripts/generate_unicode_tables.py`).

## Hashed features

A `"hashed"` feature (from 0.20) takes what scikit-learn's `FeatureHasher`
takes for one row, by its `input_type`: an object of feature names to
numbers, booleans or strings (`"dict"`), a list of names (`"string"`), or a
list of `[name, value]` pairs (`"pair"`). Its names are open: one the model
never saw is hashed like any other, which is the point of a hasher. In the
sample a hashed value is that object or list. It reaches only `FeatureHasher`
and the steps that pass columns on to it, as text does; a hashed value can't
be missing, and a `Float64Array` can't hold one.

The app's value reaches the step as JSON, written one way on every path
(the bindings, the WebAssembly build, the file's sample): a finite number so
that it reads back exactly, NaN as `null`, and an infinity as `1e999` or
`-1e999`, which read back as infinities. So a value of NaN or an infinity,
which the file's own JSON can't hold, still reaches the step as itself.
Objects and arrays nest at most 8 deep.

## Steps

Each step's page lists its fitted parameters, with the formula the runtime
applies to a row `x`. Arrays marked *per column* hold one value per column the
step receives; the runtime checks their lengths. The formulas repeat
the scikit-learn operations in the same order, so transformer outputs are
bit-identical to scikit-learn, except where scikit-learn's own order depends
on the machine (see [Parity](#parity)).

Every step is an object with `type`, the scikit-learn class's name, which decides its other
fields. A field is required unless its page calls it optional or names the release that added
it: a file written before that release doesn't have it, and reads as before. Any step may have
`fit_dtype` (`"float32"` or `"float64"`, optional, from 0.22; [Parity](#parity)). A step that
holds other steps (a `ColumnTransformer`'s `transformers`, an ensemble's `estimators`) holds
them as `steps` lists like the file's own. The repository checks that every field a step
carries in the parity fixtures is named on its page.

| Page | Steps |
| --- | --- |
| [Preprocessing steps](format/preprocessing.md) | Scalers, imputers, `DictVectorizer`, the row-wise transformers and the feature selectors. |
| [Projections and embeddings](format/decomposition.md) | Linear projections, kernel maps and approximations, neighbour graphs and manifold embeddings, and the transforms that run a solver per row. |
| [Encoders and ColumnTransformer](format/encoders.md) | The category encoders, and `ColumnTransformer` and `FeatureUnion`. |
| [Text vectorizers](format/text.md) | `CountVectorizer`, `TfidfVectorizer`, `TfidfTransformer`, `HashingVectorizer` and `FeatureHasher`. |
| [Linear models and naive Bayes](format/linear.md) | Linear regressors and classifiers, GLMs, dummy models, isotonic regression and naive Bayes. |
| [Trees](format/trees.md) | Decision trees, forests, gradient boosting and the other tree ensembles scikit-learn fits. |
| [SVMs and neural networks](format/svm-mlp.md) | libsvm's kernel SVMs and the multi-layer perceptrons. |
| [XGBoost, LightGBM and CatBoost](format/boosters.md) | Models from the boosting libraries, read from each library's own model. |
| [Nearest neighbours](format/neighbors.md) | The neighbour models and `NearestNeighbors`, and the nearest centroid. |
| [Ensembles](format/ensembles.md) | Steps that hold whole pipelines: voting, stacking, one-vs-rest and one-vs-one, calibration, bagging, AdaBoost, multi-output wrappers and chains, `TransformedTargetRegressor`. |
| [Clustering and probabilistic models](format/probabilistic.md) | Clustering, mixtures, the other probabilistic models, and Gaussian processes. |

## Parity

Outputs match scikit-learn when, for every value,
`|expected - actual| <= 1e-9 * max(|expected|, |actual|) + 1e-12 * scale`,
where `scale` is the size of the terms the final estimator sums for that row
(for a linear model, the largest over outputs of `|intercept| + sum |coef * x|`;
for a boosting model, of `|init| + sum |leaf term|` over the leaves the row
reaches; for a forest regressor, `sum |leaf|`; for naive Bayes, the largest
over classes of the summed `jll` terms) and 1 for transforms and
probabilities averaged from trees. Labels must match exactly, except where the decisions
of the two classes are equal within that tolerance. Where an inexact
transformer has a step after it, `scale` is multiplied by the largest of
that transformer's own scale over its largest output for the row (at least
1): its rounding is that much larger, relative to its output, where its
terms cancel (`Nystroem` with a nearly singular kernel matrix), and the
steps after it read it. A row whose answer
scikit-learn's own rounding decides (a nearest-neighbours tie; see
[Nearest neighbours](format/neighbors.md#nearest-neighbours)) isn't compared. `selfTest()`, the C++
tests and the parity fixtures (`test/fixtures`) all use this rule.

Transforms are also **exact**: bit-identical to scikit-learn, which the
parity fixtures check. The exception is a step whose scikit-learn
arithmetic has no fixed order: `Normalizer` with `"l1"` (numpy sums the row
pairwise or in column order, depending on how the array is laid out in
memory) or `"l2"` (numpy's `einsum`, whose SIMD order depends on the CPU),
`PowerTransformer` (`log1p`, `expm1` and `log` differ in their last bits
between maths libraries), `TfidfTransformer` and `TfidfVectorizer` with
`norm="l2"` or `sublinear_tf`, and `HashingVectorizer` with `norm="l2"`
(the compiled sum of squares may use fused multiply-adds; `log`, as
above), and `PCA`, `IncrementalPCA`, `TruncatedSVD`, the
[projections](format/decomposition.md#projections) and the [kernel maps and approximations](format/decomposition.md#kernel-maps-and-approximations)
(but `FeatureAgglomeration`) (scikit-learn multiplies through BLAS, whose summation order depends on the
library and CPU), and the [neighbour graphs and manifold embeddings](format/decomposition.md#neighbour-graphs-and-manifold-embeddings).
Those match within the tolerance above, as does any
pipeline that contains one. For the projections, `scale` is the size of the
terms behind the output, `sum |x * components[i]|` plus `|offset[i]|`,
divided by `scale[i]` when whitening.

The [solver-based transforms](format/decomposition.md#solver-based-transforms) (0.18) match
within the **solver tolerance**: `scale` is `1e6` times the row's largest
output, so a value may differ by `1e-6` of it. The runtime repeats
scikit-learn's iterations, so the outputs usually agree much more closely
(the fixtures agree within `1e-10`); the margin is for a BLAS whose
rounding carries further through the iterations. The answer is
scikit-learn's for the row alone (see the section for `NMF`).

A model with a step fitted on **float32** data (0.22) is held to float32's
precision: `1e-5` in place of both `1e-9` and `1e-12`. scikit-learn keeps
such a step's parameters (`coef_`, `cluster_centers_`, `components_`,
`coefs_`, `means_`) in float32 and scores float32 rows in float32; the file
holds the same values, exact as float64, and the runtime computes in
float64, so the two differ by float32's rounding. The step says so with
`"fit_dtype": "float32"` (any step, nested ones too; `"float64"` or no field
otherwise), and the sample's outputs are scikit-learn's for its rows as
float32. A log-probability is held to its probability's tolerance (`scale`
divided by the probability): scikit-learn forms a small probability as
`1 - p` in float32, and its log magnifies that rounding.

On a text vectorizer, `DictVectorizer` or `FeatureHasher` (0.22),
`"fit_dtype": "float32"` is `dtype=np.float32`: scikit-learn stores its
output in float32, and so does the runtime, rounding where scikit-learn's
float32 matrix does (the [text page](format/text.md#text-vectorizers) says where), so these transforms
stay exact (but for `sublinear_tf`'s float32 log and l2 norms, as in
float64). The exporter refuses another float dtype (float16) as
`unmatchable`.

A pipeline of transformers is exported with `transform` (and `inverse_transform` and `apply`
where the runtime derives them), plus from 0.22 a last `PCA`'s or `FactorAnalysis`'s
`score_samples` and `score`, which the runtime derives from the step's `score_samples` field.
Every other transform listed on this page is exact.

## Compatibility

The format changes only in ways that keep two promises: a file any released exporter wrote
loads in every later runtime with the same outputs (`test/compat` holds a file from each
release), and a runtime never computes something else from a file than its exporter meant.

**What a reader does**

- It reads every `schema_version` up to its own (`schemaVersion` on `globalThis.__learnkit`)
  and refuses a newer one.
- It ignores fields it doesn't know.
- It refuses, by name, what it doesn't know where a name decides the arithmetic: a step
  `type`, a method in `output.methods`, an `output.task`, a feature `type`, and a value of a
  step's named option (a metric, kernel, loss, objective, link or activation).

**How the format grows**

- A new step kind, a new method, or a new value of a named option needs no new version: an
  older runtime refuses the file and names what it lacks.
- A new optional field an older runtime may ignore, because what it then computes is still
  right, needs no new version: `metadata`, a feature's `categories`, a step's `score_samples`
  (it adds a method; the others are unchanged).
- A new optional field an older runtime must not ignore, because it changes what the model
  computes, raises `schema_version`, and only for the files that carry it: the exporter writes
  the lowest version a file needs, so every other file still loads in older runtimes.
- A field's meaning never changes, a field a released exporter wrote is never dropped from
  what a runtime reads, and no field becomes required. A change that needs one of these is a
  new major version of the format.
- Methods the runtime derives ([above](#methods-the-runtime-adds)) are never listed in a file.
- A binary file's `LKB1` changes only with the container's layout; its header follows these
  rules.

**The versions so far**

- Version 2 adds [packed arrays](#packed-arrays) (react-native-learnkit 0.8).
  The exporter writes 2 only for a file that has one, so other files still
  load in 0.7 and earlier.
- Version 3 adds classifiers with several outputs (`output.classes` a list
  per output; react-native-learnkit 0.15). The exporter writes 3 only for
  such a file.
- Version 4 adds a `ColumnTransformer` transformer's `weight`
  (react-native-learnkit 0.16): an older runtime would ignore the field and
  give unweighted outputs. The exporter writes 4 only for such a file.
- Version 5 adds a text vectorizer's `analyzer`, `"char"` or `"char_wb"`, and
  its `strip_accents`, a CatBoost classifier's `probability_threshold`, a
  step's `fit_dtype`, boolean classes, a `DummyClassifier`'s `decision`, a
  `BaggingRegressor`'s `targets`, a `RadiusNeighborsClassifier`'s
  `outlier_zeros`, Minkowski's weights `w`, XGBoost's `missing` and a
  `TransformedTargetRegressor`'s `transformer` (react-native-learnkit 0.22):
  an older runtime would ignore the fields, split the text into words, keep
  its accents, predict at 0.5, hold a float32 model's sample to float64's
  tolerance, read booleans as numbers, run the rest with the wrong widths or
  methods, leave the distances unweighted, read XGBoost's missing value as
  a number, and refuse a target transformer's file for lacking `inverse`. (0.22's new metrics and
  kernels need no new version: an older runtime refuses them by name.) The exporter
  writes 5 only for such a file.
- Version 6 adds an XGBoost model's `sorted_quantiles` (react-native-learnkit 0.23): a model
  from XGBoost before 3.4, which predicts several quantiles as the trees give them. An older
  runtime would ignore the field and put them in order, as XGBoost does from 3.4. The exporter
  writes 6 only for such a file.

To change the version, update `kSchemaVersion` in `cpp/Model.h`, `SCHEMA_VERSION` in
`python/learnkit_export/_format.py`, and this page.
