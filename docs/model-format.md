---
title: Model file format
group: Reference
---

# Model file format (`.lk.json`, schema version 2)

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
| `schema_version` | integer | yes | Version of this spec: 1, 2 for a file with [packed arrays](#packed-arrays), 3 for a classifier with several outputs, or 4 for a `ColumnTransformer` with weights. The runtime refuses a file newer than it reads |
| `exporter_version` | string | yes | `learnkit-export` version that wrote the file |
| `sklearn_version` | string | yes | scikit-learn version the model was fitted with |
| `metadata` | object | no | The app's own fields, written at export and read as `model.metadata`. Any JSON object; the runtime only checks that it is one |
| `input.features` | array | yes | One entry per input column, in order: `name` (unique, from `feature_names_in_`, or `x0`, `x1`, ... for array input) and `type`: `"number"` (a number or `null`), `"category"` (a string or `null`), `"text"` (a string, read by a text vectorizer) or, from 0.20, `"hashed"` (an object or array, read by a `FeatureHasher`). The first step that reads a column decides its type ([Categories](#categories), [Text](#text), [Hashed features](#hashed-features)). A pipeline fitted on a list of strings, with a vectorizer first, has one text feature named by the exporter's `text_feature` (`"text"` by default); one with a `FeatureHasher` first has one hashed feature named by `hashed_feature` (`"features"` by default). A category feature may list `categories`: the strings its encoder was fitted with (`categories_`, through any steps before the encoder), for apps to offer; the runtime doesn't read them. A feature may be `optional` (`true`): a row may leave it out, which reads as 0 for a number and as a string the model doesn't know for a category ([Dicts](#dicts)). Columns a leading `ColumnTransformer` drops are left out, and its column indices count only the columns kept |
| `steps` | array | yes | Pipeline steps in order, at least one: any number of transformers, then at most one final estimator. Each is `{ "type": <sklearn class name>, ...fitted parameters }` ([Steps](#steps)). A nested `Pipeline` is flattened |
| `output.task` | string | yes | `classification`, `regression`, `anomaly_detection`, `transform`, `clustering`, `neighbors` (0.11), `density` (0.19) or `covariance` (0.19). It must agree with the final step: a classifier, a regressor, an anomaly detector (`IsolationForest`), a clusterer (`KMeans`, `GaussianMixture`), `NearestNeighbors`, `KernelDensity`, a covariance estimator (`EmpiricalCovariance`), or none (`transform`) |
| `output.classes` | array | classifiers only | `classes_` of the final estimator, strings or numbers. For a classifier with several outputs (`schema_version` 3; a final `MultiOutputClassifier` or `ClassifierChain` step, or a multilabel `OneVsRestClassifier`, `MLPClassifier` or (from 0.16) `RidgeClassifier`, each label `[0, 1]`), a list per output: `[["no", "yes"], [1, 2, 3]]`. `predict` then gives a label per output, and the sample's `predict` an array per row; `predict_proba` gives each output's probabilities one after another (a `ClassifierChain` and a multilabel model, as scikit-learn does, give each output's positive-class probability) |
| `output.names` | array | no | Each output's name, strings or numbers, for a model with several outputs: one per `output.classes` list or per target. The exporter writes it for a multilabel model fitted on a `MultiLabelBinarizer`'s (or a multiclass `LabelBinarizer`'s) columns: their `classes_` |
| `output.targets` | number | no | Values `predict` gives per row, 1 when absent. More than 1 only for regression, and it must match the final step (a `MultiOutputRegressor` with that many estimators). A classifier with several outputs has no `targets`: its outputs are `output.classes`' lists |
| `output.methods` | array | yes | Methods the model supports: any of `predict`, `predict_proba`, `decision_function`, `transform`, `score_samples`, `apply`, `kneighbors` (0.11; written only for `NearestNeighbors`, whose only method it is), and `mahalanobis` (0.19; the covariance estimators and `EllipticEnvelope`). The runtime refuses a file that lists a method it can't compute for the model. A file doesn't list `predict_log_proba`, `inverse_transform`, `decision_path`, or `kneighbors` for any model but `NearestNeighbors`: the runtime offers them where scikit-learn has them ([Methods the runtime adds](#methods-the-runtime-adds)) |
| `sample` | object | no | Parity sample: `inputs` (rows keyed by feature name, every feature present, `null` for missing) and `outputs` (one array per method, one entry per input row, shaped as scikit-learn returns them; an entry may be nested, as `GradientBoosting*.apply`'s stages × trees, and is read in row-major order). `selfTest()` runs it |

## Methods the runtime adds

Some of scikit-learn's methods are computed from what a file already holds, so files don't list them and their outputs aren't in a sample: a runtime that predates them refuses a file naming a method it doesn't know. Any file, from any exporter version, gets them in a runtime that has them.

| Method | Where | How |
|---|---|---|
| `predict_log_proba` (0.11) | the file lists `predict_proba`, and the final step is `LogisticRegression`, `LogisticRegressionCV`, `DummyClassifier`, `SGDClassifier`, `DecisionTreeClassifier`, `ExtraTreeClassifier`, `RandomForestClassifier`, `ExtraTreesClassifier`, `GradientBoostingClassifier`, `MLPClassifier`, `SVC` or `NuSVC` | `log(predict_proba)` per value, as scikit-learn's `np.log(self.predict_proba(X))` (`log(0)` is `-inf`) |
| `predict_log_proba` (0.11) | the final step is `GaussianNB`, `MultinomialNB`, `BernoulliNB` or `ComplementNB` | `jll - logsumexp(jll)`, scikit-learn's own formula, from the joint log likelihood `predict_proba` uses |
| `predict_log_proba` (0.13) | the final step is `FixedThresholdClassifier` or `TunedThresholdClassifierCV` whose estimator's final step is in one of the rows above | its estimator's `predict_log_proba` |
| `predict_log_proba` (0.14) | the file lists `predict_proba`, and the final step is `AdaBoostClassifier` | `log(predict_proba)`, as above |
| `predict_log_proba` (0.14) | the final step is `CategoricalNB`, `NearestCentroid` (Euclidean) or `BaggingClassifier` | `CategoricalNB`: as the other naive Bayes models. `NearestCentroid`: scikit-learn's log-softmax of the scores (`s - max(s)`, then minus `log(sum(exp(...)))`). `BaggingClassifier`: see [Ensembles](#ensembles) |
| `predict_log_proba` (0.17) | the final step is `LinearDiscriminantAnalysis` | `log(predict_proba)`, a probability of 0 raised to the smallest normal number first, as scikit-learn does |
| `predict_joint_log_proba` (0.14) | the final step is `GaussianNB`, `MultinomialNB`, `BernoulliNB`, `ComplementNB` or `CategoricalNB`, after any other steps (scikit-learn's `Pipeline` doesn't pass it on; the runtime does) | the joint log likelihood `jll` of [Naive Bayes](#naive-bayes), one value per class |
| `predict_std` (0.19) | the final step is `GaussianProcessRegressor`, or a `BayesianRidge` or `ARDRegression` whose step has `std`, after any other steps | `predict(X, return_std=True)`'s standard deviation, `targets` values per row: [Gaussian processes](#gaussian-processes), and for the linear models `sqrt((xs @ sigma * xs).sum() + 1 / alpha)` over `std.columns`, `xs` the row less `std.center` |
| `predict_cov` (0.19) | the final step is `GaussianProcessRegressor`, after any other steps | `predict(X, return_cov=True)`'s covariance between every pair of a call's rows (rows × rows × targets), so it depends on all the rows passed together. A sample's expected output gives row `i`'s covariance with each row, `j * targets + t` |
| `inverse_transform` (0.11) | a pipeline of transformers, each with an inverse (below), whose `transform` writes numbers only | each step's inverse, last step first, as scikit-learn's `Pipeline.inverse_transform` runs them |
| `kneighbors` (0.11) | the final step is `KNeighborsClassifier`, `KNeighborsRegressor` or `LocalOutlierFactor`, after any other steps | the `n_neighbors` nearest stored points, as [Nearest neighbours](#nearest-neighbours) finds them |
| `radius_neighbors` (0.11) | the final step is `RadiusNeighborsClassifier`, `RadiusNeighborsRegressor` or `NearestNeighbors`, after any other steps | every stored point within `radius`, as [Nearest neighbours](#nearest-neighbours) finds them |
| `staged_predict`, `staged_predict_proba`, `staged_decision_function` (0.11) | the final step is `GradientBoostingClassifier` or `HistGradientBoostingClassifier` (all three), or `GradientBoostingRegressor` or `HistGradientBoostingRegressor` (`staged_predict`), after any other steps | `predict`, `predict_proba` or `decision_function` after each stage, as [Boosting](#trees) adds the stages |
| `staged_predict`, `staged_predict_proba`, `staged_decision_function` (0.14) | the final step is `AdaBoostClassifier` (all three) or `AdaBoostRegressor` (`staged_predict`), after any other steps | the method's values after each member, as [Ensembles](#ensembles) describes |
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
| `FastICA`, `GaussianRandomProjection`, `SparseRandomProjection` | the projection's `inverse` maps, then `* scale` and `+ mean` where present ([Projections](#projections)). Within the parity tolerance |
| `KernelPCA` | with `fit_inverse_transform=True` only: its `inverse` kernel map ([Kernel maps](#kernel-maps-and-approximations)). Within the parity tolerance |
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
  `"-inf"` ([Trees](#trees)).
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
strings, keys that aren't strings, and list values (one string per key).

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

Each step lists its fitted parameters below, with the formula the runtime
applies to a row `x`. Arrays marked *per column* hold one value per column the
step receives; the runtime checks their lengths. The formulas repeat
the scikit-learn operations in the same order, so transformer outputs are
bit-identical to scikit-learn, except where scikit-learn's own order depends
on the machine (see [Parity](#parity)).

### Transformers

| `type` | Parameters | Transform |
| --- | --- | --- |
| `StandardScaler` | `mean` (per column, or `null` when `with_mean=False`), `scale` (per column, or `null` when `with_std=False`) | `x = x - mean`, then `x = x / scale`. A sparse row (from a text vectorizer, or a `DictVectorizer` with `sparse`; `with_mean=False`) has its values multiplied by `1 / scale` instead, as scikit-learn does for a sparse matrix; so do `MaxAbsScaler`'s and `RobustScaler`'s (`with_centering=False`) |
| `MinMaxScaler` | `scale`, `min` (per column), `clip` (`[low, high]` = `feature_range` when `clip=True`, else `null`) | `x = x * scale`, then `x = x + min`, then clipped to `[low, high]` |
| `MaxAbsScaler` | `scale` (per column), `clip` (boolean; scikit-learn 1.9 and later) | `x = x / scale`, then clipped to `[-1, 1]` when `clip` |
| `RobustScaler` | `center` (per column, or `null` when `with_centering=False`), `scale` (per column, or `null` when `with_scaling=False`) | `x = x - center`, then `x = x / scale` |
| `IterativeImputer` | `missing_values` (a number, or `null` for NaN), `initial` (the `initial_imputer_`, a `SimpleImputer` step object), `empty` (the columns with no value in training), `keep_empty_features`, `min_value`, `max_value` (per working column, `null` for no bound), `sequence` (`imputation_sequence_`, every round in order: `{ "feature", "neighbors", "steps" }`, the working column it imputes, the working columns its estimator reads and the estimator's pipeline), `indicator` (as `SimpleImputer`'s, over all the input columns) | The working columns are the input columns not `empty` (all of them with `keep_empty_features`, where an empty column keeps its initial value). The initial imputation first; then for each `sequence` entry in order, where the row's `feature` was missing it becomes the estimator's `predict` of the `neighbors` columns, clipped to `min_value` and `max_value`. Then the indicator columns. scikit-learn skips the estimators when every working value of a whole call is missing; the runtime does that for a row whose working values are all missing, so a row's answer doesn't depend on its batch. Within the parity tolerance (the estimators') |
| `KNNImputer` | `missing_values` (a number, or `null` for NaN), `n_neighbors` (at most the stored rows: the exporter writes that many when scikit-learn was asked for more, which takes them all), `weights` (`"uniform"` or `"distance"`), `fit_X` (the stored rows, `null` where missing), `means` (per column, its mean over the stored rows that have it; `null` for a column with none), `keep_empty_features`, `indicator` (as `SimpleImputer`'s) | For each missing value: the stored rows that have that column, by scikit-learn's `nan_euclidean` distance, `sqrt(n_features / present * sum of (x - y)^2)` over the columns both rows have (none: no distance). The value is the mean of the `n_neighbors` nearest rows' values, weighted by `1 / distance` with `"distance"` (a row at distance 0 takes all the weight); rows with no distance, taken only when fewer than `n_neighbors` have one, weigh 0. A row with no distance to any of them gets the column's `means` value. Columns no stored row has are dropped, or 0 with `keep_empty_features`; then the indicator columns. scikit-learn finds the distances through BLAS and takes the nearest in an order of its own, so values match within the parity tolerance, and a row with donors tied at the cut-off, or (`"distance"`) one nearly on a stored row, isn't compared |
| `DictVectorizer` | `separator`, `columns` (per output column, in `vocabulary_` order: `{"feature": input column, "value": null or a string}`), `sparse` (optional, from 0.19: scikit-learn gives a sparse matrix, its default, which a scaler after it treats as one; see `StandardScaler`) | A `null` value's column is that feature's number (0 where the row leaves it out, NaN for null); a string's column is 1 where the feature holds that string, else 0. Output names are `feature_names_` (`key`, or `key`, `separator`, value). Float64 only (`dtype`). Bit-identical. No `inverse_transform` (scikit-learn's gives dicts of output columns) |
| `MissingIndicator` | `missing_values` (a number, or `null` for NaN), `features` (column indices, `features_`), `error_on_new` (boolean: `features="missing-only"` with `error_on_new=True`) | One column per `features` entry: 1 where that input column is missing, else 0. With `error_on_new`, a missing value in a column not listed is an error. Numeric columns only. Bit-identical |
| `SimpleImputer` | `missing_values` (a number, or `null` for NaN), `statistics` (per column), `keep_empty_features` (boolean), `indicator` (column indices from `indicator_.features_` when `add_indicator=True`, else `null`) | A missing value becomes its column's statistic. Columns whose statistic is `null` are dropped unless `keep_empty_features`. Then one column per `indicator` entry is appended: 1 where that input column was missing, else 0 |

### Row-wise transformers and feature selectors

| `type` | Parameters | Transform |
| --- | --- | --- |
| `Binarizer` | `threshold` | `x = 1` where `x > threshold`, else `0` |
| `Normalizer` | `norm` (`"l1"`, `"l2"` or `"max"`) | Per row, `n` = the sum of `abs(x)` (in numpy's pairwise order), the square root of the sum of `x * x`, or the largest `abs(x)`; `n = 1` when `n < 10 * DBL_EPSILON`; then `x = x / n` |
| `KBinsDiscretizer` | `bin_edges` (per column: `bin_edges_[j]`, at least two, increasing), `encode` (`"ordinal"`, or `"onehot"` for `"onehot"` and `"onehot-dense"`), `float32` (`dtype=np.float32`) | `bin` = the number of inner edges (`bin_edges[j][1:-1]`) at or below `x`, as `np.searchsorted(..., side="right")`; `x` is rounded to float32 first when `float32`. `"ordinal"` writes `bin`; `"onehot"` writes `len(bin_edges[j]) - 1` columns with a 1 at `bin` |
| `PolynomialFeatures` | `terms` (scikit-learn's full output, column by column: `[-1, -1]` the bias, `[-1, j]` input column `j`, `[k, j]` term `k` (an earlier one) times input column `j`), `output` (the terms written, in order) | Each term in order, as scikit-learn builds it from lower-degree products; then the `output` terms |
| `SplineTransformer` | `degree`, `n_splines` (per column), `extrapolation` (`"error"`, `"constant"`, `"linear"`, `"continue"` or `"periodic"`), `include_bias`, `handle_missing` (`"error"` or `"zeros"`), `splines` (per column: `knots`, `coef` (`n_splines` per row, a row per knot past `degree + 1`), `flat` (a single unique knot: all zeros); for `"constant"` and `"linear"` also `lo`, `hi` (the knots the values range over), `f_min`, `f_max` (scipy's values at those knots), and for `"linear"` `fp_min`, `fp_max` (the slopes there) and `extend`) | Each column's B-spline values at `x`, as scipy's `BSpline`: the last knot interval `l` from `degree` to `n - 1` with `knots[l] <= x`, de Boor's recursion (`_deBoor_D`), then `sum over a of coef[l + a - degree][i] * B[a]`. `"periodic"` first maps `x` to `knots[degree] + (x - knots[degree]) mod period` (numpy's remainder); `"continue"` evaluates past the knots; `"error"` refuses a value past them. `"constant"` and `"linear"` evaluate between `knots[lo]` and `knots[hi]`; below, `"constant"` gives the first `degree` columns `f_min`'s values and above, the last `degree` `f_max`'s; `"linear"` gives the first `extend` columns `f_min + (x - knots[lo]) * fp_min` below and the last `extend` `f_max + (x - knots[hi]) * fp_max` above; the other columns 0. (scikit-learn's `transform` raises `degree` by one for `"linear"` when it is at most 1, and keeps the raised value for the next columns: `lo`, `hi` and `extend` repeat that.) NaN gives zeros (`"zeros"`). Without `include_bias`, each column's last spline is left out. scipy's recursion fuses a multiply-add on some machines (arm64) and not on others, so the values match within the parity tolerance |
| `QuantileTransformer` | `output_distribution` (`"uniform"` or `"normal"`), `references` (`references_`: rising from 0 to 1), `quantiles` (`quantiles_` per column, as many as `references`, rising) | As scikit-learn's `_transform_col`: `0.5 * (interp(x, quantiles, references) - interp(-x, -reversed(quantiles), -reversed(references)))`, with numpy's `interp`; then 1 where `x` equals the last quantile (`"normal"`: `x + 1e-7` above it) and 0 where it equals the first (`"normal"`: `x - 1e-7` below it). For `"normal"`, then scipy's `norm.ppf` (cephes' `ndtri`), clipped to `ndtri(1e-7 - DBL_EPSILON)` and `ndtri(1 - (1e-7 - DBL_EPSILON))`. NaN passes through. numpy and scipy fuse multiply-adds on some machines (arm64) and not on others, so scikit-learn's own last bit depends on the machine; the runtime doesn't fuse, and matches within the parity tolerance |
| `FunctionTransformer` | `func`, `inverse_func`: each `null` (the identity) or the name of an element-wise numpy function: `exp`, `expm1`, `exp2`, `log`, `log1p`, `log2`, `log10`, `sqrt`, `cbrt`, `square`, `abs`, `negative`, `sign`, `floor`, `ceil`, `trunc`, `rint`, `sinh`, `cosh`, `tanh`, `sin`, `cos`, `tan`, `arcsinh`, `arctan` | `func` on each value. NaN and infinities pass to it, as numpy's do. Bit-identical for `square`, `sqrt`, `abs`, `negative`, `sign`, `floor`, `ceil`, `trunc`, `rint`; the others go through the C maths library, whose last bit can differ from numpy's, so they match within the parity tolerance |
| `PowerTransformer` | `method` (`"yeo-johnson"` or `"box-cox"`), `lambdas` (per column), `mean`, `scale` (per column, the internal `StandardScaler`'s, or both `null` when `standardize=False`) | Yeo-Johnson as scipy writes it: for `x >= 0`, `log1p(x)` when `abs(l) < DBL_EPSILON`, else `expm1(l * log1p(x)) / l`; for `x < 0`, `-expm1((2 - l) * log1p(-x)) / (2 - l)`, or `-log1p(-x)` when `abs(l - 2) <= DBL_EPSILON`. Box-Cox: `log(x)` when `abs(l) < 1e-19`, else `expm1(l * log(x)) / l`. Then `x = x - mean`, `x = x / scale` |
| `PCA`, `IncrementalPCA` | `components` (`components_`: one row per output column, one value per input column), `offset` (`mean_ @ components_.T`, as scikit-learn subtracts it), `scale` (`sqrt(explained_variance_)`, at least `DBL_EPSILON`, when `whiten=True`; else `null`); for `inverse_transform` (0.11, optional: older files have no `inverse_transform`), `mean` (`mean_`) and `inverse_scale` (`sqrt(explained_variance_)` when `whiten=True`, else `null`) | `y[i] = sum(x * components[i])`, then `y[i] = y[i] - offset[i]`, then `y[i] = y[i] / scale[i]` when `scale` |
| `TruncatedSVD` | `components` | `y[i] = sum(x * components[i])` |
| `FastICA`, `FactorAnalysis`, `GaussianRandomProjection`, `SparseRandomProjection`, `NeighborhoodComponentsAnalysis`, `PLSSVD` (0.17) | a [projection](#projections) | as below |
| `VarianceThreshold`, `SelectKBest`, `SelectPercentile`, `SelectFpr`, `SelectFdr`, `SelectFwe`, `GenericUnivariateSelect`, `SelectFromModel`, `RFE`, `RFECV`, `SequentialFeatureSelector` | `support` (the input columns kept, as `get_support(indices=True)` gives them: increasing, at least one), `allow_nan` (the selector's `allow_nan` tag) | The kept columns, in order. NaN and infinities pass through when `allow_nan`, and are refused otherwise, as in scikit-learn |

### Projections

From 0.17, steps that multiply by fitted matrices share these fields:

- `mean`: `null`, or one number per input column, subtracted first;
- `scale`: `null`, or one non-zero number per input column, divided by next;
- `maps`: one or more (at most 8) products applied in turn, each
  `{"weights": [...], "offset": null | [...]}` with one row of weights per
  output (as many values as the previous map's outputs, or the input's
  columns for the first): `y[i] = sum over j of x[j] * weights[i][j]`,
  summed in order, then `+ offset[i]`;
- `inverse` (optional): `{"maps": [...]}` from the output back to the input's
  width, after which the runtime multiplies by `scale` and adds `mean`
  (`inverse_transform`);
- `activation` (optional): `null`, or `"logistic"` for scipy's `expit`
  (`1 / (1 + exp(-y))`) on each output after the maps.

Output columns are named as scikit-learn's: the class name in lower case
and the index (`fastica0`, ...). scikit-learn computes the products through
BLAS, so they match within the [parity tolerance](#parity), whose scale is
the size of the terms behind the output: `(abs(x) + abs(mean)) / abs(scale)`
per input column, carried through each map as `sum of size[j] * abs(weights[i][j])`
plus `abs(offset[i])`. They refuse NaN and infinities, as scikit-learn does.

| `type` | `mean` | `scale` | `maps` | `inverse` |
| --- | --- | --- | --- | --- |
| `FastICA` | `mean_` when whitened, else `null` | `null` | `components_` | `mixing_` |
| `FactorAnalysis` | `mean_` | `null` | `components_ / noise_variance_`, then `cov_z.T` as `transform` computes it (`inv(I + Wpsi @ components_.T)`) | none |
| `GaussianRandomProjection`, `SparseRandomProjection` | `null` | `null` | `components_` (written out in full) | `inverse_components_`, or the pseudo-inverse scikit-learn computes when it wasn't kept |
| `NeighborhoodComponentsAnalysis` | `null` | `null` | `components_` | none |
| `PLSSVD` | `_x_mean` | `_x_std` | `x_weights_.T` | none |
| `BernoulliRBM` | `null` | `null` | `components_`, `offset` `intercept_hidden_`; `activation` `"logistic"` | none |
| `SparsePCA`, `MiniBatchSparsePCA` (0.18) | `mean_` | `null` | `(C C^T + ridge_alpha I)^-1 C` with `C` = `components_`: the ridge regression `transform` solves for every row, computed once | `components_.T` |

### Kernel maps and approximations

From 0.17. All but `FeatureAgglomeration` match within the
[parity tolerance](#parity) and refuse NaN and infinities.

| `type` | Parameters | Transform |
| --- | --- | --- |
| `KernelPCA`, `Nystroem` | `kernel` (`"linear"`, `"poly"`, `"rbf"`, `"sigmoid"`, `"cosine"` or `"laplacian"`), `gamma`, `degree`, `coef0` (resolved: `KernelPCA`'s `gamma_`; for `Nystroem`, scikit-learn's defaults `1 / n_features`, 3 and 1 where they are `None`), `points` (`X_fit_` or `components_`, at most 2^20 rows), `center` (`KernelPCA`: `{"fit_rows": K_fit_rows_, "fit_all": K_fit_all_}`; else absent), `maps` (as a [projection](#projections)'s, from the kernel values: `KernelPCA` `eigenvectors_ / sqrt(eigenvalues_)` transposed (0 where an eigenvalue is 0), `Nystroem` `normalization_`), `inverse` (`KernelPCA` with `fit_inverse_transform`: the same kernel fields with `points` `X_transformed_fit_` and `maps` `dual_coef_.T`; else `null`) | `K[i]` = the kernel of `x` and `points[i]`, as scikit-learn's `pairwise_kernels`: `"linear"` `x . p`; `"poly"` `(x . p * gamma + coef0) ** degree`; `"rbf"` `exp(max(-2 x . p + sum(x^2) + sum(p^2), 0) * -gamma)`; `"sigmoid"` `tanh(x . p * gamma + coef0)`; `"cosine"` the dot product of `x` and `p` each divided by its norm (a norm under `10 * DBL_EPSILON` counts as 1); `"laplacian"` `exp(-gamma * sum(abs(x - p)))`. With `center`, `K[i] = K[i] - fit_rows[i] - mean(K) + fit_all`. Then the maps |
| `RBFSampler`, `SkewedChi2Sampler` | `weights` (`random_weights_.T`: a row per output), `offset` (`random_offset_`), `factor` (`(2 / n_components) ** 0.5`, or `sqrt(2) / sqrt(n_components)`), `skewedness` (`SkewedChi2Sampler`; else `null`) | `cos(sum(x * weights[i]) + offset[i]) * factor`; with `skewedness`, each `x` is first `log(x + skewedness)`, and a value at or below `-skewedness` is an error |
| `AdditiveChi2Sampler` | `sample_steps`, `sample_interval` (resolved: 0.8, 0.5, 0.4 for 1, 2, 3 steps when `None`) | Per column, `sqrt(x * interval)`, then for each `j` from 1 to `sample_steps - 1`, `factor * cos(j * interval * log(x))` and `factor * sin(...)`, with `factor = sqrt(2 * x * interval / cosh(pi * j * interval))`; all 0 where `x` is 0. Columns in `np.hstack`'s order: the first values of every column, then each `j`'s cosines, then its sines. A negative value is an error |
| `PolynomialCountSketch` | `gamma`, `coef0`, `n_components`, `index_hash`, `bit_hash` (`indexHash_`, `bitHash_`: a row per degree, a value per column, plus one for the `sqrt(coef0)` column when `coef0` isn't 0) | `x * sqrt(gamma)` (and `sqrt(coef0)`) sketched per degree (column `j` adds `bit_hash[d][j] * x[j]` at `index_hash[d][j]`), then the circular convolution of the degree sketches, which scikit-learn computes with FFTs; the tolerance scale is the product of the sketches' sums of absolute values. A column no sum of hashed indices reaches is 0 for every input, where scikit-learn's FFT leaves rounding noise of about `1e-16`; the exporter refuses a pipeline whose later steps turn that noise into different outputs for the sample (a scaler fitted on it, a tree that splits on it) |
| `FeatureAgglomeration` | `labels` (each input column's cluster, numbered from 0, every cluster used), `pooling` (`"mean"`, `"max"`, `"min"` or `"median"`) | Each cluster's columns pooled: `"mean"` sums them in column order (as `np.bincount`) and divides by their count; `"median"` is the middle value, or the mean of the middle two. Exact |

### Neighbour graphs and manifold embeddings

From 0.18. These steps start from a search over the training points, with
the fields of the [nearest neighbours](#nearest-neighbours) (`points`,
`metric`, `p`) and `n_neighbors`, or, when it is `null`, `radius`. A row
whose neighbours scikit-learn's rounding decides (a tie at the cut-off, a
point on the radius, or, for the Euclidean and cosine distances, a training
point so near that the error in its distance shows) isn't compared. They
refuse NaN and infinities, and match within the [parity tolerance](#parity).

| `type` | Parameters | Transform |
| --- | --- | --- |
| `KNeighborsTransformer`, `RadiusNeighborsTransformer` | the search (`KNeighborsTransformer`'s `n_neighbors`, plus one in `"distance"` mode as its `transform` asks), `mode` (`"distance"` or `"connectivity"`) | `kneighbors_graph` or `radius_neighbors_graph` written out: a column per training point (`kneighborstransformer0`, ...), the distance (or 1) at each neighbour and 0 elsewhere. At most 2^20 points |
| `Isomap` | the search (`nbrs_`, with `n_neighbors` or `radius`), `geodesic` (`dist_matrix_`: a row per point), `center` and `maps` (its `kernel_pca_`'s, as `KernelPCA`'s with a precomputed kernel) | `G[j]` = the smallest `geodesic[i][j] + d_i` over the row's neighbours `i` at distance `d_i`, then `G = G * G * -0.5`, centred and mapped as a [kernel map](#kernel-maps-and-approximations). A row with no neighbour within the radius is an error |
| `LocallyLinearEmbedding` | the search (`nbrs_`, with the step's `n_neighbors`), `reg`, `embedding` (`embedding_`: a row per point) | scikit-learn's `barycenter_weights`: `C` = each neighbour less `x`, `G = C C^T`, `reg * trace(G)` (or `reg` when the trace is 0) added to its diagonal, `G w = 1` solved by Cholesky, `w = w / sum(w)`; then `sum of w_i * embedding[i]` over the neighbours. Every `method` embeds new rows this way |

### Solver-based transforms

From 0.18. `transform` runs an iterative or greedy solver on each row, as
scikit-learn's does: the same start, updates, iteration limit and stopping
rule. scikit-learn runs `NMF`'s and `MiniBatchNMF`'s on the whole batch
(the start and the stopping test take every row of a call), so its answer
for a row can change slightly with the rows beside it; the runtime gives the
answer for the row alone, which is scikit-learn's for a call with that one
row. The others are per row in scikit-learn too. Outputs match within the
solver tolerance ([Parity](#parity)). A row whose stopping test lands within
`1e-6` of its threshold, or whose solver picks between two candidates
(atoms, variables) within `1e-9` of each other, isn't compared: scikit-learn's
rounding may take the other branch. Output columns are the class name in
lower case and the index.

| `type` | Parameters | Transform |
| --- | --- | --- |
| `NMF`, `MiniBatchNMF` | `components` (`H`: a row per output, no negative values), `solver` (`NMF`: `"cd"` or `"mu"`), `beta_loss` (as a number: 2 frobenius, 1 Kullback-Leibler, 0 Itakura-Saito; 2 with `"cd"`), `tol`, `max_iter` (`MiniBatchNMF`: its `transform_max_iter`, else `max_iter`), `l1_reg`, `l2_reg` (the W terms of `_compute_regularization`: `n_features * alpha_W * l1_ratio` and `n_features * alpha_W * (1 - l1_ratio)`), `permutations` (`"cd"` with `shuffle`: each iteration's order of the components, drawn from the integer `random_state`) | `W` for the row with `H` fixed. `"cd"`: from zeros, `_update_cdnmf_fast` over the components (`HHt = H H^T + l2` on the diagonal, `XHt = x H^T - l1`), stopping when the summed projected gradient falls to `tol` of the first iteration's. `"mu"`: from `sqrt(mean(x) / k)`, `_multiplicative_update_w`; `NMF` checks the beta divergence every 10 iterations and stops when it fell by less than `tol` of where it started (and zeroes `W` below `DBL_EPSILON` for `beta_loss < 1`); `MiniBatchNMF` stops when `|W - W_before| / |W| <= tol`. `NMF` refuses negative values, and zeros for `beta_loss <= 0` |
| `SparseCoder`, `DictionaryLearning`, `MiniBatchDictionaryLearning` | `dictionary` (`dictionary` or `components_`: a row per atom), `algorithm` (`transform_algorithm`: `"threshold"`, `"omp"`, `"lars"` or `"lasso_lars"`), `alpha` (threshold, lasso LARS: `transform_alpha`, else the learner's `alpha`, else 1), `n_nonzero_coefs` (OMP, LARS: `transform_n_nonzero_coefs`, else `min(max(n_features / 10, 1), n_atoms)`, truncated), `max_iter` (lasso LARS: `transform_max_iter`), `positive` (`positive_code`; not for OMP or LARS), `split_sign` | `cov = dictionary @ x`. `"threshold"`: `sign(cov) * max(abs(cov) - alpha, 0)`, clipped at 0 when `positive`. `"omp"`: `orthogonal_mp_gram` (`_gram_omp`) on the Gram matrix `dictionary @ dictionary.T`, stopping at `n_nonzero_coefs` atoms. `"lars"`, `"lasso_lars"`: scikit-learn's `_lars_path_solver` on the Gram matrix (`Lars(n_nonzero_coefs)`, or `LassoLars(alpha / n_features)`), its Cholesky updates, `np.around(corr, 15)`, drops and `cholesky_delete` included. With `split_sign`, the code's positive part, then its negative part's absolute value. `"lasso_cd"` isn't supported: scikit-learn's coordinate descent stops early on a duality gap, by rules that change between its versions; `"lasso_lars"` finds the same lasso solution exactly |
| `LatentDirichletAllocation` | `exp_dirichlet_component` (`exp_dirichlet_component_`: a row per topic), `doc_topic_prior` (`doc_topic_prior_`), `max_doc_update_iter`, `mean_change_tol` | `_update_doc_distribution` for the row from ones (`random_init=False`): over the row's non-zero columns, `norm_phi = exp_doc_topic @ E + DBL_EPSILON`, `doc = exp_doc_topic * ((x / norm_phi) @ E.T)`, then `doc + prior` and `exp(psi(doc) - psi(sum(doc)))` with scikit-learn's own `psi` (after AS 103), until the mean change is below `mean_change_tol`; then `doc / sum(doc)`. Refuses negative values |

`Binarizer`, `Normalizer`, `KBinsDiscretizer` and `PolynomialFeatures` refuse
NaN and infinities, as scikit-learn does. `PowerTransformer` passes NaN
through and refuses infinities; Box-Cox refuses values at or below 0.

Scalers pass NaN through, as scikit-learn does. `SimpleImputer` with numeric or
string `missing_values` refuses NaN, as scikit-learn does. On a category column
(strategy `most_frequent` or `constant`), its statistic is a string, and
`missing_values` may be a string.

### Encoders

An encoder's `categories` holds one list per column: `categories_`, strings
for a category column, numbers for a number column, `null` for the missing
category. The exporter records what the scikit-learn `transform` gives for each
category and for an unknown value, so `drop`, infrequent categories
(`min_frequency`, `max_categories`) and `handle_unknown` come down to a
lookup.

| `type` | Parameters | Transform |
| --- | --- | --- |
| `OneHotEncoder` | `categories`, `widths` (output columns per input column), `columns` (per column, per category: the output column it sets to 1 within the column's block, or `null` for none, as for a dropped category), `unknown` (per column: the output column an unknown value sets, or `null` for none), `unknown_error` (`handle_unknown="error"`) | Each column becomes a block of `widths[j]` zeros; a category sets `columns[j][k]` to 1. An unknown value sets `unknown[j]`, or is an error when `unknown_error`. Every column of a block is set by some category or by `unknown[j]`, as in scikit-learn; a wider block is refused |
| `TargetEncoder` | `categories`, `encodings` (per column, per category: its values, one per class for a multiclass target, else one), `unknown` (`target_mean_`: one value, or one per class) | Category `k` of column `j` becomes `encodings[j][k]`; any other value, including a missing one that isn't a category, becomes `unknown`. Each column gives one output column per value, side by side. This is `transform`; `fit_transform`'s cross-fitted encoding is for training only |
| `OrdinalEncoder` | `categories`, `codes` (per column, per category: its output, `null` for NaN, as `encoded_missing_value=np.nan` gives for the missing category), `unknown_error`, `unknown_value` (a number or `null`) | Category `k` becomes `codes[j][k]`; an unknown value becomes `unknown_value`, or is an error when `unknown_error` |

A missing value (`null`) is the missing category when the list has one, and
an unknown value otherwise, as in sklearn.

### ColumnTransformer

`transformers` lists, in output order, the transformers that output
columns: `{ "name", "columns", "steps" }`, the input columns it selects (by
index) and the transformers it runs on them in order (`[]` for
`"passthrough"`). Their outputs are put side by side. Input columns no
transformer selects are dropped (`remainder="drop"`); `"drop"` transformers
and ones that select no columns are left out. A nested `Pipeline` is
flattened into `steps`, and an identity `FunctionTransformer` is left out.
A transformer may carry a `weight` (its `transformer_weights` entry;
`schema_version` 4): its output columns are each multiplied by it, as
scikit-learn's `res * weight`.

`FeatureUnion` is written the same way, as `{ "name", "steps" }` (and an
optional `weight`, which needs no new version: an older runtime refuses the
step) with no `columns`: every transformer reads every input column.
`"drop"` transformers are left out, and `"passthrough"` is `[]`.

A vectorizer's output is mostly zeros. The runtime keeps it as the
nonzero values and their columns, as scikit-learn's sparse rows do, through
the steps that can read that (`TfidfTransformer`, the linear models and the
discrete naive Bayes models), and writes it out in full before any other
step; the results are the same bits either way. A message scored by a
50,000-term `TfidfVectorizer` and a linear model costs the work of its own
words, not of the vocabulary.

No method may give more than 65,536 (2¹⁶) columns per row; a file that
would is refused when it loads. This matters for `HashingVectorizer`, whose
`n_features` (2²⁰ by default) no array in the file backs: a model after it
reads that many columns, but its transform alone would return megabytes a
row.

A vectorizer reads one text column, named as a string
(`("text", CountVectorizer(), "message")`), as scikit-learn needs.

When the first step is a `ColumnTransformer`, the input columns it drops
are not features of the file: an app needn't send them, and its row objects
may carry them anyway (keys that aren't features are ignored).


### Text vectorizers

| `type` | Parameters | Transform |
| --- | --- | --- |
| `CountVectorizer` | `vocabulary` (the terms, in output column order: `vocabulary_` by index), `lowercase`, `token_pattern` (`"(?u)\\b\\w\\w+\\b"`, the default, or `"(?u)\\b\\w+\\b"`, with or without `(?u)`), `ngram_range` (`[min_n, max_n]`, 1 to 32), `stop_words` (the list `get_stop_words()` gives, or `null`), `binary`, `unicode_version` ([Text](#text)) | The text is lowercased (if `lowercase`), split into words of at least two characters (one, for `\\w+`), and the stop words are dropped. The terms are then the words (for `min_n` = 1) and every run of 2 to `max_n` words joined by a space, as `_word_ngrams` makes them. Each term in the vocabulary adds 1 to its column; `binary` sets every count above 0 to 1. Counts are exact |
| `TfidfVectorizer` | `CountVectorizer`'s parameters, then `TfidfTransformer`'s | The counts, then `TfidfTransformer` |
| `HashingVectorizer` | `CountVectorizer`'s parameters but `vocabulary`, plus `n_features` (1 to 2²⁰), `alternate_sign`, `binary`, `norm` (`"l1"`, `"l2"` or `null`) | Each term's MurmurHash3 (`sklearn.utils.murmurhash3_32` of its UTF-8, seed 0), `h`, picks column `abs(h) % n_features` (for `h` = -2³¹, `(2³¹ - 1 - (n_features - 1)) % n_features`) and adds 1 to it, or -1 for `h < 0` with `alternate_sign`. Equal columns are then summed, keeping a sum of 0 as a stored value, as scipy's `sum_duplicates` does; `binary` sets every stored value to 1, a stored 0 included, as scikit-learn's `X.data.fill(1)` does. Then the norm, as in `TfidfTransformer`. Exact but for `"l2"`. Output columns are named `hash0`, `hash1`, ... |
| `FeatureHasher` | `n_features` (1 to 2²⁰), `input_type` (`"dict"`, `"pair"` or `"string"`), `alternate_sign`. Reads one [hashed feature](#hashed-features) | As `_hashing_fast.transform`, per feature in the row's order: a string value `v` makes the name `name=v` with value 1 (a `"string"` input's names each have value 1, a boolean is 0 or 1); a value of 0 is skipped; the name's MurmurHash3 `h` picks the column as `HashingVectorizer`'s does, and the value is negated for `h < 0` with `alternate_sign`. Equal columns are then summed in the row's order, as `sum_duplicates` does. A sparse row. NaN and infinite values pass through. Bit-identical. Output columns are named `hash0`, `hash1`, ... A value that isn't a number, boolean, string or `null` (NaN), or a row of the wrong shape for `input_type`, is a `ValueError` |
| `TfidfTransformer` | `idf` (`idf_`, one per column; `null` without `use_idf`), `norm` (`"l1"`, `"l2"` or `null`), `sublinear_tf` | On the row's nonzero values, in column order: `x = log(x); x += 1` (with `sublinear_tf`), then `x *= idf[j]`, then each value divided by the row's norm (`sum |x|` for `"l1"`, `sqrt(sum x * x)` for `"l2"`, each summed in column order); a row whose sum is 0 is left as it is. Exact without `sublinear_tf` and with `"l1"` or `null` |

The exporter refuses what the runtime can't repeat: `analyzer` other than
`"word"`, a custom `preprocessor` or `tokenizer`, `strip_accents`, and other
token patterns. `max_df`, `min_df` and `max_features` only shape the
vocabulary at fit time, so they need nothing at run time.

### Linear estimators

Every linear estimator computes `decision_k = sum_j coef[k][j] * x[j] + intercept[k]`.
scikit-learn sums through BLAS in an order of its own, so decisions match it
within the [parity tolerance](#parity), not bit for bit.

| `type` | Parameters | Methods |
| --- | --- | --- |
| `LinearRegression`, `Ridge`, `Lasso`, `ElasticNet`, `SGDRegressor`, `RidgeCV`, `LassoCV`, `ElasticNetCV`, `Lars`, `LarsCV`, `LassoLars`, `LassoLarsCV`, `LassoLarsIC`, `OrthogonalMatchingPursuit`, `OrthogonalMatchingPursuitCV`, `HuberRegressor`, `QuantileRegressor`, `TheilSenRegressor`, `ARDRegression`, `BayesianRidge`, `LinearSVR`, `PassiveAggressiveRegressor`, `MultiTaskLasso`, `MultiTaskElasticNet`, `MultiTaskLassoCV`, `MultiTaskElasticNetCV` | `coef` (per column), `intercept` (number); for `BayesianRidge` and `ARDRegression`, optionally `std` (0.19): `{"sigma", "alpha", "columns", "center"}`, `sigma_` (k × k), `alpha_`, the columns `sigma` covers (`ARDRegression`'s kept ones, `lambda_ < threshold_lambda`; `null` for all) and `X_offset_` to subtract first (scikit-learn 1.9 on; `null` before) | `predict` = the decision; with `std`, `predict_std` ([Methods the runtime adds](#methods-the-runtime-adds)). The exporter writes a model fitted on several targets as a `MultiOutputRegressor` of one model per target |
| `PoissonRegressor`, `GammaRegressor`, `TweedieRegressor` | as above, plus `link`: `"log"` or `"identity"`, and (from 0.20, optional) `power`: the Tweedie power of the model's deviance (1 for Poisson, 2 for Gamma, Tweedie's `power`; at most 0 or at least 1), which `score` needs | `predict`: `exp(decision)` for `"log"`, the decision for `"identity"`. The exporter writes the link `predict` inverts: `"log"` for Poisson and Gamma; for Tweedie, its `link`, where `"auto"` is `"identity"` for `power <= 0` and `"log"` above. Other regressors may carry `"link": "identity"` |
| `LogisticRegression`, `LogisticRegressionCV`, `SGDClassifier`, `LinearSVC`, `RidgeClassifier`, `RidgeClassifierCV`, `Perceptron`, `PassiveAggressiveClassifier` | `coef` (one row of per-column values for two classes, else one row per class), `intercept` (one per row), `proba` (optional, below) | `decision_function` = the decisions (one number per row for two classes). `predict`: `classes[1]` when the decision is above 0 for two classes, else the class with the largest decision (the first on a tie). `predict_proba` when `proba` is present. A multilabel `RidgeClassifier` (`output.classes` a `[0, 1]` per label; from 0.16) has a row per label, two labels included, and no `proba`: `predict` is 1 for each label whose decision is above 0 |
| `LinearDiscriminantAnalysis` (0.17) | as `LogisticRegression`, with `proba` `"logistic"` for two classes and `"softmax"` for more; `transform`: a [projection](#projections) (`mean` `xbar_` for `solver="svd"`, `null` for `"eigen"`; one map, `scalings_[:, :_max_components].T`), or `null` for `"lsqr"` | `predict`, `decision_function`, `predict_proba` as above; `predict_log_proba` the log of `predict_proba`, a probability of 0 raised to the smallest normal number first; `transform`. Before the final step (in a pipeline or a `ColumnTransformer`) it runs as a transformer: its `transform` |
| `PLSRegression`, `PLSCanonical`, `CCA` (0.17) | `predict`: a [projection](#projections) to the targets (`mean` `_x_mean`, one map `coef_` with `offset` `intercept_`); `transform`: one to the components (`mean` `_x_mean`, `scale` `_x_std`, one map `x_rotations_.T`) | `predict` (one value per target; `output.targets` for several), `transform` (one target only). They can't come before another step: scikit-learn's `fit_transform` returns both scores |
| `SGDOneClassSVM` | `coef` (per column), `offset` (`offset_`) | `decision_function` = `sum_j coef[j] * x[j] - offset`. `score_samples`: `decision + offset`. `predict`: 1 when the decision is 0 or above, else -1 |

`RANSACRegressor` has no step of its own: the exporter writes its fitted
`estimator_` (a model or a pipeline), which is what its `predict` runs.
The same goes for the other wrappers whose methods are their estimator's
(0.13): a search's `best_estimator_` (`GridSearchCV`, `RandomizedSearchCV`,
`HalvingGridSearchCV`, `HalvingRandomSearchCV`), `FrozenEstimator`'s
`estimator` and `SelfTrainingClassifier`'s `estimator_`.

`proba` says how decisions become probabilities:

| `proba` | Used for | Probabilities |
| --- | --- | --- |
| `"logistic"` | `LogisticRegression` with two classes or one-vs-rest; `SGDClassifier(loss="log_loss")` | Two classes: `p = 1 / (1 + exp(-d))`, giving `[1 - p, p]`. More: `1 / (1 + exp(-d_k))` per class, divided by their sum (a sum of 0 gives uniform probabilities) |
| `"softmax"` | multinomial `LogisticRegression` | `exp(d_k - max d) / sum`. A two-class model with one decision `d` uses `[-d, d]` |
| `"modified_huber"` | `SGDClassifier(loss="modified_huber")` | `(clip(d, -1, 1) + 1) / 2`; two classes give `[1 - p, p]`, more are divided by their sum as for `"logistic"` |

`LogisticRegressionCV` takes `proba` as `LogisticRegression` does, and (from 0.20, optional) `scoring`: the name of its `scoring` when it isn't accuracy, for which the runtime has no `score`.
`LinearSVC`, `SGDClassifier` with other losses, the ridge classifiers,
`Perceptron` and `PassiveAggressiveClassifier` have no `proba` and no
`predict_proba`.

### Dummy models

The deterministic strategies of `DummyClassifier` (`"most_frequent"`,
`"prior"`, `"constant"`) and every strategy of `DummyRegressor`. Their
answer is the same for every row, and, as in scikit-learn, they don't check
the row's values: a missing or infinite value is no error. Their columns
are still numbers in the app, so the exporter refuses a sample with strings
in them.

| `type` | Parameters | Methods |
| --- | --- | --- |
| `DummyClassifier` | `proba` (one per class), `predict` (the index in `classes` of the class `predict` gives) | `predict`, `predict_proba` = `proba` |
| `DummyRegressor` | `constant` (number) | `predict` = `constant`. Several targets: a `MultiOutputRegressor` of one per target |

The exporter refuses `"stratified"` and `"uniform"`, which draw at random.

### Trees

A tree model with categorical features (`categorical_features` in
`HistGradientBoosting*`, and from scikit-learn 1.10 in `DecisionTree*`,
`RandomForest*` and `ExtraTrees*`) encodes them with an internal
`ColumnTransformer` (its `_preprocessor` in scikit-learn). Its step carries it as
`preprocessor`, a [`ColumnTransformer`](#columntransformer) step object,
which runs as part of the step: the trees read its output columns.
Errors in it name the model's step ("step 2 (HistGradientBoostingClassifier),
categorical encoding, ..."). `preprocessor` is `null` or absent otherwise.

Every tree model holds its trees in the scikit-learn node numbering, so `apply`
reports the scikit-learn leaf ids. A tree is an object of arrays with one entry per
node:

| Field | Meaning |
| --- | --- |
| `children_left`, `children_right` | Child node indices, `-1` for a leaf. Children come after their parent |
| `feature` | Split column (an index into the step's input columns), `-2` for a leaf |
| `threshold` | Split threshold: a number, or `"inf"`/`"-inf"`. Leaves hold `-2` |
| `missing_go_to_left` | `1` if NaN goes left at this split, else `0` |
| `value` | `width` numbers per node, node after node; only leaves are read, so the exporter writes `0` for the others |
| `categories` | Optional, for trees with categorical splits: per node `null` (a numeric split or a leaf), the category codes (0-255) that go left, or `{ "hash_seed": n }` (the scikit-learn hashed split: left when `mix_uint32(seed ^ code) & 1`) |

A row walks from node 0: NaN goes where `missing_go_to_left` says; any other
value goes left when `x <= threshold`, or at a categorical split when its
code (the value, cast to an integer) is one that goes left. A categorical
split's threshold is not read. Every tree model also has
`accepts_missing` and `accepts_infinite` (booleans): which inputs the fitted
model takes, as the exporter found by asking it. The runtime refuses the
others, naming the row, column and step.

`DecisionTree*`, `RandomForest*`, `ExtraTrees*`, `GradientBoosting*` and
`IsolationForest` cast their input to float32 before the walk, as scikit-learn
does; a value whose magnitude is too large for a float32 counts as infinite.
`HistGradientBoosting*` compares in float64.

| `type` | Parameters | Methods |
| --- | --- | --- |
| `DecisionTreeClassifier`, `ExtraTreeClassifier`, `RandomForestClassifier`, `ExtraTreesClassifier` | `trees` (one tree for a `DecisionTree*` or `ExtraTree*`); `value` width = number of classes, each leaf the class fractions | `predict_proba` = the leaf values summed tree by tree, then divided by the number of trees. `predict` = the class with the largest probability (the first on a tie). `apply` = the leaf id per tree |
| `DecisionTreeRegressor`, `ExtraTreeRegressor`, `RandomForestRegressor`, `ExtraTreesRegressor` | `trees`; `value` width 1 | `predict` = the sum of the leaf values divided by the number of trees. `apply` as above |
| `GradientBoostingClassifier`, `GradientBoostingRegressor` | `init` (the init estimator's raw prediction, one per output), `learning_rate`, `trees` (one array per stage, of `K` trees: `K` = number of classes for more than two, else 1); `proba` for classifiers | raw `r_k = init_k`, then for each stage and `k`: `r_k += learning_rate * leaf`. NaN always goes right (`missing_go_to_left` is 0) |
| `HistGradientBoostingClassifier`, `HistGradientBoostingRegressor` | `baseline` (`_baseline_prediction`, one per output), `trees` (one array per iteration, `K` trees as above), `known_categories` (`null`, or per column `null` or the category codes it saw in fitting: at a categorical split, a code outside them goes where NaN goes); `proba` for classifiers, `link` (`"identity"` or `"log"`) for regressors | raw `r_k = 0 + baseline_k`, then `r_k += leaf` per iteration. Regressor `predict` = `r` or `exp(r)` per `link`. No `apply` |
| `RandomTreesEmbedding` (0.14; a transformer) | `trees` (structure only: `value` is empty), `accepts_missing`, `accepts_infinite`, `leaves` (per tree, the leaf ids its `one_hot_encoder_` knows, increasing) | `transform`: each tree's leaf for the row (read as float32), one-hot encoded: a column per tree and leaf, tree after tree, named `randomtreesembedding_<tree>_<leaf>`. A leaf no training row reached is refused, as the encoder refuses an unknown category. Written as a sparse row, which a following linear model or naive Bayes reads as it is. As the last step, it also gives `apply` (from 0.16: each tree's leaf id; not listed in `output.methods`, which older runtimes would refuse, but added by the runtime as it adds `kneighbors`) |
| `IsolationForest` | `trees` (`value` = the depth term per node, `(path length + average path length) - 1`), `features` (per tree, the columns it uses, or `null` for all), `denominator` (`n_estimators * average path length of max_samples`), `offset` | `score_samples = -(2 ** -(sum of depth terms / denominator))` (the ratio is 1 when `denominator` is 0); `decision_function = score_samples - offset`; `predict` = -1 where the decision is below 0, else 1 |

Boosting classifiers: `decision_function` = the raw scores (one per row for
two classes). `predict`: for two classes `classes[1]` when `r >= 0`
(`GradientBoosting*`) or `r > 0` (`HistGradientBoosting*`); else the class
with the largest score. `proba` is `"logistic"` (`[1 - p, p]` with
`p = 1 / (1 + exp(-r))`), `"exponential"` (the same with `exp(-2r)`, for
`loss="exponential"`) or `"softmax"` (as for the linear models).

The exporter refuses a `GradientBoosting*` with a custom `init` estimator.

The staged methods (`staged_predict`, `staged_predict_proba`,
`staged_decision_function`) give the method's values after each stage, as
scikit-learn's generators do: the raw scores after stage `s` are the start
plus stages `0..s`, added in the same order, and the last stage's values are
the method's own, to the bit. In a `Float64Array`, a row holds its stages
one after another, each the method's width (`predict` gives a class index
for a classifier).

### Kernel SVMs

As scikit-learn's bundled libsvm predicts. Every step has
`support_vectors` (`support_vectors_`, one row each), `kernel`, `gamma`
(the fitted `_gamma`), `coef0` and `degree`. The kernel `K(x, sv)` is
`x . sv` (`linear`), `powi(gamma * x . sv + coef0, degree)` (`poly`;
libsvm's square-and-multiply), `exp(-gamma * sum (x - sv)^2)` (`rbf`) or
`tanh(gamma * x . sv + coef0)` (`sigmoid`).

| `type` | Parameters | Output |
| --- | --- | --- |
| `SVR`, `NuSVR` | `dual_coef` (one per support vector), `rho` (`-intercept_`) | `predict`: `sum_i dual_coef_i K(x, sv_i) - rho`, summed in support-vector order |
| `OneClassSVM` | as `SVR`, plus `offset` (`offset_`) | `decision_function`: the sum above. `score_samples`: `decision + offset`. `predict`: 1 when the decision is above 0, else -1 |
| `SVC`, `NuSVC` | `n_support` (support vectors per class, in class order; the vectors are grouped by class), `dual_coef` (`_dual_coef_`, `n_classes - 1` rows of one per support vector), `rho` (`-_intercept_`, one per pair of classes `i < j` in order), `decision_function_shape` (`"ovr"` or `"ovo"`), `break_ties`, `prob_a`, `prob_b` (`probability=True`'s Platt sigmoids, one per pair, or `null`) | Per pair `(i, j)`, libsvm's decision: `sum over class i's vectors of dual_coef[j - 1][t] K(x, sv_t)`, then class `j`'s with `dual_coef[i][t]`, minus `rho`. `predict`: each pair votes `i` when its decision is above 0, else `j`; the most votes, the first on a tie (with `break_ties` and more than two classes, the largest `"ovr"` decision). `decision_function`: two classes, minus the one decision; `"ovo"`, the pairs' decisions; `"ovr"`, scikit-learn's `_ovr_decision_function(dec < 0, -dec)`. `predict_proba`: per pair `r = min(max(sigmoid(dec * A + B), 1e-7), 1 - 1e-7)`, coupled by libsvm's `multiclass_probability` (Wu, Lin and Weng's iterative method, as libsvm writes it) |

libsvm takes its dot products (`x . sv`, and `rbf`'s sum of squares)
through BLAS, whose summation order depends on the library and CPU, so the
outputs match within the tolerance; `scale` is the sum over the terms of
`|dual_coef| * |K|`, with each kernel value's own error spread
(`|K| * (1 + gamma * sum (x - sv)^2)` for `rbf`; for the others, the size of
`gamma * sum |x * sv|` carried through the kernel's slope), plus `|rho|`.
`multiclass_probability` stops when its error drops below `0.005 /
n_classes`; a row where that test comes within a millionth of the
threshold is unsettled (scikit-learn's last bits decide how many steps
it takes), and `selfTest()` doesn't compare it.

### Multi-layer perceptrons

| `type` | Parameters | Output |
| --- | --- | --- |
| `MLPClassifier`, `MLPRegressor` | `activation` (the hidden layers': `identity`, `logistic`, `tanh` or `relu`), `out_activation` (`out_activation_`: `identity` for a regressor, `logistic` for two classes, `softmax` for more), `layers` (per layer, `coef`: `coefs_[i]`, one row per input, one column per unit; `intercept`: `intercepts_[i]`) | Per layer, `a @ coef + intercept`, summed over the inputs in order; every layer but the last then applies `activation` (`logistic` is `1 / (1 + exp(-z))`, scipy's `expit`). `MLPRegressor` `predict`: the last layer's sums, one per target (`output.targets` is the number of output units). `MLPClassifier`: two classes, `p = expit(z)`, `predict_proba` `[1 - p, p]` and `predict` class 1 when `p > 0.5`; more, `softmax(z)` (`exp(z - max(z))` divided by its sum), `predict` its largest, the first on a tie |

scikit-learn multiplies through BLAS, so outputs match within the tolerance.
`scale` follows the errors through the layers: for each unit, the size of
its own terms, `sum |a * w| + |b|`, plus its inputs' sizes carried through
`|w|` (an activation's slope is at most 1), and the largest over the last
layer's units.

### XGBoost and LightGBM

| `type` | Parameters | Output |
| --- | --- | --- |
| `XGBClassifier`, `XGBRegressor`, `XGBRFClassifier`, `XGBRFRegressor` | `booster`: XGBoost's own model, the object `Booster.save_raw("json")` writes, holding at least `learner.learner_model_param` (`num_feature`, `num_class`, `base_score`; `num_target` may be there), `learner.objective.name`, and `learner.gradient_booster`: `{"name": "gbtree", "model": ...}` or `{"name": "dart", "gbtree": {"model": ...}, "weight_drop": [...]}`. A `model` has `trees` (per tree `left_children`, `right_children`, `split_indices`, `split_conditions`, `default_left`, and for categorical splits `split_type`, `categories`, `categories_nodes`, `categories_segments`, `categories_sizes`; for a multi-output tree, `tree_param.size_leaf_vector` and `leaf_weights`), `tree_info` (each tree's output), optionally `gbtree_model_param.num_parallel_tree` and `weight_drop` (XGBoost 3.4 keeps DART weights here). The exporter keeps only these fields | XGBoost's arithmetic, in float32: a feature is rounded to float32 and goes left when `x < split_condition`, a missing one by `default_left`. Each output starts at `base_score` turned into a margin (`-log(1/p - 1)` for `binary:logistic` and `reg:logistic`, `log(p)` for `count:poisson`, `reg:gamma`, `reg:tweedie`) and adds its trees' leaves in tree order (a DART leaf times its weight, then added). Then `1 / (1 + exp(-m))` (logistic), `exp(m)` (poisson, gamma, tweedie), or a softmax whose terms are summed in double (`multi:softprob`). Classifier, two classes: `predict_proba` `[1 - p, p]` in float32, `predict` class 1 when `p > 0.5`; more: the softmax, `predict` its largest, the first on a tie. Several targets (`num_target`): an output per target, from a tree per target or, with `multi_strategy="multi_output_tree"`, from trees whose leaves hold a value per output (`size_leaf_vector` of them; a leaf's `right_children` is its vector's index in `leaf_weights`, read as float32), added to every output. A multilabel `XGBClassifier` (classes `[0, 1]` per label, `binary:logistic`): `predict_proba` each label's probability, `predict` 1 where it is above 0.5. `decision_function`: the margins before the transform (`output_margin=True`), one per output. `apply`: per tree, the number of the leaf it reaches, as XGBoost numbers nodes (`apply`) |
| `LGBMClassifier`, `LGBMRegressor` | `booster`: LightGBM's model text (`Booster.model_to_string()`), of which the exporter keeps the lines read: `num_class`, `num_tree_per_iteration`, `max_feature_idx`, `objective`, `average_output`, and per `Tree=`: `num_leaves`, `num_cat`, `split_feature`, `threshold`, `decision_type`, `left_child`, `right_child`, `leaf_value`, `cat_boundaries`, `cat_threshold`, and for linear trees `is_linear`, `leaf_const`, `num_features`, `leaf_features`, `leaf_coeff` | LightGBM's arithmetic, in double: a feature goes left when `x <= threshold`; `decision_type` says whether the split is categorical (the category, truncated to an integer, is in the node's bitset; negative ones go right), where a missing value goes, and whether missing means NaN, zero (`|x| <= 1e-35`) or nothing (NaN counts as 0). A linear tree's leaf (`is_linear=1`) is `leaf_const` plus each of its `num_features` coefficients times its feature, in order (`leaf_features` and `leaf_coeff` hold every leaf's, one leaf after another), or `leaf_value` when one of those features is NaN. The leaves are added in tree order (averaged over iterations for random forests). Then `1 / (1 + exp(-sigmoid * s))` (`binary`, `multiclassova`, `cross_entropy`), a softmax (`multiclass`), `exp(s)` (`poisson`, `gamma`, `tweedie`), `sign(s) * s^2` (`reg_sqrt`) or `log(1 + exp(s))` (`cross_entropy_lambda`). Classifier, two classes: `predict_proba` `[1 - p, p]`, `predict` class 1 when `p > 1 - p`; more: the probabilities, `predict` the largest. `decision_function`: the sums before the transform, not averaged for random forests (`raw_score=True`), one per output. `apply`: per tree, the number of the leaf it reaches, as LightGBM numbers leaves (`pred_leaf=True`) |

Both match scikit-learn's wrappers exactly. Both take missing values (NaN)
and infinities, as the libraries do. `scale` is `|base margin| + sum |leaf|`
over the leaves a row reaches, the largest over outputs. XGBoost's own
builds disagree on DART: its arm64 builds fuse `leaf * weight` and the add
into one rounding, its x86-64 builds don't (the runtime doesn't, like the
source). So for an XGBoost DART model `scale` is that sum times the number
of trees times `2^-24 / 1e-12`: one float32 rounding per tree, and a file
exported on either kind of machine passes `selfTest`. A model trained
with early stopping is exported with the trees its `predict` uses: XGBoost's
up to `best_iteration`, LightGBM's up to `best_iteration_`. LightGBM fitted
alone on a DataFrame names its columns as LightGBM keeps them, each space
an underscore (`mean radius` becomes `mean_radius`); in a `Pipeline` the
first step keeps the original names.

XGBoost's own builds differ from each other: the base margin's `log` and
the transforms' `exp` are the platform's float32 libm (Apple's, glibc's and
Emscripten's round a few inputs an ulp apart), and its Linux build sums a
multi-output tree's leaves a float32 step apart from the macOS one. So for
XGBoost, `selfTest` takes a margin (`decision_function`, `predict` without a
transform) within two float32 steps at `scale` (the plain sum, for DART
too), and an output after the transform within `size * (4 step + 2^-22)`.

A booster fitted on pandas categorical columns (XGBoost's
`enable_categorical=True`, LightGBM's `pandas_categorical`) reads codes: the
exporter writes a `ColumnTransformer` before it that turns each category
column into its code with an `OrdinalEncoder` (the categories in code order,
then NaN, coded NaN: a missing value is missing) and passes the other
columns through, in order. The features are then `category` features with
those categories. An unseen category is an error for XGBoost
(`unknown_error`), as XGBoost's `predict` refuses it, and missing for
LightGBM (`unknown_value: null`), as LightGBM reads it. XGBoost keeps the
categories in the model from 3.1; LightGBM in `pandas_categorical`.

### CatBoost

| `type` | Parameters | Output |
| --- | --- | --- |
| `CatBoostClassifier`, `CatBoostRegressor` | `loss`: the model's loss function (`Logloss`, `CrossEntropy`, `MultiClass`, `MultiClassOneVsAll` for a classifier; `RMSE`, `MAE`, `Quantile`, `LogLinQuantile`, `MAPE`, `Lq`, `Huber`, `Expectile`, `LogCosh`, `Poisson`, `Tweedie`, `MultiRMSE`, `MultiQuantile` for a regressor). `model`: CatBoost's own model, the object `save_model(path, format="json")` writes, of which the exporter keeps what is read: `features_info.float_features` (`feature_index`, `flat_feature_index`, `borders`, `has_nans`, `nan_value_treatment`), `features_info.categorical_features` (`feature_index`, `flat_feature_index`, and `values` when the feature is one-hot), `features_info.ctrs` (`identifier`, `elements`, `ctr_type`, `prior_numerator`, `prior_denomerator`, `shift`, `scale`, `target_border_idx`, `borders`), `oblivious_trees` (per tree `splits` and `leaf_values`) or, for `grow_policy` `Depthwise` and `Lossguide`, `trees` (nested nodes: `split`, `left`, `right`, or a leaf's `value`), `ctr_data` (per CTR identifier `hash_map`, `hash_stride`, `counter_denominator`) and `scale_and_bias` (`[scale, [a bias per output]]`) | CatBoost's arithmetic. A float feature is rounded to float32 and passes a border when `x > border`; NaN is below every border, or above every one when the feature has `has_nans` and `nan_value_treatment` `"AsTrue"` (`nan_mode="Max"`). A categorical feature is hashed (below); a one-hot split passes when the hash is its `value`. A CTR looks its key up in its table and gives `((count in class + prior_numerator) / (total + prior_denomerator) + shift) * scale` in float32, which passes a border when greater. A split names its feature and border by `split_index`, counted over the float features' borders, then the one-hot values, then the CTRs' borders. In a symmetric tree split `i` is bit `i` of the leaf's index; in the others a row goes right when the split passes. The raw score is `scale * (the leaves, added in tree order in double) + bias`, per output. `predict` is the raw score, its `exp` for `Poisson` and `Tweedie`, and for a classifier the class with the largest raw score (class 1 when a binary model's is above 0). `predict_proba`: `1 / (1 + exp(-raw))` for `Logloss`, `CrossEntropy` and each class of `MultiClassOneVsAll` (not normalised, as CatBoost), the softmax for `MultiClass`. `decision_function`: the raw scores (`prediction_type="RawFormulaVal"`). `apply` (symmetric trees only): each tree's leaf index, `calc_leaf_indexes` |

A categorical feature's value is text. Its hash is the low 32 bits of
CityHash64 (version 1.0, as in CatBoost's sources) of the text's UTF-8
bytes; a whole number is hashed as its decimal digits, as CatBoost hashes an
integer category. When the CatBoost model is the whole pipeline its
categorical columns are `"category"` features (with no `categories` list):
the app passes strings, and a category that was a whole number in training
is passed as its digits (`"3"`). A string the model never saw matches no
one-hot value and no CTR key, which is what CatBoost does with it. `null`
there is an error, since CatBoost refuses a missing category. Behind other
steps a categorical column holds numbers, which must be whole.

A CTR's key combines its `elements` into one 64-bit hash, starting from 0:
`h = M * (h + M * v)` with `M = 0x4906ba494954cb65`, for each categorical
feature's hash (as a signed 32-bit number), then 1 or 0 for each float test
(`x > border`), then for each one-hot test (hash equals `value`). A key
missing from the table counts 0 of 0; for a `Counter` CTR, 0 of its
`counter_denominator`. `ctr_type` is `Borders`, `Buckets`,
`BinarizedTargetMeanValue` or `Counter`. GPU training's
`FloatTargetMeanValue` and `FeatureFreq` are read as CatBoost's evaluator
reads them (as `BinarizedTargetMeanValue` and `Counter`); CatBoost can't fit
them on a CPU, so no parity fixture covers them.

Raw scores match CatBoost bit for bit, and so do the outputs computed from
them on the builds tested (macOS arm64). CatBoost's x86 builds use a
vectorised `exp` for probabilities, so those are held to the parity
tolerance, not to the bit. `scale` is `|bias| + |scale| * sum |leaf|` over
the leaves a row reaches. The exporter refuses text and embedding features,
other loss functions (ranking, `RMSEWithUncertainty`, the survival losses),
and a classifier whose probability threshold isn't 0.5. `score` is accuracy
for a classifier and scikit-learn's R² for a regressor; with several
targets that is the mean of each target's R², where CatBoost's own `score`
pools the targets.

### Naive Bayes

`predict` picks the class with the largest joint log likelihood (`jll`), the
first on a tie; `predict_proba` is `exp(jll - logsumexp(jll))`, and
`predict_joint_log_proba` is `jll` itself.

| `type` | Parameters | Joint log likelihood |
| --- | --- | --- |
| `GaussianNB` | `class_log_prior` (`log(class_prior_)`), `norm` (`-0.5 * sum(log(2 pi var_))` per class), `theta`, `var` (one row per class) | `jll_k = class_log_prior_k + (norm_k - 0.5 * sum_j (x_j - theta_kj)^2 / var_kj)`, the sum taken as numpy's `np.sum` takes it, so it matches scikit-learn bit for bit |
| `MultinomialNB`, `BernoulliNB`, `ComplementNB` | `coef` (one row per class), `intercept` (one per class), `binarize` (`BernoulliNB`'s threshold, else `null`) | `jll_k = sum_j x_j * coef_kj + intercept_k`, with `x_j` first mapped to 1 when above `binarize`, else 0. `coef` is `feature_log_prob_` (`BernoulliNB`: `feature_log_prob_ - log(1 - exp(feature_log_prob_))`); `intercept` is `class_log_prior_` (`BernoulliNB`: plus that log term summed; `ComplementNB`: 0) |
| `CategoricalNB` (0.14) | `class_log_prior` (one per class), `feature_log_prob` (per input column, one row per class of one value per category: `feature_log_prob_`) | `x_j` truncated to a whole number (scikit-learn's integer cast) is the category; it must be at least 0 and below the column's number of categories, or the row is refused. `jll_k = sum_j feature_log_prob[j][k][x_j] + class_log_prior_k`, the sum from the first column on |

### Nearest neighbours

The step holds the training points, and the runtime searches all of them
for each row (brute force), whatever `algorithm` scikit-learn used: its
trees find the same neighbours.

| `type` | Parameters | Output |
| --- | --- | --- |
| `KNeighborsClassifier`, `RadiusNeighborsClassifier` | `points` (`_fit_X`, one row per training point), `labels` (each point's class index), `metric`, `p` (`minkowski` only), `weights` (`"uniform"` or `"distance"`), `n_neighbors` or `radius`; `RadiusNeighborsClassifier` also `outlier_class` (the class index of `outlier_label_`, or `null`) | `predict_proba`: each neighbour adds its weight to its class, nearest first, then the row is divided by its sum (numpy's). `predict`: the class with the largest total, the first on a tie. A radius row with no neighbours is `outlier_class` (probability 1), or a `ValueError` when it is `null`, as in scikit-learn |
| `KNeighborsRegressor`, `RadiusNeighborsRegressor` | `points`, `targets` (each point's target), `metric`, `p`, `weights`, `n_neighbors` or `radius` | `predict`: the neighbours' targets averaged (numpy's mean), or weighted by their weights (`sum(y * w) / sum(w)`). A radius row with no neighbours is NaN (`null`), as in scikit-learn with float targets (with integer targets scikit-learn casts its NaN to an integer, whose value depends on the platform) |

| `NearestNeighbors` (task `neighbors`, 0.11) | `points`, `metric`, `p`, `n_neighbors`, `radius` (a number of at least 0) | `kneighbors`, and `radius_neighbors`, which the runtime adds |
| `LocalOutlierFactor` (`novelty=True`) | `points`, `metric`, `p`, `n_neighbors` (`n_neighbors_`), `k_distance` (each point's distance to its `n_neighbors`-th neighbour, `_distances_fit_X_[:, -1]`), `lrd` (each point's local reachability density, `_lrd`), `offset` (`offset_`) | `score_samples`: over the row's neighbours `i`, nearest first, `reach_i = max(d_i, k_distance[i])`; the row's density is `1 / (mean(reach) + 1e-10)` and its score `-mean(lrd[i] / density)` (numpy's means). `decision_function`: `score - offset`. `predict`: -1 below 0, else 1 |

The neighbours of a row are the `n_neighbors` nearest points, the lower
index first on a tie, or every point at a distance up to and including
`radius`. `metric` is one of:

- `euclidean`: `sqrt(sum (x - y)^2)`;
- `manhattan`: `sum |x - y|`;
- `chebyshev`: `max |x - y|`;
- `minkowski`: `(sum |x - y|^p)^(1 / p)`, `p >= 1` (the exporter writes `p` 1, 2 and infinity as the three above);
- `cosine`: `1 - sum (x / |x|) (y / |y|)`, clipped to `[0, 2]` (a zero row keeps norm 1, as scikit-learn's `normalize` leaves it).

Each is summed over the columns in order. `"distance"` weights are `1 / d`;
when any neighbour is at distance 0, those neighbours get weight 1 and the
others 0 (scikit-learn's `_get_weights`).

scikit-learn's brute force computes the Euclidean and cosine distances
through BLAS (`|x|^2 - 2 x.y + |y|^2`), so its distances differ from the
exact ones in their last bits, and a point can even be off by a little more
than zero from itself. Where that can change the answer, the row is
*unsettled* and `selfTest()` doesn't compare it: two points that give
different answers (classes or targets) tied within the tolerance at the
`n_neighbors`-th place, a point within the tolerance of `radius`, or, with
`"distance"` weights and the Euclidean or cosine metric, a neighbour closer
than `1e-5` (squared, relative to `sum(x * x) + sum(y * y)`), whose weight
scikit-learn's rounding decides. Distances are compared with `scale` set to
the size of their terms (`sum x^2 + sum y^2`, `sum |x| + sum |y|`, ...).
Other rows match within the tolerance: `scale` is 1 for probabilities and
the largest neighbour target for a regressor. A `LocalOutlierFactor` score
moves with its distances in proportion, so its `scale` is `|score|` times
the largest `(sum x^2 + sum y^2) / d^2` (Euclidean) or `1 / d` (cosine)
over the neighbours whose own distance counts (`d >= k_distance`), plus
`|offset|`.

`kneighbors` (`KNeighbors*`, `LocalOutlierFactor`, `NearestNeighbors`)
gives, per row, the `n_neighbors` distances, nearest first, then the
points' indices (in the order of `points`, scikit-learn's training rows),
as scikit-learn's `(distances, indices)`; a `NearestNeighbors` sample holds
each row's two arrays one after the other. A distance matches
scikit-learn's when the two are within the tolerance, or, for the
Euclidean metric, their squares differ by at most `16 * DBL_EPSILON *
(sum x^2 + sum y^2)`, or, for the cosine metric, they differ by at most
`16 * DBL_EPSILON` per column (scikit-learn's errors through BLAS are a
few times smaller). An index matches when it is scikit-learn's, or when the
point scikit-learn lists there is at a matching distance from the row:
points at the same distance can come in another order, or, at the
`n_neighbors`-th place, be other points.

`radius_neighbors` (`RadiusNeighbors*`, `NearestNeighbors`) gives, per row,
every stored point within `radius` (distance `<= radius`), nearest first,
points at the same distance by index, as scikit-learn's
`radius_neighbors(X, sort_results=True)`; a row may have none. Rows have
lengths of their own: in a `Float64Array`, each row is its count `c`, its
`c` distances, then its `c` indices, and the next row follows. Distances
and indices match as for `kneighbors`; a row's count matches when it is
scikit-learn's, or when the two differ only by points within the tolerance
of `radius` (which scikit-learn's distances may put on either side).

### Nearest centroid

`NearestCentroid` (0.14): `metric` (`"euclidean"` or `"manhattan"`),
`centroids` (one row per class), `std` (`within_class_std_dev_`, one per
column), `class_prior` (one per class), `uniform` (whether the priors are
all `1 / n_classes`, as `np.isclose` decides it in scikit-learn's
`predict`). The score of class `k` is `-d^2 + 2 * log(class_prior_k)`, with
`d` the distance from the row to centroid `k`, both divided by `std` in
each column where it isn't 0. `decision_function` is the scores (two
classes: the second's minus the first's), `predict_log_proba` their
log-softmax and `predict_proba` its `exp`; scikit-learn offers these three
for the Euclidean metric only. `predict` is the class with the largest
score, except with `uniform` priors, where scikit-learn takes the nearest
centroid by the plain distance (not divided by `std`). Euclidean distances
are computed directly, the exact value scikit-learn's BLAS form
approximates, so the scores match within the tolerance; a row whose two
best classes are within it isn't compared.

### Isotonic regression

`IsotonicRegression` (0.14), on one column: `x` (`X_thresholds_`,
increasing), `y` (`y_thresholds_`), `out_of_bounds` (`"clip"`, `"nan"` or
`"raise"`), and with `"clip"`, `low` and `high` (`X_min_`, `X_max_`).
`predict` and `transform` are the same: the value clipped to
`[low, high]` with `"clip"`, then interpolated linearly as scipy's
`interp1d` does; outside `[x[0], x[-1]]`, `"nan"` gives NaN and `"raise"`
refuses the row. With one threshold the output is `y[0]` everywhere. The
exporter refuses a model fitted on float32 values.

### Ensembles

An ensemble holds whole pipelines. Each member is `{"name", "steps"}`, its
`steps` read as a pipeline is (transformers, then one estimator) and given
the ensemble's own input columns. A classifier member was fitted on the
encoded labels, so its class indices are the ensemble's (`output.classes`).

| `type` | Parameters | Output |
| --- | --- | --- |
| `VotingClassifier` | `voting` (`"soft"` or `"hard"`), `weights` (one per member, or `null`), `estimators` (classifiers) | `predict_proba` (soft): the members' probabilities averaged as `np.average(probas, axis=0, weights)` takes it (the sum in member order, divided by the count or by the sum of the weights). `predict`: soft, the class with the largest average; hard, the class with the most votes (each member's vote weighted), the first on a tie. `transform`: each member's probabilities (soft) or class (hard), side by side |
| `VotingRegressor` | `weights`, `estimators` (regressors) | `predict`: the members' predictions averaged as above. `transform`: each member's prediction |
| `StackingClassifier`, `StackingRegressor` | `stack_methods` (per member: `predict_proba`, `decision_function` or `predict`), `passthrough`, `estimators`, `final_estimator` (`{"steps"}`, a pipeline) | `transform`: each member's output for its method (a classifier's `predict` is the class index; with two classes, `predict_proba` keeps only the second probability), then, with `passthrough`, the step's own input (numbers only). The final estimator reads that row, and gives `predict`, `predict_proba` and `decision_function` |

| `OneVsRestClassifier` | `response` (`decision_function`, or `predict_proba` for its second probability), `estimators` (one binary classifier per class, named by class; one for two classes); optional `ties` (`"first"`, or `"last"` for scikit-learn before 1.8) and `zero_sum` (`"zero"`, or `"nan"` for scikit-learn before 1.7), both from 0.11 | `predict`: the class whose member scores highest, the first on a tie (the last with `"ties": "last"`); with one member, class 1 when its score is above 0 (`decision_function`) or 0.5. `predict_proba`: each member's second probability (two classes: `[1 - p, p]`), divided by the row's sum unless it is 0 (then NaN with `"zero_sum": "nan"`). `decision_function`: each member's score |
| `OneVsOneClassifier` | `response` (as `OneVsRestClassifier`), `estimators` (one binary classifier per pair of classes `i < j`, in order, named `"i vs j"`, fitted on 0 for class `i` and 1 for class `j`) | `decision_function`, scikit-learn's `_ovr_decision_function`: for each member in order, its `predict` adds a vote to `i` (0) or `j` (1), and its score is subtracted from `i`'s sum and added to `j`'s; each class's decision is `votes + sum / (3 * (\|sum\| + 1))`. Two classes: class 1's decision only. `predict`: the largest decision, the first on a tie; two classes: class 1 when the decision is above 0 (`decision_function`) or 0.5 |
| `CalibratedClassifierCV` | `method` (`sigmoid`, `isotonic` or `temperature`), `calibrated` (one per fold: `steps`, `response`, `logit`, `classes` (the member's classes as indices into `output.classes`), `calibrators`; for `temperature`, `beta` and, with `predict_proba`, `proba_logits` in place of `calibrators`) | Per fold, the member's `response` (a binary member's second probability only; with `logit`, as scikit-learn 1.10 does for a sigmoid, the probability clipped to `[DBL_EPSILON, 1 - DBL_EPSILON]` then `log(p / (1 - p))`) goes through one calibrator per score: `sigmoid` `{a, b}` gives `expit(-(a * v + b))`; `isotonic` `{x, y, low, high}` clips `v` to `[low, high]` and interpolates linearly as scipy's `interp1d` does. Score `c` sets the probability of class `classes[c]` (plus 1 with two classes). Two classes: `p0 = 1 - p1`; more: divided by their sum (numpy's order), or `1 / n_classes` each when that is 0; values in `(1, 1 + 1e-5]` become 1. `predict_proba` is the mean over folds; `predict` its largest, the first on a tie |

| `FixedThresholdClassifier`, `TunedThresholdClassifierCV` | `estimator` (`{"steps"}`, a binary classifier fitted on the model's labels), `response` (`predict_proba` or `decision_function`), `threshold`, `pos_label` (the positive class's index, 0 or 1) | The score is the positive class's probability, or the decision (times -1 when `pos_label` is 0). `predict`: the positive class when the score is at least `threshold`, else the other. `predict_proba`, `decision_function` and `predict_log_proba` are the estimator's |
| `AdaBoostClassifier` (0.14) | `estimators` (classifiers), `weights` (`estimator_weights_`, one per member), `norm` (`estimator_weights_.sum()`) | SAMME: each member's predicted class scores its weight, every other class `-weight / (n_classes - 1)`; the scores are summed in member order and divided by `norm`. Two classes: `decision_function` is the second class's score minus the first's, and `predict` is the second class when it is above 0; more: the scores, and their largest. `predict_proba`: `softmax([-d/2, d/2])` for two classes, else `softmax(scores / (n_classes - 1))`. The staged methods divide each stage's sum by the running sum of the weights, as scikit-learn's do, so their last stage can differ from the method in the last bits |
| `AdaBoostRegressor` (0.14) | `estimators` (regressors), `weights` | `predict`: the weighted median, as `_get_median_predict`: the members' predictions sorted (equal ones in member order), their weights summed in that order, and the first prediction whose sum reaches half the total. `staged_predict`: the same over the first `i` members |
| `BaggingClassifier`, `BaggingRegressor` (0.14) | `estimators`, each with `features` (`estimators_features_`: the columns it reads, in order) and, for a classifier, `classes` (its classes as indices into `output.classes`, increasing: a bootstrap can miss some); `log_proba` (classifier: `"members"` when the members have `predict_log_proba`, else `"proba"`) | `predict_proba`: per class, the members' probabilities summed (a member without `predict_proba` adds 1 for its predicted class instead), divided by the number of members; `predict`: its largest. `decision_function` (when every member has it and knows every class) and a regressor's `predict`: the members' sum divided by their number. `predict_log_proba`: with `"members"`, the members' log probabilities combined with numpy's `logaddexp` (classes a member lacks stay as they are), minus `log(n_members)`; with `"proba"`, `log(predict_proba)` |
| `MultiOutputClassifier` (0.15) | `estimators` (`[{name, steps}]`, one classifier per output, in order, each fitted on its output's labels: `output.classes[k]`) | `predict`: each estimator's class, side by side; `predict_proba` (when every estimator has it): each estimator's probabilities, one output after another. The exporter also writes a decision tree, random forest, extra trees or k-neighbours classifier fitted on several class columns this way, one copy per output with that output's leaf values or labels, and (from 0.20) `"native": true`, since scikit-learn scores such a model with `accuracy_score`, not a `MultiOutputClassifier`'s `score`. Such a file offers `predict` and `predict_proba` only (and `score`) |
| `OutputCodeClassifier` (0.15) | `response` (as `OneVsRestClassifier`'s), `code_book` (`code_book_`: a row per class, a code per estimator), `estimators` (a binary classifier per code-book column, fitted on its codes) | Each estimator's score (`decision_function`, or `predict_proba`'s second column); `predict` is the class whose `code_book` row is nearest the scores in Euclidean distance, the first on a tie (`pairwise_distances_argmin`). Rows where the nearest two are within rounding of each other are left out of the parity check: scikit-learn's distances go through a matrix product |
| `ClassifierChain`, `RegressorChain` (0.15) | `estimators` (`[{name, steps}]`, in chain order), `order` (`order_`: the output each estimator predicts), and for a classifier `chain_method` (`chain_method_`: `predict`, `predict_proba`, `predict_log_proba` or `decision_function`) and `values` (per output, in output order, its classes as numbers) | Each estimator reads the row followed by the earlier estimators' values, as `_BaseChain._get_predictions` stacks them: their predictions (a classifier's class as its number in `values`), or with another `chain_method` their binary positive-class probability, log probability or decision value. Outputs come back in output order. `ClassifierChain` (`output.classes` per output): `predict` a class per output; `predict_proba` and `decision_function` (every estimator binary and having it) one value per output, the positive class's; `predict_log_proba` the log of `predict_proba`. `RegressorChain` (`output.targets`): a value per target |
| `MultiOutputRegressor` | `estimators` (`[{name, steps}]`, one single-target regressor per target, in order) | `predict`: each estimator's prediction, side by side. The exporter also writes a linear model, tree or forest fitted on several targets (`n_outputs_` above 1) this way, one copy per target holding that target's coefficients or leaf values: each target's arithmetic is independent, so the outputs are the same |
| `TransformedTargetRegressor` | `regressor` (`{"steps"}`), `inverse` (operations in order: `{"op": "add" \| "subtract" \| "multiply" \| "divide", "value"}`, or `{"op": "exp" \| "expm1" \| "exp2" \| "square" \| "sqrt" \| "log" \| "log1p"}`) | `predict`: the regressor's prediction, then each operation. The exporter writes `inverse_func` (a numpy function; none is `[]`) or the target scaler's `inverse_transform` in its own order (`StandardScaler`: multiply by `scale_`, add `mean_`; `MinMaxScaler`: subtract `min_`, divide by `scale_`) |

`CalibratedClassifierCV` with `temperature` (scikit-learn 1.8 and later)
turns each fold's scores into logits: a binary decision `d` gives `[-d, d]`,
and other decisions are used as they are. A probability `p` (with two classes, `[1 - p1, p1]`) gives
`log(p + 1e-12)` with `proba_logits` `"log"` (scikit-learn 1.8, 1.9),
or, with `"multinomial"` (1.10), `p` clipped to
`[DBL_EPSILON, 1 - DBL_EPSILON]` and then `log(p / gmean(p))`. The fold's
probabilities are `softmax(beta * logits)`. A fold lists every class.

Ensembles match scikit-learn within the tolerance; `scale` is the largest
of the members' and the final estimator's. For `CalibratedClassifierCV` it
is a member's scale times its steepest calibrator (`|a|`, or the largest
slope between isotonic thresholds), times `1 / (p (1 - p))` where a logit
reads the probability `p`: near 0 or 1 a logit turns a last-bit
difference into a large one, so scikit-learn's own value is uncertain
there. Output column names follow
scikit-learn's `get_feature_names_out` (`votingclassifier_lr0`, ...).

### Clustering

| `type` | Parameters | Output |
| --- | --- | --- |
| `KMeans`, `MiniBatchKMeans` | `centers` (`cluster_centers_`, one row per cluster), `center_norms` (their squared norms, as scikit-learn's `row_norms(centers, squared=True)` gives them) | `predict`: the cluster `k` with the smallest `center_norms[k] + -2 * sum(x * centers[k])`, the first on a tie. `transform`: per cluster, `sqrt(max(0, -2 * sum(x * centers[k]) + sum(x * x) + center_norms[k]))`, scikit-learn's `euclidean_distances` |
| `AffinityPropagation`, `MeanShift` (0.20) | `centers`, `center_norms`, as `KMeans` | `predict` as `KMeans`'s (scikit-learn's `pairwise_distances_argmin`); no `transform` |
| `Birch` (0.20) | `centers` (`subcluster_centers_`), `center_norms` (`_subcluster_norms`), optional `labels` (`subcluster_labels_`, each subcluster's cluster; absent when it is the subcluster's own number) | `predict`: `labels[k]` of the subcluster `KMeans`'s `predict` picks. `transform`: the distance to each subcluster, as `KMeans` |
| `BisectingKMeans` (0.20) | `centers`, `center_norms` (`cluster_centers_`, for `transform`, as `KMeans`); its bisection tree as node arrays, breadth first: `left`, `right` (a node's children, after it; -1 at a leaf), `label` (a leaf's cluster, -1 elsewhere), `node_centers` (each node's centre plus the training mean, as scikit-learn adds it), `node_center_norms` | `predict`: from node 0, to the child `c` with the smaller `node_center_norms[c] + -2 * sum(x * node_centers[c])` (the left on a tie) until a leaf, then its `label`. `transform` as `KMeans` |

scikit-learn computes both through BLAS, so they match within the tolerance
below. A predicted cluster that differs from scikit-learn's passes when the
two clusters' values are tied within the tolerance, as a classifier's label
does. For a distance `d`, `scale` is the size of its terms (`sum(x * x)`,
`center_norms[k]` and `2 * sum |x * centers[k]|`) divided by `d` (at least
`sqrt(DBL_EPSILON)` times the square root of that size), because `d` is the
square root of a sum of those terms.

### Probabilistic models

From 0.19. scikit-learn computes them through BLAS or (`KernelDensity`) a
tree's own summation order, so they match within the
[parity tolerance](#parity), `scale` being the size of the terms behind
each value (for a log probability, of its squared distance, log
determinant and log weight). They refuse NaN and infinities.

| `type` | Parameters | Output |
| --- | --- | --- |
| `GaussianMixture`, `BayesianGaussianMixture` (task `clustering`) | `covariance_type` (`"full"`, `"tied"`, `"diag"`, `"spherical"`), `means` (`means_`), `precisions_cholesky` (`precisions_cholesky_`: per component a matrix (`"full"`), one matrix (`"tied"`), per component a value per column (`"diag"`) or a value (`"spherical"`)), `log_weights` (`GaussianMixture`: `log(weights_)`; `BayesianGaussianMixture`: `_estimate_log_weights()` plus its own terms, `-0.5 * d * log(degrees_of_freedom_) + 0.5 * (d * log 2 + sum over j < d of digamma(0.5 * (degrees_of_freedom_ - j)) - d / mean_precision_)`) | Per component `k`, `w[k] = -0.5 * (d * log(2 pi) + sum(((x - means[k]) @ P)^2)) + log det P + log_weights[k]`, `P` its precision Cholesky factor (a `"diag"` factor is a diagonal matrix, a `"spherical"` one that value times the identity; `log det P` the sum of the logs of its diagonal). `predict`: the `k` with the largest `w[k]`, the first on a tie. `score_samples`: `logsumexp(w)`. `predict_proba`: `exp(w[k] - logsumexp(w))` |
| `QuadraticDiscriminantAnalysis` | `means` (`means_`), `rotations` (`rotations_`: per class a matrix of `d` rows), `scalings` (`scalings_`: per class, positive; the exporter refuses a zero, where scikit-learn's scores are infinite), `priors` (`priors_`) | Per class, `s[k] = -0.5 * (sum(((x - means[k]) @ (rotations[k] * scalings[k] ** -0.5))^2) + sum(log(scalings[k]))) + log(priors[k])`. `predict`: the largest. `decision_function`: `s`, or `s[1] - s[0]` for two classes. `predict_log_proba`: `s - max(s) - log(sum(exp(s - max(s))))`; `predict_proba` its `exp` |
| `EllipticEnvelope` (task `anomaly_detection`) | `location` (`location_`), `precision` (`get_precision()`), `offset` (`offset_`) | `score_samples` = `-(x - location) @ precision @ (x - location)`, minus the squared Mahalanobis distance. `decision_function` = `score_samples - offset`. `predict`: 1 where the decision is 0 or above, else -1 (a row whose decision is 0 within the tolerance isn't compared) |
| `EmpiricalCovariance`, `ShrunkCovariance`, `LedoitWolf`, `OAS`, `MinCovDet`, `GraphicalLasso`, `GraphicalLassoCV` (task `covariance`) | `location` (`location_`), `precision` (`get_precision()`) | `mahalanobis` = `(x - location) @ precision @ (x - location)`, the squared Mahalanobis distance. `EllipticEnvelope` has it too |
| `KernelRidge` | the [kernel fields](#kernel-maps-and-approximations) (`kernel`, `gamma` (scikit-learn's default `1 / n_features` where `None`), `degree`, `coef0`, `points` (`X_fit_`)), `dual_coef` (`dual_coef_`: a row per point, a value per target) | `predict`: per target, `sum(K[i] * dual_coef[i][t])` |
| `KernelDensity` (task `density`) | `kernel` (`"gaussian"`, `"tophat"`, `"epanechnikov"`, `"exponential"`, `"linear"`, `"cosine"`), `bandwidth` (`bandwidth_`), `metric` (`"euclidean"`, `"manhattan"`, `"chebyshev"`, `"minkowski"` with `p`), `tree` (optional, from 0.19: `"kd_tree"` or `"ball_tree"`, the tree scikit-learn summed with), `points` (the tree's data, at most 2^20 rows), `weights` (`sample_weight`, or `null`). The exporter refuses `rtol` or `atol` other than 0, where the tree stops at that tolerance | `score_samples`: `log(sum(weights[i] * K(dist(x, points[i]))))` (a log-sum-exp of the log kernels) plus scikit-learn's `_log_kernel_norm(bandwidth, d, kernel)` minus `log(N)`, `N` the number of points or the sum of the weights. The log kernels, for `h` the bandwidth: `"gaussian"` `-0.5 * dist^2 / h^2`, `"exponential"` `-dist / h`, and for `dist < h` (else `-inf`): `"tophat"` 0, `"epanechnikov"` `log(1 - dist^2 / h^2)`, `"linear"` `log(1 - dist / h)`, `"cosine"` `log(cos(0.5 * pi * dist / h))`. scikit-learn's cosine norm is NaN in 4 or more dimensions where its series goes negative, and so is the runtime's. A row with a point at distance `h` from a compact kernel isn't compared. Nor is a row far from the data: scikit-learn's tree starts from the bounds of its root (a box around the points, or a ball around their mean) and subtracts them as it descends, so its sum carries an error of about the root's upper bound times the machine epsilon; where the density is below `e^-12` of that bound (the kernel at the root's nearest edge, times the weights), scikit-learn's value is no longer within the tolerance of the exact sum, which the runtime gives. Without `tree` the nearer of the two roots is taken |
| `LabelPropagation`, `LabelSpreading` | `kernel` (`"rbf"`: the [kernel fields](#kernel-maps-and-approximations), `points` `X_`; `"knn"`: the [neighbour fields](#nearest-neighbours) of its `NearestNeighbors`, `points`, `metric`, `n_neighbors`), `label_distributions` (`label_distributions_`: a row per point, a value per class) | `predict_proba`: `"rbf"` sums `K[i] * label_distributions[i]`, `"knn"` the `label_distributions` rows of the `n_neighbors` nearest points (a row tied at the cut-off isn't compared); then each divided by their sum. `predict`: the largest |

### Gaussian processes

From 0.19. scikit-learn computes them through BLAS and LAPACK (a triangular
solve), so they match within the [parity tolerance](#parity), `scale`
being the size of the terms behind each value: of the kernel values and
`alpha` for `predict`, and of the solve's terms for the variance.

A `kernel` is an object with a `kind`, as scikit-learn's kernel objects
nest:

| `kind` | Fields | `k(x, y)` |
| --- | --- | --- |
| `sum`, `product` | `k1`, `k2` (kernels) | `k1 + k2`, `k1 * k2` |
| `exponentiation` | `kernel`, `exponent` | `kernel ** exponent` |
| `constant` | `constant_value` | the constant |
| `white` | `noise_level` | `noise_level` for a row with itself (a call's own rows, `k(X)`'s diagonal), else 0 |
| `dot_product` | `sigma_0` | `x . y + sigma_0^2` |
| `rbf` | `length_scale` (1 value, or one per column) | `exp(-0.5 d^2)`, `d` the distance between `x / l` and `y / l` |
| `matern` | `length_scale` (as `rbf`), `nu` (0.5, 1.5, 2.5, or `null` for infinity; the exporter refuses others, which need a Bessel function) | 0.5: `exp(-d)`; 1.5: `(1 + sqrt(3) d) exp(-sqrt(3) d)`; 2.5: `(1 + sqrt(5) d + 5 d^2 / 3) exp(-sqrt(5) d)`; infinity: `exp(-d^2 / 2)` |
| `rational_quadratic` | `length_scale` (1 value), `alpha` | `(1 + |x - y|^2 / (2 alpha l^2)) ^ -alpha` |
| `exp_sine_squared` | `length_scale` (1 value), `periodicity` | `exp(-2 (sin(pi |x - y| / periodicity) / l)^2)` |

| `type` | Parameters | Output |
| --- | --- | --- |
| `GaussianProcessRegressor` | `kernel` (`kernel_`), `points` (`X_train_`, at most 2^16 rows), `alpha` (`alpha_`: per point, a value per target), `L` (`L_`'s lower triangle: row `i` has `i + 1` values), `y_mean`, `y_std` (`_y_train_mean`, `_y_train_std`, per target) | `predict` = `y_std * (K @ alpha) + y_mean`, `K` the row's kernel values with `points`. `predict_std`: `v = L^-1 K` (forward substitution), `var = k(x, x) - |v|^2` (0 if below), `sqrt(var * y_std^2)`. `predict_cov` for rows `i` and `j`: `(k(x_i, x_j) - v_i . v_j) * y_std^2` |
| `GaussianProcessClassifier` (Laplace) | `estimators`: one binary model for two classes, or one per class (`multi_class="one_vs_rest"`; the exporter refuses `one_vs_one`, which has no `predict_proba`), each with `kernel`, `points`, `f_weights` (`y_train_ - pi_`), `W_sr` (`W_sr_`), `L` (`L_`'s lower triangle) | Per binary model: `f = K @ f_weights`, `v = L^-1 (W_sr * K)`, `var = k(x, x) - |v|^2`, then scikit-learn's approximation of the logistic by five error functions. Two classes: `predict` is the second class where `f > 0`, `predict_proba` `[1 - p, p]`. More: each class's `p`, normalized; `predict` is the last class with the largest. A row whose variance is 0 within the tolerance isn't compared |

scikit-learn's `GaussianProcessClassifier.predict_proba` solves with the
whole of `L_` (`scipy.linalg.solve`), but only its lower triangle is the
Cholesky factor. SciPy 1.18's `cholesky(lower=True)` leaves other values
above the diagonal from 33 points up, and they change scikit-learn's
probabilities, often to NaN. The runtime solves with the lower triangle;
the exporter scores a sample on a copy whose `L_` has zeros above it.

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
[Nearest neighbours](#nearest-neighbours)) isn't compared. `selfTest()`, the C++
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
[projections](#projections) and the [kernel maps and approximations](#kernel-maps-and-approximations)
(but `FeatureAgglomeration`) (scikit-learn multiplies through BLAS, whose summation order depends on the
library and CPU), and the [neighbour graphs and manifold embeddings](#neighbour-graphs-and-manifold-embeddings).
Those match within the tolerance above, as does any
pipeline that contains one. For the projections, `scale` is the size of the
terms behind the output, `sum |x * components[i]|` plus `|offset[i]|`,
divided by `scale[i]` when whitening.

The [solver-based transforms](#solver-based-transforms) (0.18) match
within the **solver tolerance**: `scale` is `1e6` times the row's largest
output, so a value may differ by `1e-6` of it. The runtime repeats
scikit-learn's iterations, so the outputs usually agree much more closely
(the fixtures agree within `1e-10`); the margin is for a BLAS whose
rounding carries further through the iterations. The answer is
scikit-learn's for the row alone (see the section for `NMF`).

A pipeline of transformers is exported with `transform` only, even where
scikit-learn has more (`PCA.score_samples`). Every other transform listed on this page is exact.

## Compatibility

- A runtime reads every `schema_version` up to its own (`schemaVersion` on
  `globalThis.__learnkit`).
- Version 2 adds [packed arrays](#packed-arrays) (react-native-learnkit 0.8).
  The exporter writes 2 only for a file that has one, so other files still
  load in 0.7 and earlier.
- Version 3 adds classifiers with several outputs (`output.classes` a list
  per output; react-native-learnkit 0.15). The exporter writes 3 only for
  such a file.
- Version 4 adds a `ColumnTransformer` transformer's `weight`
  (react-native-learnkit 0.16): an older runtime would ignore the field and
  give unweighted outputs. The exporter writes 4 only for such a file.
- Adding an optional field doesn't change the version. Changing the meaning of
  a field, or adding a required one, does. A new step kind doesn't: an older
  runtime refuses a file with a step it doesn't know and names the step.
- To change the version, update `kSchemaVersion` in `cpp/Model.h`,
  `SCHEMA_VERSION` in `python/learnkit_export/_format.py`, and this page.
