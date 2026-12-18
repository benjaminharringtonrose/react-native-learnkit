---
title: Predicting
group: Guides
---

# Predicting

Each scikit-learn method the model has is a camel-cased method in JavaScript: `predict`, `predictProba`, `predictLogProba`, `decisionFunction`, `transform`, `scoreSamples`, `apply` and `mahalanobis`. Each takes rows in one of two shapes, and has an `*Async` form (see [Async and threads](async-and-threads.md)).

## Input shapes

**Row objects** are the usual shape. Each row has every feature by its name in `model.featureNames`. Numbers go to number features, strings to category features, and `null` is a missing value. Keys that aren't features are ignored, so you can pass a larger object as it is.

```ts
const rows = [
  { plan: 'pro', device: 'ios', tenure_months: 14, monthly_spend: 29.5, support_tickets: 0 },
  { plan: 'free', device: 'web', tenure_months: 2, monthly_spend: null, support_tickets: 3 },
];
model.predict(rows); // ['stay', 'churn']
```

A row without one of the features is an error: `row 1 has no 'monthly_spend' (use null for a missing value)`. A missing value has to be explicit, because a typo in a key name would otherwise score silently as missing.

**A `Float64Array`** holds `rows × featureNames.length` numbers in feature order, with `NaN` for missing. It is the fast path for large numeric batches: the sync methods read it in place without a copy, and results come back as a flat `Float64Array`. It can't hold strings, so models with category features take row objects only.

```ts
const matrix = new Float64Array(n * model.featureNames.length); // fill row by row
const probs = model.predictProba(matrix); // n * classes.length values, row-major
```

## One row

`predictOne`, `predictProbaOne` and `transformOne` take a single row object and skip the array:

```ts
model.predictOne(row);      // 'stay'
model.predictProbaOne(row); // [0.31, 0.69]
```

A row takes a few microseconds, so these are fine to call on every keystroke or slider move.

## Outputs

| Method | Row objects give | A `Float64Array` gives |
|---|---|---|
| `predict` | a label per row (from `classes`), or a number for a regressor; `1` / `-1` for `IsolationForest`; an array of `targets` numbers for a multi-output regressor | the same, as an array |
| `predictProba` | an array per row, one probability per class in the order of `classes` | `rows × classes.length` values |
| `predictLogProba` | as `predictProba`, with the log of each probability | `rows × classes.length` values |
| `predictJointLogProba` | as `predictProba`, with each class's joint log likelihood (naive Bayes) | `rows × classes.length` values |
| `decisionFunction` | a number per row for a binary classifier or an `IsolationForest`; an array per row (one per class) otherwise | `rows × width` values |
| `transform` | an array per row: numbers, and strings (or `null`) in string columns | `rows × width` values |
| `inverseTransform` | takes rows of `transform` output (arrays of numbers); gives a row object per row, keyed by feature name | `rows × featureNames.length` values (no category features) |
| `scoreSamples` | a number per row | `rows` values |
| `mahalanobis` | a number per row: the squared Mahalanobis distance (covariance estimators, `EllipticEnvelope`) | `rows` values |
| `apply` | an array per row: the leaf index in each tree | `rows × trees` values |
| `decisionPath` | an array per row with one array per tree: the node ids from the root to the leaf | the same arrays |
| `kneighbors` | `{ distances, indices }`: an array of `n_neighbors` per row each | the same |
| `radiusNeighbors` | `{ distances, indices }`: an array per row each, of the points within the radius | the same |
| `stagedPredict`, `stagedPredictProba`, `stagedDecisionFunction` | an array per row, an entry per boosting stage: `predict`'s, `predictProba`'s or `decisionFunction`'s answer after that stage | the same arrays |

A multi-output regressor (`targets` above 1) predicts several values per row. TypeScript can't know that from the file, so name the type: `model.predict<number[]>(rows)` gives `number[][]`, and `predictOne<number[]>(row)` gives `number[]`.

A classifier with several outputs (`MultiOutputClassifier`, or a tree, forest or k-neighbours classifier fitted on several class columns) has `outputClasses`, each output's classes, in place of `classes`. `predict<string[]>(rows)` gives a label per output for each row. `predictProba` gives each output's probabilities one after another, where scikit-learn gives a list of arrays: the first `outputClasses[0].length` values are the first output's. A `ClassifierChain`'s outputs are binary, and so are a multilabel model's (a `OneVsRestClassifier` or `MLPClassifier` fitted on a 0/1 column per label): their `predictProba` gives one value per output, the positive class's probability, as scikit-learn's does.

A multilabel model exported with its `MultiLabelBinarizer` names its outputs in `outputNames`, so the labels a row has are the names where `predict` gives 1:

```ts
const flags = model.predictOne<number[]>(row);
const tags = model.outputNames!.filter((_, k) => flags[k] === 1);
```

```ts
const [plan, risk] = model.predictOne<string[]>(row);
const p = model.predictProbaOne(row);
const planProba = p.slice(0, model.outputClasses![0].length);
```

The shapes follow scikit-learn. Calling a method the model doesn't have throws, naming the methods it does have: `this model has no predict_proba (it supports: predict, decision_function)`.

## Uncertainty: `returnStd` and `returnCov`

A Gaussian process regressor, `BayesianRidge` and `ARDRegression` give a
standard deviation with each prediction, as scikit-learn's
`predict(X, return_std=True)`:

```ts
const { mean, std } = model.predict(rows, { returnStd: true });
// mean[i] ± 2 * std[i]
```

A Gaussian process regressor also gives the covariance between the rows of
a call, as `predict(X, return_cov=True)`: `cov[i][j]` for rows `i` and `j`
(`cov[i][j][t]` per target for several targets: type it as
`predict<number[], number[][][]>(rows, { returnCov: true })`). It depends on
every row passed, so an async call computes it in one piece rather than in
chunks.

```ts
const { mean, cov } = await model.predictAsync(rows, { returnCov: true });
```

`std` has the shape of the predictions: a number per row, or an array of
`targets` numbers. Ask for one of the two at a time, as scikit-learn
requires. A model without them throws ("this model has no predict_std").

## `predictLogProba`

`predictLogProba` is scikit-learn's `predict_log_proba`, on the models where scikit-learn has it: `LogisticRegression`, `SGDClassifier` (with a loss that gives probabilities), the decision trees and forests, `GradientBoostingClassifier`, `AdaBoostClassifier`, `BaggingClassifier`, `NearestCentroid`, `MLPClassifier`, `SVC` and `NuSVC` (with `probability=True`), and the naive Bayes models. `model.methods` lists `predict_log_proba` when the model has it, whichever exporter version wrote the file: the runtime offers it from the model's final step, and files don't list it.

It is computed as scikit-learn computes it: the log of `predictProba`, so a probability of 0 gives `-Infinity`, as in numpy; for naive Bayes, the joint log likelihood minus its log-sum-exp, so a tiny probability keeps its log (say `-812.4`) where `Math.log(predictProba)` would give `-Infinity`.

## `predictJointLogProba`

`predictJointLogProba` is scikit-learn's `predict_joint_log_proba` (0.14), on the naive Bayes models: each class's joint log likelihood, log P(x, class), the number `predictLogProba` normalizes. It is offered after any other steps too, where scikit-learn's `Pipeline` doesn't pass it on, and, like `predictLogProba`, files don't list it.

## `decisionPath`

`decisionPath` is scikit-learn's `decision_path`, for a model that ends in a decision tree, a random forest or extra trees (after any preprocessing). For each row it gives one array per tree: the nodes the row visits, in scikit-learn's node numbering, from the root (0) to the leaf `apply` gives. Use it to explain a prediction: read each node's feature and threshold from the model file's `trees`, or show how deep a row went.

```ts
const tree = loadModel(treeFile);
tree.decisionPathOne(row);   // [[0, 1, 4, 5]]: one tree, root to leaf
forest.decisionPath(rows);   // [[[0, 2, 3], [0, 1, 7, 8], ...], ...]: per row, per tree
```

scikit-learn returns a sparse indicator matrix (and, for a forest, the column each tree starts at); the arrays hold the same nodes. Like `predictLogProba`, files don't list it, so files from any exporter get it, and `model.methods` lists `decision_path`. scikit-learn has none for gradient boosting or `IsolationForest`, so neither does the runtime. A missing value takes the branch `predict` takes, as in scikit-learn 1.8 and later; scikit-learn 1.6 and 1.7's `decision_path` sent it the other way, so their paths can differ for rows with missing values.

## Staged predictions

`stagedPredict`, `stagedPredictProba` and `stagedDecisionFunction` are scikit-learn's `staged_predict`, `staged_predict_proba` and `staged_decision_function`, for `GradientBoostingClassifier`, `GradientBoostingRegressor`, `HistGradientBoostingClassifier`, `HistGradientBoostingRegressor` and, from 0.14, `AdaBoostClassifier` and `AdaBoostRegressor` (after any preprocessing; the regressors have `stagedPredict` only). For each row they give the answer after each boosting stage, first to last, so the last is what `predict`, `predictProba` or `decisionFunction` gives (for `AdaBoostClassifier`, within the last bits: scikit-learn's staged methods divide by a running sum of the weights). Use them to show how a prediction built up, or to see how many stages a row needs before its answer settles.

```ts
const churn = loadModel(churnFile);           // GradientBoostingClassifier(n_estimators=100)
const steps = churn.stagedPredictProbaOne(row); // 100 arrays of [p(stay), p(churn)]
steps.map((p) => p[1]);                         // the churn probability, stage by stage
```

scikit-learn yields a batch per stage; here each row holds its own stages, as every other method gives a row's answer. A row costs as much as `predict` (the stages are the same additions), but its output is the number of stages times larger, so ask for many rows `*Async`. As with `predictLogProba`, files don't list them, so files from any exporter get them, and `model.methods` lists them.

## `kneighbors`

`kneighbors` is scikit-learn's `kneighbors`, for `KNeighborsClassifier`, `KNeighborsRegressor`, `LocalOutlierFactor` and `NearestNeighbors`, after any preprocessing. For each row it gives the model's `n_neighbors` nearest training points, nearest first, as scikit-learn's pair: their distances, and their indices into the data the model was fitted on. Points at the same distance come in index order.

```ts
const similar = loadModel(productsFile);  // make_pipeline(StandardScaler(), NearestNeighbors(n_neighbors=5))
const { distances, indices } = similar.kneighborsOne(row);
indices.map((i) => productIds[i]);        // the five most similar products, from your own list
```

A `NearestNeighbors` model (task `'neighbors'`) has `kneighbors` and `radiusNeighbors` only; keep the training rows' ids in the app (or in the file's [`metadata`](loading-models.md)) to turn indices into items. The others get it from the runtime, so files from any exporter have it.

Distances are scikit-learn's, except where scikit-learn's own arithmetic is approximate: with `algorithm="brute"` (or when scikit-learn picks it), its Euclidean and cosine distances go through BLAS and can be off in their last digits, by up to about `1e-4` near 0 on unscaled data. The runtime computes them exactly. Its `n_neighbors` is the model's: `kneighbors(X, n_neighbors=...)` and `kneighbors()` without rows (each training point's neighbours but itself) aren't offered.

## `radiusNeighbors`

`radiusNeighbors` is scikit-learn's `radius_neighbors`, for `RadiusNeighborsClassifier`, `RadiusNeighborsRegressor` and `NearestNeighbors`, after any preprocessing. For each row it gives every training point within the model's `radius`, nearest first, as `radius_neighbors(X, sort_results=True)` does: their distances and their indices. A row with no point in range gets two empty arrays.

```ts
const nearby = loadModel(storesFile);  // NearestNeighbors(radius=2.0) on scaled coordinates
const { indices } = nearby.radiusNeighborsOne(here);
indices.map((i) => storeIds[i]);        // every store within the radius, nearest first
```

The radius is the model's (`radius_neighbors(X, radius=...)` isn't offered), and so is the order: scikit-learn's default, `sort_results=False`, lists points in an order that depends on its search algorithm. Distances are as for `kneighbors`; a point right on the radius may fall on the other side of it in scikit-learn's arithmetic. The rows have different lengths, so a large batch costs as much memory as its neighbours.

## `transform`

As in scikit-learn, `transform` belongs to a pipeline that ends in a transformer, such as a preprocessing `ColumnTransformer` exported on its own. Its output names are in `featureNamesOut` and their kinds in `featureTypesOut`. A column of strings (from a `SimpleImputer` on a category column, or a passthrough) keeps its strings, and a string the model never saw passes through as itself.

```ts
const prep = loadModel(churnFeaturesFile);
prep.featureNamesOut;   // ['category__plan_enterprise', ..., 'number__support_tickets']
prep.transformOne(row); // [0, 0, 1, 0, 0, 1, 0, -0.62, 0.04, 1.3]
```

To see what a full model's estimator receives, export its preprocessing separately, as the [example app](example-apps.md) does.

## `inverseTransform`

`inverseTransform` is scikit-learn's `inverse_transform`: it takes rows of `transform` output back to the features. As in scikit-learn, a pipeline has one when every step does: the scalers, `PowerTransformer`, `KBinsDiscretizer`, `PCA`, `IncrementalPCA`, `TruncatedSVD`, the feature selectors, `OneHotEncoder` and `OrdinalEncoder` (without infrequent categories) and `SimpleImputer` (with `add_indicator`). `model.methods` lists `inverse_transform` when the model has it. Like `predictLogProba`, files don't list it, so files from any exporter get it, except a `PCA` exported before 0.11, which lacks the mean it needs.

Its input is what `transform` gives: rows as arrays of `featureNamesOut.length` numbers (`null` or `NaN` for missing), or a `Float64Array`. Rows give row objects keyed by feature name, with a category feature's string (`null` where missing), so the result can go straight back into `predict` or `transform`:

```ts
const scaler = loadModel(scalerFile);
const scaled = scaler.transform(rows);     // [[-0.41, 1.2, ...], ...]
scaler.inverseTransform(scaled);           // [{ age: 41, income: 52000, ... }, ...]
scaler.inverseTransformOne([0, 0, 0]);     // the feature means, as a row
```

A `Float64Array` gives a `Float64Array` of `rows × featureNames.length` values, for a model with no category features (it can't hold their strings: pass rows instead).

Each step's inverse is scikit-learn's ([Methods the runtime adds](model-format.md#methods-the-runtime-adds) has the details). A few things follow from scikit-learn's:

- What a transform loses stays lost: clipped values stay clipped, a `KBinsDiscretizer` bin becomes its centre, a column a selector dropped comes back as 0 (or isn't in the output, for a selector at the start of the pipeline, whose dropped columns aren't features).
- `OneHotEncoder` reads each block's largest column as its category. A block of zeros is the dropped category, or missing for an encoder with `handle_unknown="ignore"`, or an error.
- Values scikit-learn's inverse refuses throw, naming the row, column and step: an infinity, or NaN for the steps that don't take it (`KBinsDiscretizer`, `OneHotEncoder`, `PCA`, `TruncatedSVD`, the selectors), or a bin or code that isn't one.

## `score`

`score(rows, y, { sampleWeight })` is scikit-learn's `score(X, y, sample_weight)` (0.20): one number for the rows, of the kind scikit-learn's model gives. A classifier's is its accuracy, a regressor's R², a Poisson, Gamma or Tweedie regressor's D², k-means' minus its inertia, a Gaussian mixture's mean log-likelihood, `KernelDensity`'s total log-density and a covariance estimator's log-likelihood. `methods` lists `score` where the model has one ([the list](model-format.md#methods-the-runtime-adds)).

```ts
const accuracy = model.score(rows, ['churn', 'stay', 'stay']);
const r2 = regressor.score(rows, [12.5, 3.1, 7.0], { sampleWeight: [1, 2, 1] });
const negInertia = kmeans.score(rows); // a clusterer takes no y
```

`y` holds a label (or value) per row, as `predict` gives them; for several outputs an array per row. A label the model doesn't know counts as wrong. A `Float64Array` `y` holds what `predict` gives for a `Float64Array`: class indices for a classifier (-1 for an unknown label), `targets` values per row. Leave `y` out where scikit-learn's `score` takes none (the clusterers, the density and covariance models). `sampleWeight` is scikit-learn's `sample_weight` where its `score` takes one (classifiers, regressors, k-means).

The score is over every row of the call, so it isn't split into per-row calls; `scoreAsync` computes it off the JS thread.

## Model information

| Property | |
|---|---|
| `task` | `'classification'`, `'regression'`, `'anomaly_detection'`, `'transform'`, `'clustering'`, `'neighbors'`, `'density'` or `'covariance'` |
| `classes` | class labels, for classifiers |
| `featureNames`, `featureTypes` | the input columns, and `'number'` or `'category'` for each |
| `featureCategories` | the strings each category feature knows, by name: handy for pickers |
| `optionalFeatures` | features a row may leave out, for a model fitted on dicts (`DictVectorizer`) |
| `featureNamesOut`, `featureTypesOut` | `transform` output columns |
| `steps` | the pipeline's step types, for example `['ColumnTransformer', 'RandomForestClassifier']` |
| `methods` | the scikit-learn methods the model has |
| `sklearnVersion`, `exporterVersion` | what the file was written with |
| `hasSample` | whether `selfTest()` can run |

## Errors

Input errors throw (or reject, for async calls) with the row, the feature and, for values a step can't take, the step:

- `row 0: 'plan' must be a string or null (got a number)`
- `row 3: 'tenure_months' is missing (null or NaN), and step 1 (LinearRegression) doesn't accept missing values; add a SimpleImputer before it`
- `row 0: 'amount' is infinite; step 0 (StandardScaler) needs finite values`

Which steps take missing values is on [Categories and missing values](categories-and-missing.md).
