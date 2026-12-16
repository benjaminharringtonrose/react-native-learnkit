---
title: Model file format
group: Reference
---

# Model file format (`.lk.json`, schema version 1)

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
| `schema_version` | integer | yes | Version of this spec. The runtime refuses a file newer than it reads |
| `exporter_version` | string | yes | `learnkit-export` version that wrote the file |
| `sklearn_version` | string | yes | scikit-learn version the model was fitted with |
| `input.features` | array | yes | One entry per input column, in order: `name` (unique, from `feature_names_in_`, or `x0`, `x1`, ... for array input) and `type` (`"number"`; `"category"` arrives with the encoders in M3, and this runtime refuses it) |
| `steps` | array | yes | Pipeline steps in order, at least one: any number of transformers, then at most one final estimator. Each is `{ "type": <sklearn class name>, ...fitted parameters }` ([Steps](#steps)). A nested `Pipeline` is flattened |
| `output.task` | string | yes | `classification`, `regression`, `anomaly_detection` or `transform`. It must agree with the final step: a classifier, a regressor, an anomaly detector (`IsolationForest`), or none (`transform`) |
| `output.classes` | array | classifiers only | `classes_` of the final estimator, strings or numbers |
| `output.methods` | array | yes | Methods the model supports: any of `predict`, `predict_proba`, `decision_function`, `transform`, `score_samples`, `apply`. The runtime refuses a file that lists a method it can't compute for the model |
| `sample` | object | no | Parity sample: `inputs` (rows keyed by feature name, every feature present, `null` for missing) and `outputs` (one array per method, one entry per input row, shaped as sklearn returns them; an entry may be nested, as `GradientBoosting*.apply`'s stages × trees, and is read in row-major order). `selfTest()` runs it |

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

## Steps

Each step lists its fitted parameters below, with the formula the runtime
applies to a row `x`. Arrays marked *per column* hold one value per column the
step receives; the runtime checks their lengths. The formulas repeat
scikit-learn's own operations in the same order, so transformer outputs are
bit-identical to sklearn's.

### Transformers

| `type` | Parameters | Transform |
| --- | --- | --- |
| `StandardScaler` | `mean` (per column, or `null` when `with_mean=False`), `scale` (per column, or `null` when `with_std=False`) | `x = x - mean`, then `x = x / scale` |
| `MinMaxScaler` | `scale`, `min` (per column), `clip` (`[low, high]` = `feature_range` when `clip=True`, else `null`) | `x = x * scale`, then `x = x + min`, then clipped to `[low, high]` |
| `MaxAbsScaler` | `scale` (per column), `clip` (boolean; sklearn 1.9 and later) | `x = x / scale`, then clipped to `[-1, 1]` when `clip` |
| `RobustScaler` | `center` (per column, or `null` when `with_centering=False`), `scale` (per column, or `null` when `with_scaling=False`) | `x = x - center`, then `x = x / scale` |
| `SimpleImputer` | `missing_values` (a number, or `null` for NaN), `statistics` (per column), `keep_empty_features` (boolean), `indicator` (column indices from `indicator_.features_` when `add_indicator=True`, else `null`) | A missing value becomes its column's statistic. Columns whose statistic is `null` are dropped unless `keep_empty_features`. Then one column per `indicator` entry is appended: 1 where that input column was missing, else 0 |

Scalers pass NaN through, as sklearn does. `SimpleImputer` with numeric
`missing_values` refuses NaN, as sklearn does. Only numeric columns are
supported until the encoders land (M3).

### Linear estimators

Every linear estimator computes `decision_k = sum_j coef[k][j] * x[j] + intercept[k]`.
sklearn sums through BLAS in an order of its own, so decisions match it
within the [parity tolerance](#parity), not bit for bit.

| `type` | Parameters | Methods |
| --- | --- | --- |
| `LinearRegression`, `Ridge`, `Lasso`, `ElasticNet`, `SGDRegressor` | `coef` (per column), `intercept` (number) | `predict` = the decision. Multi-output regressors are refused by the exporter |
| `LogisticRegression`, `SGDClassifier`, `LinearSVC` | `coef` (one row of per-column values for two classes, else one row per class), `intercept` (one per row), `proba` (optional, below) | `decision_function` = the decisions (one number per row for two classes). `predict`: `classes[1]` when the decision is above 0 for two classes, else the class with the largest decision (the first on a tie). `predict_proba` when `proba` is present |

`proba` says how decisions become probabilities:

| `proba` | Used for | Probabilities |
| --- | --- | --- |
| `"logistic"` | `LogisticRegression` with two classes or one-vs-rest; `SGDClassifier(loss="log_loss")` | Two classes: `p = 1 / (1 + exp(-d))`, giving `[1 - p, p]`. More: `1 / (1 + exp(-d_k))` per class, divided by their sum (a sum of 0 gives uniform probabilities) |
| `"softmax"` | multinomial `LogisticRegression` | `exp(d_k - max d) / sum`. A two-class model with one decision `d` uses `[-d, d]` |
| `"modified_huber"` | `SGDClassifier(loss="modified_huber")` | `(clip(d, -1, 1) + 1) / 2`; two classes give `[1 - p, p]`, more are divided by their sum as for `"logistic"` |

`LinearSVC` and `SGDClassifier` with other losses have no `proba` and no
`predict_proba`.

### Trees

Every tree model holds its trees in sklearn's own node numbering, so `apply`
reports sklearn's leaf ids. A tree is an object of arrays with one entry per
node:

| Field | Meaning |
| --- | --- |
| `children_left`, `children_right` | Child node indices, `-1` for a leaf. Children come after their parent |
| `feature` | Split column (an index into the step's input columns), `-2` for a leaf |
| `threshold` | Split threshold: a number, or `"inf"`/`"-inf"`. Leaves hold `-2` |
| `missing_go_to_left` | `1` if NaN goes left at this split, else `0` |
| `value` | `width` numbers per node, node after node; only leaves are read, so the exporter writes `0` for the others |

A row walks from node 0: NaN goes where `missing_go_to_left` says; any other
value goes left when `x <= threshold`. Every tree model also has
`accepts_missing` and `accepts_infinite` (booleans): which inputs the fitted
model takes, as the exporter found by asking it. The runtime refuses the
others, naming the row, column and step.

`DecisionTree*`, `RandomForest*`, `ExtraTrees*`, `GradientBoosting*` and
`IsolationForest` cast their input to float32 before the walk, as sklearn
does; a value whose magnitude is too large for a float32 counts as infinite.
`HistGradientBoosting*` compares in float64.

| `type` | Parameters | Methods |
| --- | --- | --- |
| `DecisionTreeClassifier`, `RandomForestClassifier`, `ExtraTreesClassifier` | `trees` (one tree for a `DecisionTree*`); `value` width = number of classes, each leaf the class fractions | `predict_proba` = the leaf values summed tree by tree, then divided by the number of trees. `predict` = the class with the largest probability (the first on a tie). `apply` = the leaf id per tree |
| `DecisionTreeRegressor`, `RandomForestRegressor`, `ExtraTreesRegressor` | `trees`; `value` width 1 | `predict` = the sum of the leaf values divided by the number of trees. `apply` as above |
| `GradientBoostingClassifier`, `GradientBoostingRegressor` | `init` (the init estimator's raw prediction, one per output), `learning_rate`, `trees` (one array per stage, of `K` trees: `K` = number of classes for more than two, else 1); `proba` for classifiers | raw `r_k = init_k`, then for each stage and `k`: `r_k += learning_rate * leaf`. NaN always goes right (`missing_go_to_left` is 0) |
| `HistGradientBoostingClassifier`, `HistGradientBoostingRegressor` | `baseline` (`_baseline_prediction`, one per output), `trees` (one array per iteration, `K` trees as above); `proba` for classifiers, `link` (`"identity"` or `"log"`) for regressors | raw `r_k = 0 + baseline_k`, then `r_k += leaf` per iteration. Regressor `predict` = `r` or `exp(r)` per `link`. No `apply` |
| `IsolationForest` | `trees` (`value` = the depth term per node, `(path length + average path length) - 1`), `features` (per tree, the columns it uses, or `null` for all), `denominator` (`n_estimators * average path length of max_samples`), `offset` | `score_samples = -(2 ** -(sum of depth terms / denominator))` (the ratio is 1 when `denominator` is 0); `decision_function = score_samples - offset`; `predict` = -1 where the decision is below 0, else 1 |

Boosting classifiers: `decision_function` = the raw scores (one per row for
two classes). `predict`: for two classes `classes[1]` when `r >= 0`
(`GradientBoosting*`) or `r > 0` (`HistGradientBoosting*`); else the class
with the largest score. `proba` is `"logistic"` (`[1 - p, p]` with
`p = 1 / (1 + exp(-r))`), `"exponential"` (the same with `exp(-2r)`, for
`loss="exponential"`) or `"softmax"` (as for the linear models).

Categorical splits (`HistGradientBoosting*` with `categorical_features`, and
tree splits on categories) arrive with the encoders in M3; the exporter
refuses them. So does a `GradientBoosting*` with a custom `init` estimator.

## Parity

Outputs match scikit-learn's when, for every value,
`|expected - actual| <= 1e-9 * max(|expected|, |actual|) + 1e-12 * scale`,
where `scale` is the size of the terms the final estimator sums for that row
(for a linear model, the largest over outputs of `|intercept| + sum |coef * x|`;
for a boosting model, of `|init| + sum |leaf term|` over the leaves the row
reaches; for a forest regressor, `sum |leaf|`) and 1 for transforms and
probabilities averaged from trees. Labels must match exactly, except where the decisions
of the two classes are equal within that tolerance. `selfTest()`, the C++
tests and the parity fixtures (`test/fixtures`) all use this rule.

## Compatibility

- A runtime reads every `schema_version` up to its own (`schemaVersion` on
  `globalThis.__learnkit`).
- Adding an optional field doesn't change the version. Changing the meaning of
  a field, or adding a required one, does. A new step kind doesn't: an older
  runtime refuses a file with a step it doesn't know and names the step.
- To change the version, update `kSchemaVersion` in `cpp/Model.h`,
  `SCHEMA_VERSION` in `python/learnkit_export/_format.py`, and this page.
