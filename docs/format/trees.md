---
title: Trees
group: Model format
---

# Trees

Decision trees, forests, gradient boosting and the other tree ensembles scikit-learn fits. Each step
lists its fields, then what the runtime computes from them; the rules every step follows are under
[Steps](../model-format.md#steps).

## Trees

A tree model with categorical features (`categorical_features` in
`HistGradientBoosting*`, and from scikit-learn 1.10 in `DecisionTree*`,
`RandomForest*` and `ExtraTrees*`) encodes them with an internal
`ColumnTransformer` (its `_preprocessor` in scikit-learn). Its step carries it as
`preprocessor`, a [`ColumnTransformer`](encoders.md#columntransformer) step object,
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

### `DecisionTreeClassifier`, `ExtraTreeClassifier`, `RandomForestClassifier`, `ExtraTreesClassifier`

- `trees` (one tree for a `DecisionTree*` or `ExtraTree*`), `value` width = number of classes, each
  leaf the class fractions

**Methods:** `predict_proba` = the leaf values summed tree by tree, then divided by the number of
trees. `predict` = the class with the largest probability (the first on a tie). `apply` = the leaf
id per tree.

### `DecisionTreeRegressor`, `ExtraTreeRegressor`, `RandomForestRegressor`, `ExtraTreesRegressor`

- `trees`, `value` width 1

**Methods:** `predict` = the sum of the leaf values divided by the number of trees. `apply` as
above.

### `GradientBoostingClassifier`, `GradientBoostingRegressor`

- `init` (the init estimator's raw prediction, one per output), `learning_rate`
- or, from 0.22, for an `init` estimator: `init_estimator` (`{"steps"}`, a single supported
  estimator, fitted and run by scikit-learn on float32 rows, so the step has `"fit_dtype":
  "float32"`) and `init_link` (instead of `init`): `"identity"` (a regressor: its `predict`),
  `"logit"` (two classes: `logit(p1)` of its `predict_proba`, clipped to `[eps, 1 - eps]` with
  float32's `eps`), `"half_logit"` (`loss="exponential"`: half that) or `"multinomial"` (more
  classes: `log(p_k / gmean(p))`, `p` clipped the same way). `logit` is scipy's, with its `log1p`
  form between 0.3 and 0.65
- `trees` (one array per stage, of `K` trees: `K` = number of classes for more than two, else 1),
  `proba` for classifiers

**Methods:** raw `r_k = init_k`, then for each stage and `k`: `r_k += learning_rate * leaf`. NaN
always goes right (`missing_go_to_left` is 0).

### `HistGradientBoostingClassifier`, `HistGradientBoostingRegressor`

- `baseline` (`_baseline_prediction`, one per output)
- `trees` (one array per iteration, `K` trees as above)
- `known_categories` (`null`, or per column `null` or the category codes it saw in fitting: at a
  categorical split, a code outside them goes where NaN goes), `proba` for classifiers
- `link` (`"identity"` or `"log"`) for regressors

**Methods:** raw `r_k = 0 + baseline_k`, then `r_k += leaf` per iteration. Regressor `predict` = `r`
or `exp(r)` per `link`. No `apply`.

### `RandomTreesEmbedding` (0.14; a transformer)

| Field | Meaning |
| --- | --- |
| `trees` | Structure only: `value` is empty |
| `accepts_missing` | — |
| `accepts_infinite` | — |
| `leaves` | Per tree, the leaf ids its `one_hot_encoder_` knows, increasing |

**Methods:** `transform`: each tree's leaf for the row (read as float32), one-hot encoded: a column
per tree and leaf, tree after tree, named `randomtreesembedding_<tree>_<leaf>`. A leaf no training
row reached is refused, as the encoder refuses an unknown category. Written as a sparse row, which a
following linear model or naive Bayes reads as it is. As the last step, it also gives `apply` (from
0.16: each tree's leaf id; not listed in `output.methods`, which older runtimes would refuse, but
added by the runtime as it adds `kneighbors`).

### `IsolationForest`

| Field | Meaning |
| --- | --- |
| `trees` | `value` = the depth term per node, `(path length + average path length) - 1` |
| `features` | Per tree, the columns it uses, or `null` for all |
| `denominator` | `n_estimators * average path length of max_samples` |
| `offset` | — |

**Methods:** `score_samples = -(2 ** -(sum of depth terms / denominator))` (the ratio is 1 when
`denominator` is 0); `decision_function = score_samples - offset`; `predict` = -1 where the decision
is below 0, else 1.


Boosting classifiers: `decision_function` = the raw scores (one per row for
two classes). `predict`: for two classes `classes[1]` when `r >= 0`
(`GradientBoosting*`) or `r > 0` (`HistGradientBoosting*`); else the class
with the largest score. `proba` is `"logistic"` (`[1 - p, p]` with
`p = 1 / (1 + exp(-r))`), `"exponential"` (the same with `exp(-2r)`, for
`loss="exponential"`) or `"softmax"` (as for the linear models).

The exporter refuses a `GradientBoosting*` whose `init` estimator is a
`Pipeline` (scikit-learn runs its transformers on float32 rows too), and one
with `loss="huber"` or `"quantile"` and an init estimator. A file with
`init_estimator` has no `init`, so runtimes before 0.22 refuse it. The
tolerance's scale adds the init's size, times `1 / (p (1 - p))` through a
logit; a row whose probability float32 rounds to 0 or 1 (clipped) isn't
compared.

The staged methods (`staged_predict`, `staged_predict_proba`,
`staged_decision_function`) give the method's values after each stage, as
scikit-learn's generators do: the raw scores after stage `s` are the start
plus stages `0..s`, added in the same order, and the last stage's values are
the method's own, to the bit. In a `Float64Array`, a row holds its stages
one after another, each the method's width (`predict` gives a class index
for a classifier).
