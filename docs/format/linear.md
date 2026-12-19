---
title: Linear models and naive Bayes
group: Model format
---

# Linear models and naive Bayes

Linear regressors and classifiers, GLMs, dummy models, isotonic regression and naive Bayes. Each
step lists its fields, then what the runtime computes from them; the rules every step follows are
under [Steps](../model-format.md#steps).

## Linear estimators

Every linear estimator computes `decision_k = sum_j coef[k][j] * x[j] + intercept[k]`.
scikit-learn sums through BLAS in an order of its own, so decisions match it
within the [parity tolerance](../model-format.md#parity), not bit for bit.

### `LinearRegression`, `Ridge`, `Lasso`, `ElasticNet`, `SGDRegressor`, `RidgeCV`, `LassoCV`, `ElasticNetCV`, `Lars`, `LarsCV`, `LassoLars`, `LassoLarsCV`, `LassoLarsIC`, `OrthogonalMatchingPursuit`, `OrthogonalMatchingPursuitCV`, `HuberRegressor`, `QuantileRegressor`, `TheilSenRegressor`, `ARDRegression`, `BayesianRidge`, `LinearSVR`, `PassiveAggressiveRegressor`, `MultiTaskLasso`, `MultiTaskElasticNet`, `MultiTaskLassoCV`, `MultiTaskElasticNetCV`

- `coef` (per column)
- `intercept` (number)
- for `BayesianRidge` and `ARDRegression`: optionally `std` (0.19): `{"sigma", "alpha", "columns",
  "center"}`
- `sigma_` (k × k), `alpha_`, the columns `sigma` covers (`ARDRegression`'s kept ones, `lambda_ <
  threshold_lambda`; `null` for all) and `X_offset_` to subtract first (scikit-learn 1.9 on; `null`
  before)

**Methods:** `predict` = the decision; with `std`, `predict_std` ([Methods the runtime
adds](../model-format.md#methods-the-runtime-adds)). The exporter writes a model fitted on several targets as a
`MultiOutputRegressor` of one model per target.

### `PoissonRegressor`, `GammaRegressor`, `TweedieRegressor`

- `LinearRegression`'s fields
- plus `link`: `"log"` or `"identity"`, and (from 0.20, optional) `power`: the Tweedie power of the
  model's deviance (1 for Poisson, 2 for Gamma, Tweedie's `power`; at most 0 or at least 1), which
  `score` needs

**Methods:** `predict`: `exp(decision)` for `"log"`, the decision for `"identity"`. The exporter
writes the link `predict` inverts: `"log"` for Poisson and Gamma; for Tweedie, its `link`, where
`"auto"` is `"identity"` for `power <= 0` and `"log"` above. Other regressors may carry `"link":
"identity"`.

### `LogisticRegression`, `LogisticRegressionCV`, `SGDClassifier`, `LinearSVC`, `RidgeClassifier`, `RidgeClassifierCV`, `Perceptron`, `PassiveAggressiveClassifier`

| Field | Meaning |
| --- | --- |
| `coef` | One row of per-column values for two classes, else one row per class |
| `intercept` | One per row |
| `proba` | Optional, below |

**Methods:** `decision_function` = the decisions (one number per row for two classes). `predict`:
`classes[1]` when the decision is above 0 for two classes, else the class with the largest decision
(the first on a tie). `predict_proba` when `proba` is present. A multilabel `RidgeClassifier`
(`output.classes` a `[0, 1]` per label; from 0.16) has a row per label, two labels included, and no
`proba`: `predict` is 1 for each label whose decision is above 0.

### `LinearDiscriminantAnalysis` (0.17)

- `LogisticRegression`'s fields, with `proba` `"logistic"` for two classes and `"softmax"` for more
- `transform`: a [projection](decomposition.md#projections) (`mean` `xbar_` for `solver="svd"`, `null` for
  `"eigen"`; one map, `scalings_[:, :_max_components].T`), or `null` for `"lsqr"`

**Methods:** `predict`, `decision_function`, `predict_proba` as above; `predict_log_proba` the log
of `predict_proba`, a probability of 0 raised to the smallest normal number first; `transform`.
Before the final step (in a pipeline or a `ColumnTransformer`) it runs as a transformer: its
`transform`.

### `PLSRegression`, `PLSCanonical`, `CCA` (0.17)

- `predict`: a [projection](decomposition.md#projections) to the targets (`mean` `_x_mean`, one map `coef_` with
  `offset` `intercept_`)
- `transform`: one to the components (`mean` `_x_mean`, `scale` `_x_std`, one map `x_rotations_.T`)

**Methods:** `predict` (one value per target; `output.targets` for several), `transform` (one target
only). They can't come before another step: scikit-learn's `fit_transform` returns both scores.

### `SGDOneClassSVM`

| Field | Meaning |
| --- | --- |
| `coef` | Per column |
| `offset` | `offset_` |

**Methods:** `decision_function` = `sum_j coef[j] * x[j] - offset`. `score_samples`: `decision +
offset`. `predict`: 1 when the decision is 0 or above, else -1.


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

## Dummy models

The deterministic strategies of `DummyClassifier` (`"most_frequent"`,
`"prior"`, `"constant"`) and every strategy of `DummyRegressor`. Their
answer is the same for every row, and, as in scikit-learn, they don't check
the row's values: a missing or infinite value is no error. Their columns
are still numbers in the app, so the exporter refuses a sample with strings
in them.

### `DummyClassifier`

| Field | Meaning |
| --- | --- |
| `proba` | One per class |
| `predict` | The index in `classes` of the class `predict` gives |
| `decision` | Optional (0.22, `schema_version` 5): `decision_function`'s value |

**Methods:** `predict`, `predict_proba` = `proba`, and with `decision`,
`decision_function` = `decision`. Several outputs (0.22): a `MultiOutputClassifier` of one copy
per output. One fitted on a sparse `y` predicts the same values, stored sparsely, so it is written
the same way.

The exporter also writes two things scikit-learn fits as this step (0.22):

- A classifier fitted on one class, as a pipeline's last step: `proba` is
  `[1]` and `predict` 0. The file offers `predict`, and `predict_proba` where
  scikit-learn's is one column of 1 and the model has `predict_log_proba`
  (not for `HistGradientBoostingClassifier`, `MLPClassifier`,
  `LinearDiscriminantAnalysis` or the neighbour classifiers). Its
  `decision_function` isn't offered.
- A `OneVsRestClassifier` or `OutputCodeClassifier` member whose column was
  constant in training (scikit-learn's `_ConstantPredictor`, value `y`):
  `proba` `[1 - y, y]`, `predict` 1 where `y > 0`, else 0, and `decision`
  `y`.

### `DummyRegressor`

| Field | Meaning |
| --- | --- |
| `constant` | Number |

**Methods:** `predict` = `constant`. Several targets: a `MultiOutputRegressor` of one per target.


The exporter refuses `"stratified"` and `"uniform"`, which draw at random.

## Isotonic regression

### `IsotonicRegression` (0.14)

On one column: `x` (`X_thresholds_`,
increasing), `y` (`y_thresholds_`), `out_of_bounds` (`"clip"`, `"nan"` or
`"raise"`), and with `"clip"`, `low` and `high` (`X_min_`, `X_max_`).
`predict` and `transform` are the same: the value clipped to
`[low, high]` with `"clip"`, then interpolated linearly as scipy's
`interp1d` does; outside `[x[0], x[-1]]`, `"nan"` gives NaN and `"raise"`
refuses the row. With one threshold the output is `y[0]` everywhere. The
exporter refuses a model fitted on float32 values. The other linear models
may be fitted on float32 data (0.22; `fit_dtype`, see
[Parity](../model-format.md#parity)).

## Naive Bayes

`predict` picks the class with the largest joint log likelihood (`jll`), the
first on a tie; `predict_proba` is `exp(jll - logsumexp(jll))`, and
`predict_joint_log_proba` is `jll` itself.

### `GaussianNB`

| Field | Meaning |
| --- | --- |
| `class_log_prior` | `log(class_prior_)` |
| `norm` | `-0.5 * sum(log(2 pi var_))` per class |
| `theta`, `var` | One row per class |

**Joint log likelihood:** `jll_k = class_log_prior_k + (norm_k - 0.5 * sum_j (x_j - theta_kj)^2 /
var_kj)`, the sum taken as numpy's `np.sum` takes it, so it matches scikit-learn bit for bit.

### `MultinomialNB`, `BernoulliNB`, `ComplementNB`

| Field | Meaning |
| --- | --- |
| `coef` | One row per class |
| `intercept` | One per class |
| `binarize` | `BernoulliNB`'s threshold, else `null` |

**Joint log likelihood:** `jll_k = sum_j x_j * coef_kj + intercept_k`, with `x_j` first mapped to 1
when above `binarize`, else 0. `coef` is `feature_log_prob_` (`BernoulliNB`: `feature_log_prob_ -
log(1 - exp(feature_log_prob_))`); `intercept` is `class_log_prior_` (`BernoulliNB`: plus that log
term summed; `ComplementNB`: 0).

### `CategoricalNB` (0.14)

| Field | Meaning |
| --- | --- |
| `class_log_prior` | One per class |
| `feature_log_prob` | Per input column, one row per class of one value per category: `feature_log_prob_` |

**Joint log likelihood:** `x_j` truncated to a whole number (scikit-learn's integer cast) is the
category; it must be at least 0 and below the column's number of categories, or the row is refused.
`jll_k = sum_j feature_log_prob[j][k][x_j] + class_log_prior_k`, the sum from the first column on.
