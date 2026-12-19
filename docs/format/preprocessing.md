---
title: Preprocessing steps
group: Model format
---

# Preprocessing steps

Scalers, imputers, `DictVectorizer`, the row-wise transformers and the feature selectors. Each step
lists its fields, then what the runtime computes from them; the rules every step follows are under
[Steps](../model-format.md#steps).

## Transformers

### `StandardScaler`

| Field | Meaning |
| --- | --- |
| `mean` | Per column, or `null` when `with_mean=False` |
| `scale` | Per column, or `null` when `with_std=False` |

**Transform:** `x = x - mean`, then `x = x / scale`. A sparse row (from a text vectorizer, or a
`DictVectorizer` with `sparse`; `with_mean=False`) has its values multiplied by `1 / scale` instead,
as scikit-learn does for a sparse matrix; so do `MaxAbsScaler`'s and `RobustScaler`'s
(`with_centering=False`).

### `MinMaxScaler`

| Field | Meaning |
| --- | --- |
| `scale`, `min` | Per column |
| `clip` | `[low, high]` = `feature_range` when `clip=True`, else `null` |

**Transform:** `x = x * scale`, then `x = x + min`, then clipped to `[low, high]`.

### `MaxAbsScaler`

| Field | Meaning |
| --- | --- |
| `scale` | Per column |
| `clip` | Boolean; scikit-learn 1.9 and later |

**Transform:** `x = x / scale`, then clipped to `[-1, 1]` when `clip`.

### `RobustScaler`

| Field | Meaning |
| --- | --- |
| `center` | Per column, or `null` when `with_centering=False` |
| `scale` | Per column, or `null` when `with_scaling=False` |

**Transform:** `x = x - center`, then `x = x / scale`.

### `IterativeImputer`

| Field | Meaning |
| --- | --- |
| `missing_values` | A number, or `null` for NaN |
| `initial` | The `initial_imputer_`, a `SimpleImputer` step object |
| `empty` | The columns with no value in training |
| `keep_empty_features` | — |
| `min_value` | — |
| `max_value` | Per working column, `null` for no bound |
| `sequence` | `imputation_sequence_`, every round in order: `{ "feature", "neighbors", "steps" }`, the working column it imputes, the working columns its estimator reads and the estimator's pipeline |
| `indicator` | As `SimpleImputer`'s, over all the input columns |

**Transform:** The working columns are the input columns not `empty` (all of them with
`keep_empty_features`, where an empty column keeps its initial value). The initial imputation first;
then for each `sequence` entry in order, where the row's `feature` was missing it becomes the
estimator's `predict` of the `neighbors` columns, clipped to `min_value` and `max_value`. Then the
indicator columns. scikit-learn skips the estimators when every working value of a whole call is
missing; the runtime does that for a row whose working values are all missing, so a row's answer
doesn't depend on its batch. Within the parity tolerance (the estimators').

### `KNNImputer`

| Field | Meaning |
| --- | --- |
| `missing_values` | A number, or `null` for NaN |
| `n_neighbors` | At most the stored rows: the exporter writes that many when scikit-learn was asked for more, which takes them all |
| `weights` | `"uniform"` or `"distance"` |
| `fit_X` | The stored rows, `null` where missing |
| `means` | Per column, its mean over the stored rows that have it; `null` for a column with none |
| `keep_empty_features` | — |
| `indicator` | As `SimpleImputer`'s |

**Transform:** For each missing value: the stored rows that have that column, by scikit-learn's
`nan_euclidean` distance, `sqrt(n_features / present * sum of (x - y)^2)` over the columns both rows
have (none: no distance). The value is the mean of the `n_neighbors` nearest rows' values, weighted
by `1 / distance` with `"distance"` (a row at distance 0 takes all the weight); rows with no
distance, taken only when fewer than `n_neighbors` have one, weigh 0. A row with no distance to any
of them gets the column's `means` value. Columns no stored row has are dropped, or 0 with
`keep_empty_features`; then the indicator columns. scikit-learn finds the distances through BLAS and
takes the nearest in an order of its own, so values match within the parity tolerance, and a row
with donors tied at the cut-off, or (`"distance"`) one nearly on a stored row, isn't compared.

### `DictVectorizer`

| Field | Meaning |
| --- | --- |
| `separator` | — |
| `columns` | Per output column, in `vocabulary_` order: `{"feature": input column, "value": null or a string}`. A string on a `"hashed"` feature (0.22) is one of the strings its lists hold |
| `sparse` | Optional, from 0.19: scikit-learn gives a sparse matrix, its default, which a scaler after it treats as one; see `StandardScaler` |

**Transform:** A `null` value's column is that feature's number (0 where the row leaves it out, NaN
for null); a string's column is 1 where the feature holds that string, else 0. On a `"hashed"`
feature, a key that holds lists (0.22), a string's column counts that string in the row's list
(a repeated string adds up); strings it doesn't list are ignored, and a list left out or null
adds nothing. Output names are
`feature_names_` (`key`, or `key`, `separator`, value). Float64 only (`dtype`). Bit-identical. No
`inverse_transform` (scikit-learn's gives dicts of output columns).

### `MissingIndicator`

| Field | Meaning |
| --- | --- |
| `missing_values` | A number, `null` for NaN, or from 0.22 a string (its columns hold category strings) |
| `features` | Column indices, `features_` |
| `error_on_new` | Boolean: `features="missing-only"` with `error_on_new=True` |

**Transform:** One column per `features` entry: 1 where that input column is missing, else 0. With
`error_on_new`, a missing value in a column not listed is an error. From 0.22 it takes category
columns too, where a string `missing_values` is compared as the strings are and NaN (`null`) is a
missing category. Bit-identical.

### `SimpleImputer`

| Field | Meaning |
| --- | --- |
| `missing_values` | A number, or `null` for NaN |
| `statistics` | Per column |
| `keep_empty_features` | Boolean |
| `indicator` | Column indices from `indicator_.features_` when `add_indicator=True`, else `null` |

**Transform:** A missing value becomes its column's statistic. Columns whose statistic is `null` are
dropped unless `keep_empty_features`. Then one column per `indicator` entry is appended: 1 where
that input column was missing, else 0.


## Row-wise transformers and feature selectors

### `Binarizer`

| Field | Meaning |
| --- | --- |
| `threshold` | — |

**Transform:** `x = 1` where `x > threshold`, else `0`.

### `Normalizer`

| Field | Meaning |
| --- | --- |
| `norm` | `"l1"`, `"l2"` or `"max"` |

**Transform:** Per row, `n` = the sum of `abs(x)` (in numpy's pairwise order), the square root of
the sum of `x * x`, or the largest `abs(x)`; `n = 1` when `n < 10 * DBL_EPSILON`; then `x = x / n`.

### `KBinsDiscretizer`

| Field | Meaning |
| --- | --- |
| `bin_edges` | Per column: `bin_edges_[j]`, at least two, increasing |
| `encode` | `"ordinal"`, or `"onehot"` for `"onehot"` and `"onehot-dense"` |
| `float32` | `dtype=np.float32` |

**Transform:** `bin` = the number of inner edges (`bin_edges[j][1:-1]`) at or below `x`, as
`np.searchsorted(..., side="right")`; `x` is rounded to float32 first when `float32`. `"ordinal"`
writes `bin`; `"onehot"` writes `len(bin_edges[j]) - 1` columns with a 1 at `bin`.

### `PolynomialFeatures`

| Field | Meaning |
| --- | --- |
| `terms` | Scikit-learn's full output, column by column: `[-1, -1]` the bias, `[-1, j]` input column `j`, `[k, j]` term `k` (an earlier one) times input column `j` |
| `output` | The terms written, in order |

**Transform:** Each term in order, as scikit-learn builds it from lower-degree products; then the
`output` terms.

### `SplineTransformer`

| Field | Meaning |
| --- | --- |
| `degree` | — |
| `n_splines` | Per column |
| `extrapolation` | `"error"`, `"constant"`, `"linear"`, `"continue"` or `"periodic"` |
| `include_bias` | — |
| `handle_missing` | `"error"` or `"zeros"` |
| `splines` | Per column: `knots`, `coef` (`n_splines` per row, a row per knot past `degree + 1`), `flat` (a single unique knot: all zeros); for `"constant"` and `"linear"` also `lo`, `hi` (the knots the values range over), `f_min`, `f_max` (scipy's values at those knots), and for `"linear"` `fp_min`, `fp_max` (the slopes there) and `extend` |

**Transform:** Each column's B-spline values at `x`, as scipy's `BSpline`: the last knot interval
`l` from `degree` to `n - 1` with `knots[l] <= x`, de Boor's recursion (`_deBoor_D`), then `sum over
a of coef[l + a - degree][i] * B[a]`. `"periodic"` first maps `x` to `knots[degree] + (x -
knots[degree]) mod period` (numpy's remainder); `"continue"` evaluates past the knots; `"error"`
refuses a value past them. `"constant"` and `"linear"` evaluate between `knots[lo]` and `knots[hi]`;
below, `"constant"` gives the first `degree` columns `f_min`'s values and above, the last `degree`
`f_max`'s; `"linear"` gives the first `extend` columns `f_min + (x - knots[lo]) * fp_min` below and
the last `extend` `f_max + (x - knots[hi]) * fp_max` above; the other columns 0. (scikit-learn's
`transform` raises `degree` by one for `"linear"` when it is at most 1, and keeps the raised value
for the next columns: `lo`, `hi` and `extend` repeat that.) NaN gives zeros (`"zeros"`). Without
`include_bias`, each column's last spline is left out. scipy's recursion fuses a multiply-add on
some machines (arm64) and not on others, so the values match within the parity tolerance.

### `QuantileTransformer`

| Field | Meaning |
| --- | --- |
| `output_distribution` | `"uniform"` or `"normal"` |
| `references` | `references_`: rising from 0 to 1 |
| `quantiles` | `quantiles_` per column, as many as `references`, rising |

**Transform:** As scikit-learn's `_transform_col`: `0.5 * (interp(x, quantiles, references) -
interp(-x, -reversed(quantiles), -reversed(references)))`, with numpy's `interp`; then 1 where `x`
equals the last quantile (`"normal"`: `x + 1e-7` above it) and 0 where it equals the first
(`"normal"`: `x - 1e-7` below it). For `"normal"`, then scipy's `norm.ppf` (cephes' `ndtri`),
clipped to `ndtri(1e-7 - DBL_EPSILON)` and `ndtri(1 - (1e-7 - DBL_EPSILON))`. NaN passes through.
numpy and scipy fuse multiply-adds on some machines (arm64) and not on others, so scikit-learn's own
last bit depends on the machine; the runtime doesn't fuse, and matches within the parity tolerance.

### `FunctionTransformer`

- `func`, `inverse_func`: each `null` (the identity) or the name of an element-wise numpy function: `exp`,
  `expm1`, `exp2`, `log`, `log1p`, `log2`, `log10`, `sqrt`, `cbrt`, `square`, `abs`, `negative`,
  `sign`, `floor`, `ceil`, `trunc`, `rint`, `sinh`, `cosh`, `tanh`, `sin`, `cos`, `tan`, `arcsinh`,
  `arctan`; from 0.22 also `arcsin`, `arccos`, `arccosh`, `arctanh`, `reciprocal`, `positive`,
  `fabs`, `deg2rad` (`np.radians` too), `rad2deg` (`np.degrees`), and scipy's `expit` and
  `logit`

**Transform:** `func` on each value. NaN and infinities pass to it, as numpy's do. Bit-identical for
`square`, `sqrt`, `abs`, `fabs`, `negative`, `positive`, `reciprocal`, `sign`, `floor`, `ceil`,
`trunc`, `rint`; `deg2rad` is `x * (pi / 180)` and `rad2deg` `x * (180 / pi)`, as numpy computes
them; `expit` is `1 / (1 + exp(-x))` and `logit` scipy's (`log(x / (1 - x))`, its `log1p` form
between 0.3 and 0.65); the others go through the C maths library, whose last bit can differ from
numpy's, so they match within the parity tolerance.

### `PowerTransformer`

| Field | Meaning |
| --- | --- |
| `method` | `"yeo-johnson"` or `"box-cox"` |
| `lambdas` | Per column |
| `mean`, `scale` | Per column, the internal `StandardScaler`'s, or both `null` when `standardize=False` |

**Transform:** Yeo-Johnson as scipy writes it: for `x >= 0`, `log1p(x)` when `abs(l) < DBL_EPSILON`,
else `expm1(l * log1p(x)) / l`; for `x < 0`, `-expm1((2 - l) * log1p(-x)) / (2 - l)`, or
`-log1p(-x)` when `abs(l - 2) <= DBL_EPSILON`. Box-Cox: `log(x)` when `abs(l) < 1e-19`, else
`expm1(l * log(x)) / l`. Then `x = x - mean`, `x = x / scale`.

### `PCA`, `IncrementalPCA`

- `components` (`components_`: one row per output column, one value per input column)
- `offset` (`mean_ @ components_.T`, as scikit-learn subtracts it)
- `scale` (`sqrt(explained_variance_)`, at least `DBL_EPSILON`, when `whiten=True`; else `null`)
- for `inverse_transform` (0.11, optional: older files have no `inverse_transform`): `mean`
  (`mean_`) and `inverse_scale` (`sqrt(explained_variance_)` when `whiten=True`, else `null`)

- for `score_samples` and `score` (0.22, optional, on a `PCA` that ends a model of transformers):
  `score_samples`, `{"mean", "precision", "log_det"}` as below

**Transform:** `y[i] = sum(x * components[i])`, then `y[i] = y[i] - offset[i]`, then `y[i] = y[i] /
scale[i]` when `scale`.

**score_samples** (`PCA` and `FactorAnalysis`, from 0.22): the step's `score_samples` field holds
`mean` (`mean_`), `precision` (`get_precision()`, a row per input column) and `log_det`
(`fast_logdet(precision)`, finite: the exporter leaves the field out otherwise). Each row's
`-0.5 * sum(xr * (xr @ precision)) - 0.5 * (n log(2 pi) - log_det)`, `xr = x - mean`, `n` the
columns; `score` is their mean. Within the parity tolerance (scikit-learn's product goes through
BLAS). `IncrementalPCA` has no `score_samples` in scikit-learn. The exporter writes the field
only on the last step of a model with no estimator, as the precision has a column's count
squared values; the runtime derives the two methods from it, so the file doesn't list them.

### `TruncatedSVD`

| Field | Meaning |
| --- | --- |
| `components` | — |

**Transform:** `y[i] = sum(x * components[i])`.

### `FastICA`, `FactorAnalysis`, `GaussianRandomProjection`, `SparseRandomProjection`, `NeighborhoodComponentsAnalysis`, `PLSSVD` (0.17)

- a [projection](decomposition.md#projections)

**Transform:** as below.

### `VarianceThreshold`, `SelectKBest`, `SelectPercentile`, `SelectFpr`, `SelectFdr`, `SelectFwe`, `GenericUnivariateSelect`, `SelectFromModel`, `RFE`, `RFECV`, `SequentialFeatureSelector`

| Field | Meaning |
| --- | --- |
| `support` | The input columns kept, as `get_support(indices=True)` gives them: increasing, at least one |
| `allow_nan` | The selector's `allow_nan` tag |

**Transform:** The kept columns, in order. NaN and infinities pass through when `allow_nan`, and are
refused otherwise, as in scikit-learn.
