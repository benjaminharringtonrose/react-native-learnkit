---
title: Nearest neighbours
group: Model format
---

# Nearest neighbours

The neighbour models and `NearestNeighbors`, and the nearest centroid. Each step lists its fields,
then what the runtime computes from them; the rules every step follows are under
[Steps](../model-format.md#steps).

## Nearest neighbours

The step holds the training points, and the runtime searches all of them
for each row (brute force), whatever `algorithm` scikit-learn used: its
trees find the same neighbours. From 0.22 a model fitted on a sparse matrix
(scikit-learn then always uses brute force) is written the same way, its
points in full; the neighbour-based transformers, `Isomap`, `KernelPCA` and
`Nystroem` too.

### `KNeighborsClassifier`, `RadiusNeighborsClassifier`

- `points` (`_fit_X`, one row per training point)
- `labels` (each point's class index), `metric`
- `p` (`minkowski` only)
- `weights` (`"uniform"` or `"distance"`), `n_neighbors` or `radius`, `RadiusNeighborsClassifier`
  also `outlier_class` (the class index of `outlier_label_`, or `null`)
- from 0.22, a `RadiusNeighborsClassifier` whose `outlier_label` isn't one of its classes: its
  `outlier_class` is the number of classes, and `output.classes` ends with the label (of the
  classes' type). The file then has no `predict_proba`, as scikit-learn's gives that row zeros.
  With several outputs (a `MultiOutputClassifier` of them, or one fitted on several class
  columns), each output's `output.classes` ends with that output's label
- from 0.22, such a model inside an ensemble that reads its `predict_proba` (bagging, soft
  voting, stacking, one-vs-rest, calibration, gradient boosting's `init`): `outlier_class` is
  `null` and `outlier_zeros` `true`, and `predict_proba` gives that row zeros, as scikit-learn's
  does. A stacking member read through `predict` also has `outlier_value`, the label as a number,
  which its `predict` gives that row (the final estimator reads it); otherwise its `predict`
  refuses the row (`schema_version` 5)
- the metric's fields (0.22): `V` for `"seuclidean"` (one variance per column, above 0), `VI`
  for `"mahalanobis"` (the inverse covariance, a row per column); `"haversine"` takes two columns,
  latitude and longitude in radians; `w` (optional, `schema_version` 5) for `"minkowski"`, a
  weight of at least 0 per column
- `"precomputed"` (0.22): no `points`; the step's columns are a row's distances to the training
  points, one per point, at least 0

**Output:** `predict_proba`: each neighbour adds its weight to its class, nearest first, then the
row is divided by its sum (numpy's). `predict`: the class with the largest total, the first on a
tie. A radius row with no neighbours is `outlier_class` (probability 1), or a `ValueError` when it
is `null`, as in scikit-learn.

The distances, as scikit-learn's `DistanceMetric`: `"seuclidean"` `sqrt(sum((x - y)^2 / V))`,
`"mahalanobis"` `sqrt(d @ VI @ d)` with `d = x - y`, `"haversine"` `2 asin(sqrt(sin^2((x0 - y0) /
2) + cos(x0) cos(y0) sin^2((x1 - y1) / 2)))`. The exporter writes `VI` as `inv(V)` where only
`V` was given.

### `KNeighborsRegressor`, `RadiusNeighborsRegressor`

| Field | Meaning |
| --- | --- |
| `points` | — |
| `targets` | Each point's target. Several targets (0.22): a `MultiOutputRegressor` of one copy per target, each with its own column |
| `metric` | — |
| `V`, `VI`, `w` | The metric's fields, as in `KNeighborsClassifier`'s fields |
| `p` | — |
| `weights` | — |
| `n_neighbors` | — |
| `radius` | — |

**Output:** `predict`: the neighbours' targets averaged (numpy's mean), or weighted by their weights
(`sum(y * w) / sum(w)`). A radius row with no neighbours is NaN (`null`), as in scikit-learn with
float targets (with integer targets scikit-learn casts its NaN to an integer, whose value depends on
the platform).


### `NearestNeighbors` (task `neighbors`, 0.11)

| Field | Meaning |
| --- | --- |
| `points` | — |
| `metric` | — |
| `V`, `VI`, `w` | The metric's fields, as in `KNeighborsClassifier`'s fields |
| `p` | — |
| `n_neighbors` | — |
| `radius` | A number of at least 0 |

**Output:** `kneighbors`, and `radius_neighbors`, which the runtime adds.

### `LocalOutlierFactor` (`novelty=True`)

| Field | Meaning |
| --- | --- |
| `points` | — |
| `metric` | — |
| `V`, `VI`, `w` | The metric's fields, as in `KNeighborsClassifier`'s fields |
| `p` | — |
| `n_neighbors` | `n_neighbors_` |
| `k_distance` | Each point's distance to its `n_neighbors`-th neighbour, `_distances_fit_X_[:, -1]` |
| `lrd` | Each point's local reachability density, `_lrd` |
| `offset` | `offset_` |

**Output:** `score_samples`: over the row's neighbours `i`, nearest first, `reach_i = max(d_i,
k_distance[i])`; the row's density is `1 / (mean(reach) + 1e-10)` and its score `-mean(lrd[i] /
density)` (numpy's means). `decision_function`: `score - offset`. `predict`: -1 below 0, else 1.


The neighbours of a row are the `n_neighbors` nearest points, the lower
index first on a tie, or every point at a distance up to and including
`radius`. `metric` is one of:

- `euclidean`: `sqrt(sum (x - y)^2)`;
- `manhattan`: `sum |x - y|`;
- `chebyshev`: `max |x - y|`;
- `minkowski`: `(sum w |x - y|^p)^(1 / p)`, `p` above 0 (below 1 from 0.22, as scikit-learn's brute force takes it), `w` 1 without weights (the exporter writes `p` 1, 2 and infinity without weights as the three above);
- `cosine`: `1 - sum (x / |x|) (y / |y|)`, clipped to `[0, 2]` (a zero row keeps norm 1, as scikit-learn's `normalize` leaves it);
- `seuclidean`, `mahalanobis`, `haversine` (0.22): as scikit-learn's `DistanceMetric`;
- from 0.22, as scikit-learn's searches compute them:
  - `sqeuclidean`: `sum (x - y)^2`;
  - `nan_euclidean`: `sqrt(sum (x - y)^2 / count * n)` over the `count` columns neither row is missing (of `n`); the points and rows may have missing values (`null`), and a point with no column in common has no distance (scikit-learn's NaN): such a row isn't compared;
  - `correlation`: `1 - (x - mean x) . (y - mean y) / (|x - mean x| |y - mean y|)`, clipped to `[0, 2]` (scipy's), the means numpy's; a constant row has none, as above;
  - `braycurtis`: `sum |x - y| / sum (|x| + |y|)`, 0 when the sum is 0 (scikit-learn's `DistanceMetric`, which its ball tree and brute force both use; scipy's divides by `sum |x + y|`);
  - `canberra`: `sum |x - y| / (|x| + |y|)` over the columns where `|x| + |y|` isn't 0;
  - `hamming`: the share of columns where `x != y`;
  - the boolean metrics, on `x != 0` and `y != 0` (a missing value is true), with `tt`, `tf`, `ft`, `ff` the counts of each pairing, `neq = tf + ft` and `n` the columns: `jaccard` `neq / (tt + neq)` (0 when that is 0), `dice` `neq / (2 tt + neq)`, `rogerstanimoto` and `sokalmichener` `2 neq / (n + neq)`, `russellrao` `(n - tt) / n`, `sokalsneath` `neq / (0.5 tt + neq)`, `yule` `2 tf ft / (tt ff + tf ft)` (0 when `tf ft` is 0);
  - `precomputed`: the row's value for that point (a negative one is an error, as in scikit-learn).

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
`"distance"` weights and the Euclidean (`sqeuclidean`, `nan_euclidean`) or
cosine (`correlation`) metric, a neighbour closer than `1e-5` (squared,
relative to `sum(x * x) + sum(y * y)`), whose weight scikit-learn's
rounding decides. Distances are compared with `scale` set to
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
Euclidean metric (and `nan_euclidean`), their squares differ by at most
`16 * DBL_EPSILON * (sum x^2 + sum y^2)` (`sqeuclidean`: the distances
themselves), or, for the cosine metric (and `correlation`), they differ by at most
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

## Nearest centroid

### `NearestCentroid` (0.14)

Its fields: `metric` (`"euclidean"` or `"manhattan"`),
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
