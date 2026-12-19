---
title: Clustering and probabilistic models
group: Model format
---

# Clustering and probabilistic models

Clustering, mixtures, the other probabilistic models, and Gaussian processes. Each step lists its
fields, then what the runtime computes from them; the rules every step follows are under
[Steps](../model-format.md#steps).

## Clustering

### `KMeans`, `MiniBatchKMeans`

| Field | Meaning |
| --- | --- |
| `centers` | `cluster_centers_`, one row per cluster |
| `center_norms` | Their squared norms, as scikit-learn's `row_norms(centers, squared=True)` gives them |

**Output:** `predict`: the cluster `k` with the smallest `center_norms[k] + -2 * sum(x *
centers[k])`, the first on a tie. `transform`: per cluster, `sqrt(max(0, -2 * sum(x * centers[k]) +
sum(x * x) + center_norms[k]))`, scikit-learn's `euclidean_distances`.

### `AffinityPropagation`, `MeanShift` (0.20)

- `centers`, `center_norms`, as `KMeans`

**Output:** `predict` as `KMeans`'s (scikit-learn's `pairwise_distances_argmin`); no `transform`.

### `Birch` (0.20)

- `centers` (`subcluster_centers_`)
- `center_norms` (`_subcluster_norms`)
- optional `labels` (`subcluster_labels_`, each subcluster's cluster; absent when it is the
  subcluster's own number)

**Output:** `predict`: `labels[k]` of the subcluster `KMeans`'s `predict` picks. `transform`: the
distance to each subcluster, as `KMeans`.

### `BisectingKMeans` (0.20)

- `centers`
- `center_norms` (`cluster_centers_`, for `transform`, as `KMeans`), its bisection tree as node
  arrays, breadth first: `left`
- `right` (a node's children, after it; -1 at a leaf)
- `label` (a leaf's cluster, -1 elsewhere)
- `node_centers` (each node's centre plus the training mean, as scikit-learn adds it),
  `node_center_norms`

**Output:** `predict`: from node 0, to the child `c` with the smaller `node_center_norms[c] + -2 *
sum(x * node_centers[c])` (the left on a tie) until a leaf, then its `label`. `transform` as
`KMeans`.


scikit-learn computes both through BLAS, so they match within the tolerance
below. A predicted cluster that differs from scikit-learn's passes when the
two clusters' values are tied within the tolerance, as a classifier's label
does. For a distance `d`, `scale` is the size of its terms (`sum(x * x)`,
`center_norms[k]` and `2 * sum |x * centers[k]|`) divided by `d` (at least
`sqrt(DBL_EPSILON)` times the square root of that size), because `d` is the
square root of a sum of those terms.

## Probabilistic models

From 0.19. scikit-learn computes them through BLAS or (`KernelDensity`) a
tree's own summation order, so they match within the
[parity tolerance](../model-format.md#parity), `scale` being the size of the terms behind
each value (for a log probability, of its squared distance, log
determinant and log weight). They refuse NaN and infinities.

### `GaussianMixture`, `BayesianGaussianMixture` (task `clustering`)

| Field | Meaning |
| --- | --- |
| `covariance_type` | `"full"`, `"tied"`, `"diag"`, `"spherical"` |
| `means` | `means_` |
| `precisions_cholesky` | `precisions_cholesky_`: per component a matrix (`"full"`), one matrix (`"tied"`), per component a value per column (`"diag"`) or a value (`"spherical"`) |
| `log_weights` | `GaussianMixture`: `log(weights_)`; `BayesianGaussianMixture`: `_estimate_log_weights()` plus its own terms, `-0.5 * d * log(degrees_of_freedom_) + 0.5 * (d * log 2 + sum over j < d of digamma(0.5 * (degrees_of_freedom_ - j)) - d / mean_precision_)` |

**Output:** Per component `k`, `w[k] = -0.5 * (d * log(2 pi) + sum(((x - means[k]) @ P)^2)) + log
det P + log_weights[k]`, `P` its precision Cholesky factor (a `"diag"` factor is a diagonal matrix,
a `"spherical"` one that value times the identity; `log det P` the sum of the logs of its diagonal).
`predict`: the `k` with the largest `w[k]`, the first on a tie. `score_samples`: `logsumexp(w)`.
`predict_proba`: `exp(w[k] - logsumexp(w))`.

### `QuadraticDiscriminantAnalysis`

| Field | Meaning |
| --- | --- |
| `means` | `means_` |
| `rotations` | `rotations_`: per class a matrix of `d` rows |
| `scalings` | `scalings_`: per class, positive; the exporter refuses a zero, where scikit-learn's scores are infinite |
| `priors` | `priors_` |

**Output:** Per class, `s[k] = -0.5 * (sum(((x - means[k]) @ (rotations[k] * scalings[k] **
-0.5))^2) + sum(log(scalings[k]))) + log(priors[k])`. `predict`: the largest. `decision_function`:
`s`, or `s[1] - s[0]` for two classes. `predict_log_proba`: `s - max(s) - log(sum(exp(s -
max(s))))`; `predict_proba` its `exp`.

### `EllipticEnvelope` (task `anomaly_detection`)

| Field | Meaning |
| --- | --- |
| `location` | `location_` |
| `precision` | `get_precision()` |
| `offset` | `offset_` |

**Output:** `score_samples` = `-(x - location) @ precision @ (x - location)`, minus the squared
Mahalanobis distance. `decision_function` = `score_samples - offset`. `predict`: 1 where the
decision is 0 or above, else -1 (a row whose decision is 0 within the tolerance isn't compared).

### `EmpiricalCovariance`, `ShrunkCovariance`, `LedoitWolf`, `OAS`, `MinCovDet`, `GraphicalLasso`, `GraphicalLassoCV` (task `covariance`)

| Field | Meaning |
| --- | --- |
| `location` | `location_` |
| `precision` | `get_precision()` |

**Output:** `mahalanobis` = `(x - location) @ precision @ (x - location)`, the squared Mahalanobis
distance. `EllipticEnvelope` has it too.

### `KernelRidge`

- the [kernel fields](decomposition.md#kernel-maps-and-approximations) (`kernel`, `gamma` (scikit-learn's default `1
  / n_features` where `None`), `degree`, `coef0`, `points` (`X_fit_`))
- `dual_coef` (`dual_coef_`: a row per point, a value per target)

**Output:** `predict`: per target, `sum(K[i] * dual_coef[i][t])`.

### `KernelDensity` (task `density`)

- `kernel` (`"gaussian"`, `"tophat"`, `"epanechnikov"`, `"exponential"`, `"linear"`, `"cosine"`)
- `bandwidth` (`bandwidth_`)
- `metric` (`"euclidean"`, `"manhattan"`, `"chebyshev"`, `"minkowski"` with `p`, and from 0.22
  `"seuclidean"` (`V`), `"mahalanobis"` (`VI`) and `"haversine"`, Minkowski's `w` and `p` below
  1, and the ball tree's other metrics: `"braycurtis"`, `"canberra"`, `"hamming"`, `"jaccard"`,
  `"dice"`, `"rogerstanimoto"`, `"russellrao"`, `"sokalmichener"`, `"sokalsneath"`, as for the
  [neighbour models](neighbors.md#nearest-neighbours))
- `tree` (optional, from 0.19: `"kd_tree"` or `"ball_tree"`, the tree scikit-learn summed with)
- `points` (the tree's data, at most 2^20 rows)
- `weights` (`sample_weight`, or `null`). The exporter refuses `rtol` or `atol` other than 0, where
  the tree stops at that tolerance

**Output:** `score_samples`: `log(sum(weights[i] * K(dist(x, points[i]))))` (a log-sum-exp of the
log kernels) plus scikit-learn's `_log_kernel_norm(bandwidth, d, kernel)` minus `log(N)`, `N` the
number of points or the sum of the weights. The log kernels, for `h` the bandwidth: `"gaussian"`
`-0.5 * dist^2 / h^2`, `"exponential"` `-dist / h`, and for `dist < h` (else `-inf`): `"tophat"` 0,
`"epanechnikov"` `log(1 - dist^2 / h^2)`, `"linear"` `log(1 - dist / h)`, `"cosine"` `log(cos(0.5 *
pi * dist / h))`. scikit-learn's cosine norm is NaN in 4 or more dimensions where its series goes
negative, and so is the runtime's. A row with a point at distance `h` from a compact kernel isn't
compared. Nor is a row far from the data: scikit-learn's tree starts from the bounds of its root (a
box around the points, or a ball around their mean) and subtracts them as it descends, so its sum
carries an error of about the root's upper bound times the machine epsilon; where the density is
below `e^-12` of that bound (the kernel at the root's nearest edge, times the weights),
scikit-learn's value is no longer within the tolerance of the exact sum, which the runtime gives.
Without `tree` the nearer of the two roots is taken.

### `LabelPropagation`, `LabelSpreading`

| Field | Meaning |
| --- | --- |
| `kernel` | `"rbf"`: the [kernel fields](decomposition.md#kernel-maps-and-approximations) (`gamma`, `degree`, `coef0`), `points` `X_`; `"knn"`: the [neighbour fields](neighbors.md#nearest-neighbours) of its `NearestNeighbors`, `points`, `metric`, `n_neighbors` |
| `label_distributions` | `label_distributions_`: a row per point, a value per class |

**Output:** `predict_proba`: `"rbf"` sums `K[i] * label_distributions[i]`, `"knn"` the
`label_distributions` rows of the `n_neighbors` nearest points (a row tied at the cut-off isn't
compared); then each divided by their sum. `predict`: the largest.


## Gaussian processes

From 0.19. scikit-learn computes them through BLAS and LAPACK (a triangular
solve), so they match within the [parity tolerance](../model-format.md#parity), `scale`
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
| `pairwise` (0.22, `PairwiseKernel`) | `metric` (`"linear"`, `"poly"`, `"rbf"`, `"laplacian"`, `"sigmoid"`, `"cosine"`, `"chi2"`, `"additive_chi2"`), `gamma`, `degree` and `coef0` (from `pairwise_kernels_kwargs`, 3 and 1 by default) | the [kernel map's](decomposition.md#kernel-maps-and-approximations) value for that kernel; `rbf` of a row with itself 1 |
| `rbf` | `length_scale` (1 value, or one per column) | `exp(-0.5 d^2)`, `d` the distance between `x / l` and `y / l` |
| `matern` | `length_scale` (as `rbf`), `nu` (above 0 and at most 100, or `null` for infinity; from 0.22 any such `nu`, before 0.5, 1.5 and 2.5 only) | 0.5: `exp(-d)`; 1.5: `(1 + sqrt(3) d) exp(-sqrt(3) d)`; 2.5: `(1 + sqrt(5) d + 5 d^2 / 3) exp(-sqrt(5) d)`; infinity: `exp(-d^2 / 2)`; any other: `t = sqrt(2 nu) d` (`DBL_EPSILON` where `d` is 0), `2^(1 - nu) / gamma(nu)`, times `t^nu`, times `K_nu(t)`, the modified Bessel function of the second kind (the runtime's own, within 1e-11 of scipy's `kv`), as scikit-learn multiplies them; a row with itself 1 |
| `rational_quadratic` | `length_scale` (1 value), `alpha` | `(1 + |x - y|^2 / (2 alpha l^2)) ^ -alpha` |
| `exp_sine_squared` | `length_scale` (1 value), `periodicity` | `exp(-2 (sin(pi |x - y| / periodicity) / l)^2)` |

### `GaussianProcessRegressor`

| Field | Meaning |
| --- | --- |
| `kernel` | `kernel_` |
| `points` | `X_train_`, at most 2^16 rows |
| `alpha` | `alpha_`: per point, a value per target |
| `L` | `L_`'s lower triangle: row `i` has `i + 1` values |
| `y_mean`, `y_std` | `_y_train_mean`, `_y_train_std`, per target |

**Output:** `predict` = `y_std * (K @ alpha) + y_mean`, `K` the row's kernel values with `points`.
`predict_std`: `v = L^-1 K` (forward substitution), `var = k(x, x) - |v|^2` (0 if below), `sqrt(var
* y_std^2)`. `predict_cov` for rows `i` and `j`: `(k(x_i, x_j) - v_i . v_j) * y_std^2`.

### `GaussianProcessClassifier` (Laplace)

- `estimators`: one binary model for two classes, or one per class (`multi_class="one_vs_rest"`),
  each with `kernel`, `points`. `multi_class="one_vs_one"` (0.22) is written as a
  [`OneVsOneClassifier`](ensembles.md) of the binary models, one per pair of classes, its
  `response` `"predict_proba"`; the file offers `predict` only, as scikit-learn has no
  `predict_proba` for it
- `f_weights` (`y_train_ - pi_`), `W_sr` (`W_sr_`), `L` (`L_`'s lower triangle)

**Output:** Per binary model: `f = K @ f_weights`, `v = L^-1 (W_sr * K)`, `var = k(x, x) - |v|^2`,
then scikit-learn's approximation of the logistic by five error functions. Two classes: `predict` is
the second class where `f > 0`, `predict_proba` `[1 - p, p]`. More: each class's `p`, normalized;
`predict` is the last class with the largest. A row whose variance is 0 within the tolerance isn't
compared.


scikit-learn's `GaussianProcessClassifier.predict_proba` solves with the
whole of `L_` (`scipy.linalg.solve`), but only its lower triangle is the
Cholesky factor. SciPy 1.18's `cholesky(lower=True)` leaves other values
above the diagonal from 33 points up, and they change scikit-learn's
probabilities, often to NaN. The runtime solves with the lower triangle;
the exporter scores a sample on a copy whose `L_` has zeros above it.
