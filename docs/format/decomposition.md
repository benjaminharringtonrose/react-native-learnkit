---
title: Projections and embeddings
group: Model format
---

# Projections and embeddings

Linear projections, kernel maps and approximations, neighbour graphs and manifold embeddings, and
the transforms that run a solver per row. Each step lists its fields, then what the runtime computes
from them; the rules every step follows are under [Steps](../model-format.md#steps).

## Projections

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
BLAS, so they match within the [parity tolerance](../model-format.md#parity), whose scale is
the size of the terms behind the output: `(abs(x) + abs(mean)) / abs(scale)`
per input column, carried through each map as `sum of size[j] * abs(weights[i][j])`
plus `abs(offset[i])`. They refuse NaN and infinities, as scikit-learn does.

| `type` | `mean` | `scale` | `maps` | `inverse` |
| --- | --- | --- | --- | --- |
| `FastICA` | `mean_` when whitened, else `null` | `null` | `components_` | `mixing_` |
| `FactorAnalysis` | `mean_` | `null` | `components_ / noise_variance_`, then `cov_z.T` as `transform` computes it (`inv(I + Wpsi @ components_.T)`); from 0.22 also `score_samples`, as [PCA's](preprocessing.md#pca-incrementalpca) | none |
| `GaussianRandomProjection`, `SparseRandomProjection` | `null` | `null` | `components_` (written out in full) | `inverse_components_`, or the pseudo-inverse scikit-learn computes when it wasn't kept |
| `NeighborhoodComponentsAnalysis` | `null` | `null` | `components_` | none |
| `PLSSVD` | `_x_mean` | `_x_std` | `x_weights_.T` | none |
| `BernoulliRBM` | `null` | `null` | `components_`, `offset` `intercept_hidden_`; `activation` `"logistic"` | none |
| `SparsePCA`, `MiniBatchSparsePCA` (0.18) | `mean_` | `null` | `(C C^T + ridge_alpha I)^-1 C` with `C` = `components_`: the ridge regression `transform` solves for every row, computed once | `components_.T` |

## Kernel maps and approximations

From 0.17. All but `FeatureAgglomeration` match within the
[parity tolerance](../model-format.md#parity) and refuse NaN and infinities.

### `KernelPCA`, `Nystroem`

| Field | Meaning |
| --- | --- |
| `kernel` | `"linear"`, `"poly"`, `"rbf"`, `"sigmoid"`, `"cosine"` or `"laplacian"`, or from 0.22 `"chi2"` or `"additive_chi2"` (`Nystroem`, `KernelRidge`) |
| `gamma`, `degree`, `coef0` | Resolved: `KernelPCA`'s `gamma_`; for `Nystroem`, scikit-learn's defaults `1 / n_features`, 3 and 1 where they are `None` |
| `points` | `X_fit_` or `components_`, at most 2^20 rows |
| `center` | `KernelPCA`: `{"fit_rows": K_fit_rows_, "fit_all": K_fit_all_}`; else absent |
| `maps` | As a [projection](#projections)'s, from the kernel values: `KernelPCA` `eigenvectors_ / sqrt(eigenvalues_)` transposed (0 where an eigenvalue is 0), `Nystroem` `normalization_` |
| `inverse` | `KernelPCA` with `fit_inverse_transform`: the same kernel fields with `points` `X_transformed_fit_` and `maps` `dual_coef_.T`; else `null` |

**Transform:** `K[i]` = the kernel of `x` and `points[i]`, as scikit-learn's `pairwise_kernels`:
`"linear"` `x . p`; `"poly"` `(x . p * gamma + coef0) ** degree`; `"rbf"` `exp(max(-2 x . p +
sum(x^2) + sum(p^2), 0) * -gamma)`; `"sigmoid"` `tanh(x . p * gamma + coef0)`; `"cosine"` the dot
product of `x` and `p` each divided by its norm (a norm under `10 * DBL_EPSILON` counts as 1);
`"laplacian"` `exp(-gamma * sum(abs(x - p)))`; `"additive_chi2"` `-sum((x - p)^2 / (x + p))` over the
columns where `x + p` isn't 0, and `"chi2"` `exp(that * gamma)` (both for values of at least 0: a
negative one is an error, as in scikit-learn). The exporter reads `Nystroem`'s `kernel_params`
(0.22), with `gamma`, `degree` and `coef0` over them as scikit-learn does; `KernelRidge` ignores
them for a named kernel, as scikit-learn does. With `center`, `K[i] = K[i] - fit_rows[i] - mean(K) +
fit_all`. Then the maps.

### `RBFSampler`, `SkewedChi2Sampler`

| Field | Meaning |
| --- | --- |
| `weights` | `random_weights_.T`: a row per output |
| `offset` | `random_offset_` |
| `factor` | `(2 / n_components) ** 0.5`, or `sqrt(2) / sqrt(n_components)` |
| `skewedness` | `SkewedChi2Sampler`; else `null` |

**Transform:** `cos(sum(x * weights[i]) + offset[i]) * factor`; with `skewedness`, each `x` is first
`log(x + skewedness)`, and a value at or below `-skewedness` is an error.

### `AdditiveChi2Sampler`

| Field | Meaning |
| --- | --- |
| `sample_steps` | — |
| `sample_interval` | Resolved: 0.8, 0.5, 0.4 for 1, 2, 3 steps when `None` |

**Transform:** Per column, `sqrt(x * interval)`, then for each `j` from 1 to `sample_steps - 1`,
`factor * cos(j * interval * log(x))` and `factor * sin(...)`, with `factor = sqrt(2 * x * interval
/ cosh(pi * j * interval))`; all 0 where `x` is 0. Columns in `np.hstack`'s order: the first values
of every column, then each `j`'s cosines, then its sines. A negative value is an error.

### `PolynomialCountSketch`

| Field | Meaning |
| --- | --- |
| `gamma` | — |
| `coef0` | — |
| `n_components` | — |
| `index_hash`, `bit_hash` | `indexHash_`, `bitHash_`: a row per degree, a value per column, plus one for the `sqrt(coef0)` column when `coef0` isn't 0 |

**Transform:** `x * sqrt(gamma)` (and `sqrt(coef0)`) sketched per degree (column `j` adds
`bit_hash[d][j] * x[j]` at `index_hash[d][j]`), then the circular convolution of the degree
sketches, which scikit-learn computes with FFTs; the tolerance scale is the product of the sketches'
sums of absolute values. A column no sum of hashed indices reaches is 0 for every input, where
scikit-learn's FFT leaves rounding noise of about `1e-16`; the exporter refuses a pipeline whose
later steps turn that noise into different outputs for the sample (a scaler fitted on it, a tree
that splits on it).

### `FeatureAgglomeration`

| Field | Meaning |
| --- | --- |
| `labels` | Each input column's cluster, numbered from 0, every cluster used |
| `pooling` | `"mean"`, `"max"`, `"min"` or `"median"` |

**Transform:** Each cluster's columns pooled: `"mean"` sums them in column order (as `np.bincount`)
and divides by their count; `"median"` is the middle value, or the mean of the middle two. Exact.


## Neighbour graphs and manifold embeddings

From 0.18. These steps start from a search over the training points, with
the fields of the [nearest neighbours](neighbors.md#nearest-neighbours) (`points`,
`metric`, `p`) and `n_neighbors`, or, when it is `null`, `radius`. A row
whose neighbours scikit-learn's rounding decides (a tie at the cut-off, a
point on the radius, or, for the Euclidean and cosine distances, a training
point so near that the error in its distance shows) isn't compared. They
refuse NaN and infinities, and match within the [parity tolerance](../model-format.md#parity).

### `KNeighborsTransformer`, `RadiusNeighborsTransformer`

- the search (`KNeighborsTransformer`'s `n_neighbors`, plus one in `"distance"` mode as its
  `transform` asks)
- `mode` (`"distance"` or `"connectivity"`)
- `weights`: always `"uniform"` (the search's own field, which a graph doesn't use)

**Transform:** `kneighbors_graph` or `radius_neighbors_graph` written out: a column per training
point (`kneighborstransformer0`, ...), the distance (or 1) at each neighbour and 0 elsewhere. At
most 2^20 points.

### `Isomap`

- the search (`nbrs_`, with `n_neighbors` or `radius`)
- `geodesic` (`dist_matrix_`: a row per point)
- `center` and `maps` (its `kernel_pca_`'s, as `KernelPCA`'s with a precomputed kernel)

**Transform:** `G[j]` = the smallest `geodesic[i][j] + d_i` over the row's neighbours `i` at
distance `d_i`, then `G = G * G * -0.5`, centred and mapped as a [kernel
map](#kernel-maps-and-approximations). A row with no neighbour within the radius is an error.

### `LocallyLinearEmbedding`

- the search (`nbrs_`, with the step's `n_neighbors`), `reg`
- `embedding` (`embedding_`: a row per point)

**Transform:** scikit-learn's `barycenter_weights`: `C` = each neighbour less `x`, `G = C C^T`, `reg
* trace(G)` (or `reg` when the trace is 0) added to its diagonal, `G w = 1` solved by Cholesky, `w =
w / sum(w)`; then `sum of w_i * embedding[i]` over the neighbours. Every `method` embeds new rows
this way.


## Solver-based transforms

From 0.18. `transform` runs an iterative or greedy solver on each row, as
scikit-learn's does: the same start, updates, iteration limit and stopping
rule. scikit-learn runs `NMF`'s and `MiniBatchNMF`'s on the whole batch
(the start and the stopping test take every row of a call), so its answer
for a row can change slightly with the rows beside it; the runtime gives the
answer for the row alone, which is scikit-learn's for a call with that one
row. The others are per row in scikit-learn too. Outputs match within the
solver tolerance ([Parity](../model-format.md#parity)). A row whose stopping test lands within
`1e-6` of its threshold, or whose solver picks between two candidates
(atoms, variables) within `1e-9` of each other, isn't compared: scikit-learn's
rounding may take the other branch. Output columns are the class name in
lower case and the index.

### `NMF`, `MiniBatchNMF`

| Field | Meaning |
| --- | --- |
| `components` | `H`: a row per output, no negative values |
| `solver` | `NMF`: `"cd"` or `"mu"` |
| `beta_loss` | As a number: 2 frobenius, 1 Kullback-Leibler, 0 Itakura-Saito; 2 with `"cd"` |
| `tol` | — |
| `max_iter` | `MiniBatchNMF`: its `transform_max_iter`, else `max_iter` |
| `l1_reg`, `l2_reg` | The W terms of `_compute_regularization`: `n_features * alpha_W * l1_ratio` and `n_features * alpha_W * (1 - l1_ratio)` |
| `permutations` | `"cd"` with `shuffle`: each iteration's order of the components, drawn from the integer `random_state` |

**Transform:** `W` for the row with `H` fixed. `"cd"`: from zeros, `_update_cdnmf_fast` over the
components (`HHt = H H^T + l2` on the diagonal, `XHt = x H^T - l1`), stopping when the summed
projected gradient falls to `tol` of the first iteration's. `"mu"`: from `sqrt(mean(x) / k)`,
`_multiplicative_update_w`; `NMF` checks the beta divergence every 10 iterations and stops when it
fell by less than `tol` of where it started (and zeroes `W` below `DBL_EPSILON` for `beta_loss <
1`); `MiniBatchNMF` stops when `|W - W_before| / |W| <= tol`. `NMF` refuses negative values, and
zeros for `beta_loss <= 0`.

### `SparseCoder`, `DictionaryLearning`, `MiniBatchDictionaryLearning`

| Field | Meaning |
| --- | --- |
| `dictionary` | `dictionary` or `components_`: a row per atom |
| `algorithm` | `transform_algorithm`: `"threshold"`, `"omp"`, `"lars"` or `"lasso_lars"` |
| `alpha` | Threshold, lasso LARS: `transform_alpha`, else the learner's `alpha`, else 1 |
| `n_nonzero_coefs` | OMP, LARS: `transform_n_nonzero_coefs`, else `min(max(n_features / 10, 1), n_atoms)`, truncated |
| `max_iter` | Lasso LARS: `transform_max_iter` |
| `positive` | `positive_code`; not for OMP or LARS |
| `split_sign` | — |

**Transform:** `cov = dictionary @ x`. `"threshold"`: `sign(cov) * max(abs(cov) - alpha, 0)`,
clipped at 0 when `positive`. `"omp"`: `orthogonal_mp_gram` (`_gram_omp`) on the Gram matrix
`dictionary @ dictionary.T`, stopping at `n_nonzero_coefs` atoms. `"lars"`, `"lasso_lars"`:
scikit-learn's `_lars_path_solver` on the Gram matrix (`Lars(n_nonzero_coefs)`, or `LassoLars(alpha
/ n_features)`), its Cholesky updates, `np.around(corr, 15)`, drops and `cholesky_delete` included.
With `split_sign`, the code's positive part, then its negative part's absolute value. `"lasso_cd"`
isn't supported: scikit-learn's coordinate descent stops on a duality gap, often well short of the
lasso solution (by a fifth of a row's largest code on some data), and its screening and stopping
rules changed in each of 1.8, 1.9 and 1.10, so its codes depend on the version. `"lasso_lars"`
finds the lasso solution exactly.

### `LatentDirichletAllocation`

| Field | Meaning |
| --- | --- |
| `exp_dirichlet_component` | `exp_dirichlet_component_`: a row per topic |
| `doc_topic_prior` | `doc_topic_prior_` |
| `max_doc_update_iter` | — |
| `mean_change_tol` | — |

**Transform:** `_update_doc_distribution` for the row from ones (`random_init=False`): over the
row's non-zero columns, `norm_phi = exp_doc_topic @ E + DBL_EPSILON`, `doc = exp_doc_topic * ((x /
norm_phi) @ E.T)`, then `doc + prior` and `exp(psi(doc) - psi(sum(doc)))` with scikit-learn's own
`psi` (after AS 103), until the mean change is below `mean_change_tol`; then `doc / sum(doc)`.
Refuses negative values.


`Binarizer`, `Normalizer`, `KBinsDiscretizer` and `PolynomialFeatures` refuse
NaN and infinities, as scikit-learn does. `PowerTransformer` passes NaN
through and refuses infinities; Box-Cox refuses values at or below 0.

Scalers pass NaN through, as scikit-learn does. `SimpleImputer` with numeric or
string `missing_values` refuses NaN, as scikit-learn does. On a category column
(strategy `most_frequent` or `constant`), its statistic is a string, and
`missing_values` may be a string.
