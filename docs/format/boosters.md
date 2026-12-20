---
title: XGBoost, LightGBM and CatBoost
group: Model format
---

# XGBoost, LightGBM and CatBoost

Models from the boosting libraries, read from each library's own model. Each step lists its fields,
then what the runtime computes from them; the rules every step follows are under
[Steps](../model-format.md#steps).

## XGBoost and LightGBM

### `XGBClassifier`, `XGBRegressor`, `XGBRFClassifier`, `XGBRFRegressor`

- `booster`: XGBoost's own model, the object `Booster.save_raw("json")` writes, holding at least
  `learner.learner_model_param` (`num_feature`, `num_class`, `base_score`; `num_target` may be
  there), `learner.objective.name`
- and `learner.gradient_booster`: `{"name": "gbtree", "model": ...}` or `{"name": "dart", "gbtree":
  {"model": ...}, "weight_drop": [...]}`. A `model` has `trees` (per tree `left_children`,
  `right_children`, `split_indices`, `split_conditions`, `default_left`, and for categorical splits
  `split_type`, `categories`, `categories_nodes`, `categories_segments`, `categories_sizes`; for a
  multi-output tree, `tree_param.size_leaf_vector` and `leaf_weights`)
- `tree_info` (each tree's output)
- optionally `gbtree_model_param.num_parallel_tree` and `weight_drop` (XGBoost 3.4 keeps DART
  weights here). The exporter keeps only these fields
- or (0.22) `{"name": "gblinear", "model": {"weights": [...]}}`: `(num_feature + 1) * outputs`
  float32 weights, `weights[feature * outputs + g]`, then each output's bias
- `probabilities` (optional, 0.22): `true` for an `XGBClassifier` with `binary:hinge` or
  `multi:softmax`, whose `predict_proba` is then the wrapper's (below); without it such a model
  predicts classes only, as XGBoost's own file does
- `sorted_quantiles` (optional, 0.23, `schema_version` 6): `false` for a model with several
  `quantile_alpha` from XGBoost before 3.4, whose outputs stay as the trees give them; absent
  (or `true`), they are put in rising order, as XGBoost does from 3.4. For XGBoost's own model
  file, its `version` decides
- `missing` (optional, 0.22, `schema_version` 5): the wrapper's `missing` when it isn't NaN. A
  value equal to it once both are rounded to float32 is missing, as NaN still is (XGBoost's
  `DMatrix(missing=...)`)

**Output:** XGBoost's arithmetic, in float32: a feature is rounded to float32 and goes left when `x
< split_condition`, a missing one by `default_left`. Each output starts at `base_score` turned into
a margin (`-log(1/p - 1)` for `binary:logistic` and `reg:logistic`, `log(p)` for `count:poisson`,
`reg:gamma`, `reg:tweedie`) and adds its trees' leaves in tree order (a DART leaf times its weight,
then added). Then `1 / (1 + exp(-m))` (logistic), `exp(m)` (poisson, gamma, tweedie), or a softmax
whose terms are summed in double (`multi:softprob`). Classifier, two classes: `predict_proba` `[1 -
p, p]` in float32, `predict` class 1 when `p > 0.5`; more: the softmax, `predict` its largest, the
first on a tie. Several targets (`num_target`): an output per target, from a tree per target or,
with `multi_strategy="multi_output_tree"`, from trees whose leaves hold a value per output
(`size_leaf_vector` of them; a leaf's `right_children` is its vector's index in `leaf_weights`, read
as float32), added to every output. A multilabel `XGBClassifier` (classes `[0, 1]` per label,
`binary:logistic`): `predict_proba` each label's probability, `predict` 1 where it is above 0.5.
`decision_function`: the margins before the transform (`output_margin=True`), one per output.
`apply`: per tree, the number of the leaf it reaches, as XGBoost numbers nodes (`apply`).

From 0.22, `gblinear`: each output is `psum = bias + base margin`, then `psum += x * w` for each
feature in order, skipping missing ones, in float32 (XGBoost's `Pred`); no `apply`. The objectives
the wrapper fits beyond those above: `binary:logitraw` (`predict` class 1 when the margin is above
0.5, as `XGBClassifier` has it; no `predict_proba`), `binary:hinge` (`predict` class 1 when the
margin is above 0; `predict_proba` `[1 - c, c]` of that class), `multi:softmax` (`predict` the
largest margin, the first on a tie; `predict_proba` scipy's `softmax` of the float32 margins:
`exp(m - max)` in float32, their float32 sum, each divided by it), `reg:quantileerror` with several
`quantile_alpha` (an output each, sorted ascending unless `sorted_quantiles` is `false`), and
`survival:cox` (`exp(m)`).

### `LGBMClassifier`, `LGBMRegressor`

- `booster`: LightGBM's model text (`Booster.model_to_string()`), of which the exporter keeps the
  lines read: `num_class`, `num_tree_per_iteration`, `max_feature_idx`, `objective`,
  `average_output`, and per `Tree=`: `num_leaves`, `num_cat`, `split_feature`, `threshold`,
  `decision_type`, `left_child`, `right_child`, `leaf_value`, `cat_boundaries`, `cat_threshold`, and
  for linear trees `is_linear`, `leaf_const`, `num_features`, `leaf_features`, `leaf_coeff`

**Output:** LightGBM's arithmetic, in double: a feature goes left when `x <= threshold`;
`decision_type` says whether the split is categorical (the category, truncated to an integer, is in
the node's bitset; negative ones go right), where a missing value goes, and whether missing means
NaN, zero (`|x| <= 1e-35`) or nothing (NaN counts as 0). A linear tree's leaf (`is_linear=1`) is
`leaf_const` plus each of its `num_features` coefficients times its feature, in order
(`leaf_features` and `leaf_coeff` hold every leaf's, one leaf after another), or `leaf_value` when
one of those features is NaN. The leaves are added in tree order (averaged over iterations for
random forests). Then `1 / (1 + exp(-sigmoid * s))` (`binary`, `multiclassova`, `cross_entropy`), a
softmax (`multiclass`), `exp(s)` (`poisson`, `gamma`, `tweedie`), `sign(s) * s^2` (`reg_sqrt`) or
`log(1 + exp(s))` (`cross_entropy_lambda`). Classifier, two classes: `predict_proba` `[1 - p, p]`,
`predict` class 1 when `p > 1 - p`; more: the probabilities, `predict` the largest.
`decision_function`: the sums before the transform, not averaged for random forests
(`raw_score=True`), one per output. `apply`: per tree, the number of the leaf it reaches, as
LightGBM numbers leaves (`pred_leaf=True`).

### `XGBRanker`, `LGBMRanker`

- `XGBRegressor`'s fields (`XGBRanker`) or `LGBMRegressor`'s fields (`LGBMRanker`), with a ranking objective: `rank:ndcg`,
  `rank:pairwise` or `rank:map` for XGBoost, `lambdarank` or `rank_xendcg` for LightGBM

**Output:** as the regressor's, from 0.22: no transform follows the trees, so `predict` and
`decision_function` are both the raw score, one per row; `apply` as the regressor's. The file's task
is `regression`, without `score`: a ranker's own `score` is a ranking metric over query groups,
which the rows of a call don't carry.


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
categories in the model from 3.1; LightGBM in `pandas_categorical`. From
0.22 the booster may come after other steps, such as a `ColumnTransformer`
with pandas output that scales the numbers and passes the category columns
through (by name or as its remainder): the coding `ColumnTransformer` goes
right before the booster, on the columns the booster was fitted on.

## CatBoost

### `CatBoostClassifier`, `CatBoostRegressor`

- `loss`: the model's loss function (`Logloss`, `CrossEntropy`, `MultiClass`, `MultiClassOneVsAll`,
  and from 0.22 `Focal`, `MultiLogloss` and `MultiCrossEntropy` for a classifier; `RMSE`, `MAE`,
  `Quantile`, `LogLinQuantile`, `MAPE`, `Lq`, `Huber`, `Expectile`, `LogCosh`, `Poisson`, `Tweedie`,
  `MultiRMSE`, `MultiQuantile` and from 0.22 `RMSEWithUncertainty`, `Cox`, `SurvivalAft`, `RMSPE` and
  `MultiRMSEWithMissingValues` for a regressor, whose `predict` is the raw score)
- `probability_threshold` (optional, 0.22): a binary classifier's `set_probability_threshold`,
  between 0 and 1. A file with it is `schema_version` 5, since an older runtime would ignore it.
  CatBoost's own JSON keeps it as text in `model_info.binclass_probability_threshold`
- `model`: CatBoost's own model, the object `save_model(path, format="json")` writes, of which the
  exporter keeps what is read: `features_info.float_features` (`feature_index`,
  `flat_feature_index`, `borders`, `has_nans`, `nan_value_treatment`)
- `features_info.categorical_features` (`feature_index`, `flat_feature_index`, and `values` when the
  feature is one-hot)
- `features_info.ctrs` (`identifier`, `elements`, `ctr_type`, `prior_numerator`,
  `prior_denomerator`, `shift`, `scale`, `target_border_idx`, `borders`)
- `oblivious_trees` (per tree `splits` and `leaf_values`) or
- for `grow_policy` `Depthwise` and `Lossguide`: `trees` (nested nodes: `split`, `left`, `right`, or
  a leaf's `value`)
- `ctr_data` (per CTR identifier `hash_map`, `hash_stride`, `counter_denominator`) and
  `scale_and_bias` (`[scale, [a bias per output]]`)

**Output:** CatBoost's arithmetic. A float feature is rounded to float32 and passes a border when `x
> border`; NaN is below every border, or above every one when the feature has `has_nans` and
`nan_value_treatment` `"AsTrue"` (`nan_mode="Max"`). A categorical feature is hashed (below); a
one-hot split passes when the hash is its `value`. A CTR looks its key up in its table and gives
`((count in class + prior_numerator) / (total + prior_denomerator) + shift) * scale` in float32,
which passes a border when greater. A split names its feature and border by `split_index`, counted
over the float features' borders, then the one-hot values, then the CTRs' borders. In a symmetric
tree split `i` is bit `i` of the leaf's index; in the others a row goes right when the split passes.
The raw score is `scale * (the leaves, added in tree order in double) + bias`, per output. `predict`
is the raw score, its `exp` for `Poisson` and `Tweedie`, and for a classifier the class with the
largest raw score (class 1 when a binary model's is above 0, or from 0.22 above
`log(t / (1 - t))` for a `probability_threshold` `t`; `predict_proba` doesn't change). For
`RMSEWithUncertainty` (0.22) `predict` is `[raw mean, exp(2 * raw spread)]`, the mean and the
variance, as `CatBoostRegressor.predict` gives them, and there's no `score`. `predict_proba`: `1 / (1 + exp(-raw))`
for `Logloss`, `CrossEntropy`, `Focal` and each class of `MultiClassOneVsAll` (not normalised, as CatBoost),
the softmax for `MultiClass`. `decision_function`: the raw scores
(`prediction_type="RawFormulaVal"`). `apply` (symmetric trees only): each tree's leaf index,
`calc_leaf_indexes`. Multilabel (0.22, `MultiLogloss` and `MultiCrossEntropy`, the output's
`classes` `[0, 1]` per label): `predict_proba` each label's `1 / (1 + exp(-raw))`,
`predict_log_proba` its `-log(1 + exp(-raw))`, `predict` 1 where the raw score is above 0.

### `CatBoostRanker`

- `CatBoostRegressor`'s fields, with a ranking `loss`: `YetiRank`, `YetiRankPairwise`,
  `PairLogit`, `PairLogitPairwise`, `QueryRMSE`, `QuerySoftMax`, `LambdaMart` or `StochasticRank`

**Output:** from 0.22, the raw score for every loss: `predict` and `decision_function` are both
`CatBoostRanker.predict` (`RawFormulaVal`), `apply` as the regressor's. The task is `regression`,
without `score` (`CatBoostRanker.score` is NDCG over query groups). CatBoost's own JSON with a
ranking loss loads as a `CatBoostRanker`.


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
the leaves a row reaches. The exporter refuses text and embedding features
(CatBoost saves such a model only in its binary `.cbm` format, not JSON) and
a custom objective (`python_code`). `score` is accuracy
for a classifier and scikit-learn's R² for a regressor; with several
targets that is the mean of each target's R², where CatBoost's own `score`
pools the targets.
