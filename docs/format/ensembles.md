---
title: Ensembles
group: Model format
---

# Ensembles

Steps that hold whole pipelines: voting, stacking, one-vs-rest and one-vs-one, calibration, bagging,
AdaBoost, multi-output wrappers and chains, `TransformedTargetRegressor`. Each step lists its
fields, then what the runtime computes from them; the rules every step follows are under
[Steps](../model-format.md#steps).

## Ensembles

An ensemble holds whole pipelines. Each member is `{"name", "steps"}`, its
`steps` read as a pipeline is (transformers, then one estimator) and given
the ensemble's own input columns. A classifier member was fitted on the
encoded labels, so its class indices are the ensemble's (`output.classes`).

### `VotingClassifier`

| Field | Meaning |
| --- | --- |
| `voting` | `"soft"` or `"hard"` |
| `weights` | One per member, or `null` |
| `estimators` | Classifiers |

**Output:** `predict_proba` (soft): the members' probabilities averaged as `np.average(probas,
axis=0, weights)` takes it (the sum in member order, divided by the count or by the sum of the
weights). `predict`: soft, the class with the largest average; hard, the class with the most votes
(each member's vote weighted), the first on a tie. `transform`: each member's probabilities (soft)
or class (hard), side by side.

### `VotingRegressor`

| Field | Meaning |
| --- | --- |
| `weights` | — |
| `estimators` | Regressors |

**Output:** `predict`: the members' predictions averaged as above. `transform`: each member's
prediction.

### `StackingClassifier`, `StackingRegressor`

| Field | Meaning |
| --- | --- |
| `stack_methods` | Per member: `predict_proba`, `decision_function` or `predict` |
| `passthrough` | — |
| `estimators` | — |
| `final_estimator` | `{"steps"}`, a pipeline |

**Output:** `transform`: each member's output for its method (a classifier's `predict` is the class
index; with two classes, `predict_proba` keeps only the second probability), then, with
`passthrough`, the step's own input (numbers only). The final estimator reads that row, and gives
`predict`, `predict_proba` and `decision_function`.


### `OneVsRestClassifier`

- `response` (`decision_function`, or `predict_proba` for its second probability)
- `estimators` (one binary classifier per class, named by class; one for two classes)
- optional `ties` (`"first"`, or `"last"` for scikit-learn before 1.8) and `zero_sum` (`"zero"`, or
  `"nan"` for scikit-learn before 1.7), both from 0.11

**Output:** `predict`: the class whose member scores highest, the first on a tie (the last with
`"ties": "last"`); with one member, class 1 when its score is above 0 (`decision_function`) or 0.5.
`predict_proba`: each member's second probability (two classes: `[1 - p, p]`), divided by the row's
sum unless it is 0 (then NaN with `"zero_sum": "nan"`). `decision_function`: each member's score.

### `OneVsOneClassifier`

| Field | Meaning |
| --- | --- |
| `response` | As `OneVsRestClassifier` |
| `estimators` | One binary classifier per pair of classes `i < j`, in order, named `"i vs j"`, fitted on 0 for class `i` and 1 for class `j` |

**Output:** `decision_function`, scikit-learn's `_ovr_decision_function`: for each member in order,
its `predict` adds a vote to `i` (0) or `j` (1), and its score is subtracted from `i`'s sum and
added to `j`'s; each class's decision is `votes + sum / (3 * (\|sum\| + 1))`. Two classes: class 1's
decision only. `predict`: the largest decision, the first on a tie; two classes: class 1 when the
decision is above 0 (`decision_function`) or 0.5.

### `CalibratedClassifierCV`

| Field | Meaning |
| --- | --- |
| `method` | `sigmoid`, `isotonic` or `temperature` |
| `calibrated` | One per fold: `steps`, `response`, `logit`, `classes` (the member's classes as indices into `output.classes`), `calibrators`; for `temperature`, `beta` and, with `predict_proba`, `proba_logits` in place of `calibrators` |

**Output:** Per fold, the member's `response` (a binary member's second probability only; with
`logit`, as scikit-learn 1.10 does for a sigmoid, the probability clipped to `[DBL_EPSILON, 1 -
DBL_EPSILON]` then `log(p / (1 - p))`) goes through one calibrator per score: `sigmoid` `{a, b}`
gives `expit(-(a * v + b))`; `isotonic` `{x, y, low, high}` clips `v` to `[low, high]` and
interpolates linearly as scipy's `interp1d` does. Score `c` sets the probability of class
`classes[c]` (plus 1 with two classes). Two classes: `p0 = 1 - p1`; more: divided by their sum
(numpy's order), or `1 / n_classes` each when that is 0; values in `(1, 1 + 1e-5]` become 1.
`predict_proba` is the mean over folds; `predict` its largest, the first on a tie.


### `FixedThresholdClassifier`, `TunedThresholdClassifierCV`

| Field | Meaning |
| --- | --- |
| `estimator` | `{"steps"}`, a binary classifier fitted on the model's labels |
| `response` | `predict_proba` or `decision_function` |
| `threshold` | — |
| `pos_label` | The positive class's index, 0 or 1 |

**Output:** The score is the positive class's probability, or the decision (times -1 when
`pos_label` is 0). `predict`: the positive class when the score is at least `threshold`, else the
other. `predict_proba`, `decision_function` and `predict_log_proba` are the estimator's.

### `AdaBoostClassifier` (0.14)

| Field | Meaning |
| --- | --- |
| `estimators` | Classifiers |
| `weights` | `estimator_weights_`, one per member |
| `norm` | `estimator_weights_.sum()` |

**Output:** SAMME: each member's predicted class scores its weight, every other class `-weight /
(n_classes - 1)`; the scores are summed in member order and divided by `norm`. Two classes:
`decision_function` is the second class's score minus the first's, and `predict` is the second class
when it is above 0; more: the scores, and their largest. `predict_proba`: `softmax([-d/2, d/2])` for
two classes, else `softmax(scores / (n_classes - 1))`. The staged methods divide each stage's sum by
the running sum of the weights, as scikit-learn's do, so their last stage can differ from the method
in the last bits.

### `AdaBoostRegressor` (0.14)

| Field | Meaning |
| --- | --- |
| `estimators` | Regressors |
| `weights` | — |

**Output:** `predict`: the weighted median, as `_get_median_predict`: the members' predictions
sorted (equal ones in member order), their weights summed in that order, and the first prediction
whose sum reaches half the total. `staged_predict`: the same over the first `i` members.

### `BaggingClassifier`, `BaggingRegressor` (0.14)

- `estimators`, each with `features` (`estimators_features_`: the columns it reads, in order) and
- for a classifier: `classes` (its classes as indices into `output.classes`, increasing: a bootstrap
  can miss some)
- `log_proba` (classifier: `"members"` when the members have `predict_log_proba`, else `"proba"`)
- `targets` (regressor, optional, 0.22, `schema_version` 5): the number of targets when above 1;
  each member then predicts them all, and `output.targets` is the same

**Output:** `predict_proba`: per class, the members' probabilities summed (a member without
`predict_proba` adds 1 for its predicted class instead), divided by the number of members;
`predict`: its largest. `decision_function` (when every member has it and knows every class) and a
regressor's `predict`: the members' sum divided by their number (per target). `predict_log_proba`: with
`"members"`, the members' log probabilities combined with numpy's `logaddexp` (classes a member
lacks stay as they are), minus `log(n_members)`; with `"proba"`, `log(predict_proba)`.

### `MultiOutputClassifier` (0.15)

| Field | Meaning |
| --- | --- |
| `estimators` | `[{name, steps}]`, one classifier per output, in order, each fitted on its output's labels: `output.classes[k]` |
| `native` | Optional (0.20), `true` for a classifier scikit-learn fitted on several class columns itself (below); it decides `score` |

**Output:** `predict`: each estimator's class, side by side; `predict_proba` (when every estimator
has it): each estimator's probabilities, one output after another. The exporter also writes a
decision tree, random forest, extra trees or k-neighbours classifier fitted on several class columns
this way, one copy per output with that output's leaf values or labels, and (from 0.20) `"native":
true`, since scikit-learn scores such a model with `accuracy_score`, not a `MultiOutputClassifier`'s
`score`. Such a file offers `predict` and `predict_proba` only (and `score`).

### `OutputCodeClassifier` (0.15)

| Field | Meaning |
| --- | --- |
| `response` | As `OneVsRestClassifier`'s |
| `code_book` | `code_book_`: a row per class, a code per estimator |
| `estimators` | A binary classifier per code-book column, fitted on its codes |

**Output:** Each estimator's score (`decision_function`, or `predict_proba`'s second column);
`predict` is the class whose `code_book` row is nearest the scores in Euclidean distance, the first
on a tie (`pairwise_distances_argmin`). Rows where the nearest two are within rounding of each other
are left out of the parity check: scikit-learn's distances go through a matrix product.

### `ClassifierChain`, `RegressorChain` (0.15)

- `estimators` (`[{name, steps}]`, in chain order)
- `order` (`order_`: the output each estimator predicts), and for a classifier `chain_method`
  (`chain_method_`: `predict`, `predict_proba`, `predict_log_proba` or `decision_function`) and
  `values` (per output, in output order, its classes as numbers)

**Output:** Each estimator reads the row followed by the earlier estimators' values, as
`_BaseChain._get_predictions` stacks them: their predictions (a classifier's class as its number in
`values`), or with another `chain_method` their binary positive-class probability, log probability
or decision value. Outputs come back in output order. `ClassifierChain` (`output.classes` per
output): `predict` a class per output; `predict_proba` and `decision_function` (every estimator
binary and having it) one value per output, the positive class's; `predict_log_proba` the log of
`predict_proba`. `RegressorChain` (`output.targets`): a value per target.

### `MultiOutputRegressor`

| Field | Meaning |
| --- | --- |
| `estimators` | `[{name, steps}]`, one single-target regressor per target, in order |

**Output:** `predict`: each estimator's prediction, side by side. The exporter also writes a linear
model, tree or forest fitted on several targets (`n_outputs_` above 1) this way, one copy per target
holding that target's coefficients or leaf values: each target's arithmetic is independent, so the
outputs are the same.

### `TransformedTargetRegressor`

| Field | Meaning |
| --- | --- |
| `regressor` | `{"steps"}` |
| `inverse` | Operations in order: `{"op": "add" \| "subtract" \| "multiply" \| "divide", "value"}`, or `{"op": "exp" \| "expm1" \| "exp2" \| "square" \| "sqrt" \| "log" \| "log1p"}` |
| `targets` | Optional (0.22): the number of targets, 1 when absent. With more, the regressor predicts that many values a row, and an arithmetic operation's `value` is a number or a list of one per target |
| `transformer` | Instead of `inverse` (0.22, `schema_version` 5): `transformer_` as a list of transformer steps on the targets (a `Pipeline`'s steps in order), each one the runtime can run `inverse_transform` for. The regressor predicts the last step's columns |

**Output:** `predict`: the regressor's prediction, then each operation, on each target. The exporter writes
`inverse_func` (a numpy function; none is `[]`) or the target scaler's `inverse_transform` in its
own order (`StandardScaler`: multiply by `scale_`, add `mean_`; `MinMaxScaler`: subtract `min_`,
divide by `scale_`). Any other transformer (`PowerTransformer`, `QuantileTransformer`, a `Pipeline`,
`PCA` on several targets, ...) is written as `transformer`: the prediction goes through each step's
`inverse_transform`, last step first. Its `scale` is the regressor's times the steepest slope of
those inverses at the prediction.


`CalibratedClassifierCV` with `temperature` (scikit-learn 1.8 and later)
turns each fold's scores into logits: a binary decision `d` gives `[-d, d]`,
and other decisions are used as they are. A probability `p` (with two classes, `[1 - p1, p1]`) gives
`log(p + 1e-12)` with `proba_logits` `"log"` (scikit-learn 1.8, 1.9),
or, with `"multinomial"` (1.10), `p` clipped to
`[DBL_EPSILON, 1 - DBL_EPSILON]` and then `log(p / gmean(p))`. The fold's
probabilities are `softmax(beta * logits)`. A fold lists every class: the
exporter refuses a fold fitted without one as `invalid`, since scikit-learn's
`predict_proba` then has fewer columns than classes (an unstratified `cv`).

Ensembles match scikit-learn within the tolerance; `scale` is the largest
of the members' and the final estimator's. For `CalibratedClassifierCV` it
is a member's scale times its steepest calibrator (`|a|`, or the largest
slope between isotonic thresholds), times `1 / (p (1 - p))` where a logit
reads the probability `p`: near 0 or 1 a logit turns a last-bit
difference into a large one, so scikit-learn's own value is uncertain
there. Output column names follow
scikit-learn's `get_feature_names_out` (`votingclassifier_lr0`, ...).
