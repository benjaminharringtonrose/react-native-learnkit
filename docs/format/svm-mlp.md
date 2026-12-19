---
title: SVMs and neural networks
group: Model format
---

# SVMs and neural networks

libsvm's kernel SVMs and the multi-layer perceptrons. Each step lists its fields, then what the
runtime computes from them; the rules every step follows are under
[Steps](../model-format.md#steps).

## Kernel SVMs

As scikit-learn's bundled libsvm predicts. Every step has
`support_vectors` (`support_vectors_`, one row each), `kernel`, `gamma`
(the fitted `_gamma`), `coef0` and `degree`. The kernel `K(x, sv)` is
`x . sv` (`linear`), `powi(gamma * x . sv + coef0, degree)` (`poly`;
libsvm's square-and-multiply), `exp(-gamma * sum (x - sv)^2)` (`rbf`) or
`tanh(gamma * x . sv + coef0)` (`sigmoid`).

From 0.22 a model fitted on a sparse matrix (an SVM after a text
vectorizer, say) is written the same way, its support vectors in full, and
matches within the parity tolerance as a dense one does. (scikit-learn
then predicts through libsvm's sparse build.) Each support vector is as
wide as the input, so with a large vocabulary a binary or packed file keeps
the size down.

### `SVR`, `NuSVR`

| Field | Meaning |
| --- | --- |
| `dual_coef` | One per support vector |
| `rho` | `-intercept_` |

**Output:** `predict`: `sum_i dual_coef_i K(x, sv_i) - rho`, summed in support-vector order.

### `OneClassSVM`

- `SVR`'s fields
- plus `offset` (`offset_`)

**Output:** `decision_function`: the sum above. `score_samples`: `decision + offset`. `predict`: 1
when the decision is above 0, else -1.

### `SVC`, `NuSVC`

| Field | Meaning |
| --- | --- |
| `n_support` | Support vectors per class, in class order; the vectors are grouped by class |
| `dual_coef` | `_dual_coef_`, `n_classes - 1` rows of one per support vector |
| `rho` | `-_intercept_`, one per pair of classes `i < j` in order |
| `decision_function_shape` | `"ovr"` or `"ovo"` |
| `break_ties` | — |
| `prob_a`, `prob_b` | `probability=True`'s Platt sigmoids, one per pair, or `null` |

**Output:** Per pair `(i, j)`, libsvm's decision: `sum over class i's vectors of dual_coef[j - 1][t]
K(x, sv_t)`, then class `j`'s with `dual_coef[i][t]`, minus `rho`. `predict`: each pair votes `i`
when its decision is above 0, else `j`; the most votes, the first on a tie (with `break_ties` and
more than two classes, the largest `"ovr"` decision). `decision_function`: two classes, minus the
one decision; `"ovo"`, the pairs' decisions; `"ovr"`, scikit-learn's `_ovr_decision_function(dec <
0, -dec)`. `predict_proba`: per pair `r = min(max(sigmoid(dec * A + B), 1e-7), 1 - 1e-7)`, coupled
by libsvm's `multiclass_probability` (Wu, Lin and Weng's iterative method, as libsvm writes it).


libsvm takes its dot products (`x . sv`, and `rbf`'s sum of squares)
through BLAS, whose summation order depends on the library and CPU, so the
outputs match within the tolerance; `scale` is the sum over the terms of
`|dual_coef| * |K|`, with each kernel value's own error spread
(`|K| * (1 + gamma * sum (x - sv)^2)` for `rbf`; for the others, the size of
`gamma * sum |x * sv|` carried through the kernel's slope), plus `|rho|`.
`multiclass_probability` stops when its error drops below `0.005 /
n_classes`; a row where that test comes within a millionth of the
threshold is unsettled (scikit-learn's last bits decide how many steps
it takes), and `selfTest()` doesn't compare it.

## Multi-layer perceptrons

### `MLPClassifier`, `MLPRegressor`

| Field | Meaning |
| --- | --- |
| `activation` | The hidden layers': `identity`, `logistic`, `tanh` or `relu` |
| `out_activation` | `out_activation_`: `identity` for a regressor, `logistic` for two classes, `softmax` for more |
| `layers` | Per layer, `coef`: `coefs_[i]`, one row per input, one column per unit; `intercept`: `intercepts_[i]` |

**Output:** Per layer, `a @ coef + intercept`, summed over the inputs in order; every layer but the
last then applies `activation` (`logistic` is `1 / (1 + exp(-z))`, scipy's `expit`). `MLPRegressor`
`predict`: the last layer's sums, one per target (`output.targets` is the number of output units).
`MLPClassifier`: two classes, `p = expit(z)`, `predict_proba` `[1 - p, p]` and `predict` class 1
when `p > 0.5`; more, `softmax(z)` (`exp(z - max(z))` divided by its sum), `predict` its largest,
the first on a tie.


scikit-learn multiplies through BLAS, so outputs match within the tolerance.
`scale` follows the errors through the layers: for each unit, the size of
its own terms, `sum |a * w| + |b|`, plus its inputs' sizes carried through
`|w|` (an activation's slope is at most 1), and the largest over the last
layer's units.
