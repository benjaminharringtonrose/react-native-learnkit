---
title: Encoders and ColumnTransformer
group: Model format
---

# Encoders and ColumnTransformer

The category encoders, and `ColumnTransformer` and `FeatureUnion`. Each step lists its fields, then
what the runtime computes from them; the rules every step follows are under
[Steps](../model-format.md#steps).

## Encoders

An encoder's `categories` holds one list per column: `categories_`, strings
for a category column, numbers for a number column, `null` for the missing
category. The exporter records what the scikit-learn `transform` gives for each
category and for an unknown value, so `drop`, infrequent categories
(`min_frequency`, `max_categories`) and `handle_unknown` come down to a
lookup.

### `OneHotEncoder`

| Field | Meaning |
| --- | --- |
| `categories` | — |
| `widths` | Output columns per input column |
| `columns` | Per column, per category: the output column it sets to 1 within the column's block, or `null` for none, as for a dropped category |
| `unknown` | Per column: the output column an unknown value sets, or `null` for none |
| `unknown_error` | `handle_unknown="error"` |

**Transform:** Each column becomes a block of `widths[j]` zeros; a category sets `columns[j][k]` to
1. An unknown value sets `unknown[j]`, or is an error when `unknown_error`. Every column of a block
is set by some category or by `unknown[j]`, as in scikit-learn; a wider block is refused.

### `TargetEncoder`

| Field | Meaning |
| --- | --- |
| `categories` | — |
| `encodings` | Per column, per category: its values, one per class for a multiclass target, else one |
| `unknown` | `target_mean_`: one value, or one per class |

**Transform:** Category `k` of column `j` becomes `encodings[j][k]`; any other value, including a
missing one that isn't a category, becomes `unknown`. Each column gives one output column per value,
side by side. This is `transform`; `fit_transform`'s cross-fitted encoding is for training only.

### `OrdinalEncoder`

| Field | Meaning |
| --- | --- |
| `categories` | — |
| `codes` | Per column, per category: its output, `null` for NaN, as `encoded_missing_value=np.nan` gives for the missing category |
| `unknown_error` | — |
| `unknown_value` | A number or `null` |

**Transform:** Category `k` becomes `codes[j][k]`; an unknown value becomes `unknown_value`, or is
an error when `unknown_error`.


A missing value (`null`) is the missing category when the list has one, and
an unknown value otherwise, as in sklearn.

## ColumnTransformer

### `ColumnTransformer`

`transformers` lists, in output order, the transformers that output
columns: `{ "name", "columns", "steps" }`, the input columns it selects (by
index) and the transformers it runs on them in order (`[]` for
`"passthrough"`). Their outputs are put side by side. Input columns no
transformer selects are dropped (`remainder="drop"`); `"drop"` transformers
and ones that select no columns are left out. A nested `Pipeline` is
flattened into `steps`, and an identity `FunctionTransformer` is left out.
A transformer may carry a `weight` (its `transformer_weights` entry;
`schema_version` 4): its output columns are each multiplied by it, as
scikit-learn's `res * weight`.

### `FeatureUnion`

Written the same way: `transformers`, each `{ "name", "steps" }` (and an
optional `weight`, which needs no new version: an older runtime refuses the
step) with no `columns`: every transformer reads every input column.
`"drop"` transformers are left out, and `"passthrough"` is `[]`.

### Sparse rows, wide outputs and dropped columns

A vectorizer's output is mostly zeros. The runtime keeps it as the
nonzero values and their columns, as scikit-learn's sparse rows do, through
the steps that can read that (`TfidfTransformer`, the linear models and the
discrete naive Bayes models), and writes it out in full before any other
step; the results are the same bits either way. A message scored by a
50,000-term `TfidfVectorizer` and a linear model costs the work of its own
words, not of the vocabulary.

No method may give more than 65,536 (2¹⁶) columns per row; a file that
would is refused when it loads. This matters for `HashingVectorizer`, whose
`n_features` (2²⁰ by default) no array in the file backs: a model after it
reads that many columns, but its transform alone would return megabytes a
row.

A vectorizer reads one text column, named as a string
(`("text", CountVectorizer(), "message")`), as scikit-learn needs.

When the first step is a `ColumnTransformer`, the input columns it drops
are not features of the file: an app needn't send them, and its row objects
may carry them anyway (keys that aren't features are ignored).
