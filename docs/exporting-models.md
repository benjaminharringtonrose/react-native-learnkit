---
title: Exporting models
group: Guides
---

# Exporting models

`learnkit-export` turns a fitted estimator or `Pipeline` into a `.lk.json` file. It reads the fitted attributes in Python and writes plain JSON; the app never sees a pickle.

## `export`

```python
from learnkit_export import export

doc = export(pipeline, "churn.lk.json", sample=X_test[:50])
```

- `estimator`: a fitted estimator, or a `Pipeline` whose steps are all [supported](supported-models.md). Nested pipelines are flattened, and `"passthrough"` steps are dropped.
- `path`: where to write the file. With `path=None` nothing is written, and you get the document back as a dict.
- `sample`: optional input rows, a DataFrame or a 2-D array. The file stores them with the scikit-learn output for every method, so the app can check itself with [`selfTest()`](checking-parity.md). 20 to 100 held-out rows is plenty.
- `metadata`: an optional dict of your own fields, such as a model version, the training date or metrics. The app reads it as `model.metadata`. It must be plain JSON: string keys, and strings, finite numbers, booleans, `None`, lists and dicts. Anything else, such as NaN, a `datetime` or a numpy integer, is refused rather than converted.

`build_document(estimator, sample=..., metadata=...)` returns the same dict without writing anything.

`file_sha256(path)` gives the SHA-256 of a written file. Publish it with the file, so the app can check that it loads exactly that file (see [Downloading at runtime](loading-models.md#downloading-at-runtime)):

```python
from learnkit_export import export, file_sha256

export(pipeline, "churn-v7.lk.json", sample=X_test[:50], metadata={"version": 7})
print(file_sha256("churn-v7.lk.json"))
```

## What goes in the file

- **The input columns**, in training order. A DataFrame gives the column names; a plain array gives `x0`, `x1`, and so on. Columns that an encoder (or a string `SimpleImputer`) reads first become `"category"` features, which take strings in the app, together with the categories the encoder knows. Every other column is a `"number"` feature.
- **The steps**, each with its fitted parameters at full double precision.
- **The output**: the task (`classification`, `regression`, `anomaly_detection`, `transform` or `clustering`), the methods the model has, and the class labels for a classifier.
- **Versions**: the schema version, and the exporter and scikit-learn versions it was written with.
- **Your metadata**, if you passed some.
- **The sample**, if you passed one.

The full layout is in [Model file format](model-format.md). A random forest with 100 trees of depth 8 is about 1 MB.

## Columns the pipeline drops

If the pipeline starts with a `ColumnTransformer` that drops some columns (with `remainder="drop"` or a `"drop"` transformer), those columns are left out of the file. The app doesn't have to provide them, and its rows may still include them: keys that aren't features are ignored.

## What it refuses

The exporter would rather fail in Python than produce a file the app can't reproduce:

- `UnsupportedStepError`: a step has no exporter. The message names the step and its position, and lists what is supported.
- `ExportError` for everything else, with a message that names the problem:
  - the model isn't fitted;
  - a classifier's labels are booleans or other objects (use strings or numbers);
  - a parameter is infinite, which strict JSON can't hold;
  - the sample doesn't have the model's columns.

`FunctionTransformer` with a function is never supported: it is arbitrary Python. Do that work in the app before calling the model, or rewrite it with supported steps.

## Versions

Export in the environment the model was fitted in, with scikit-learn 1.6 to 1.10. The file records both versions, and the app shows them as `model.sklearnVersion` and `model.exporterVersion`.

A file's `schema_version` says which runtime can read it. A newer runtime reads older files; an older runtime refuses a newer file with a message that says to upgrade.

## Checking a file in Python

To see what the app will read, open the file as JSON, or export with `path=None`:

```python
doc = export(pipeline)
doc["input"]["features"]   # [{'name': 'plan', 'type': 'category', 'categories': [...]}, ...]
[s["type"] for s in doc["steps"]]   # ['ColumnTransformer', 'RandomForestClassifier']
doc["output"]   # {'task': 'classification', 'methods': [...], 'classes': ['churn', 'stay']}
```
