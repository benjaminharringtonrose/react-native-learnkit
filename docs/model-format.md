---
title: Model file format
group: Reference
---

# Model file format (`.lk.json`, schema version 1)

A `.lk.json` file is a fitted scikit-learn model or `Pipeline`, written by
`learnkit-export` and read by the C++ runtime (`cpp/Model.cpp`). It is plain
JSON: numbers, strings, names and structure, never code. The app never loads
a pickle.

The exporter (`python/learnkit_export`) and the runtime are tested against
each other, and both check `schema_version`.

## Example

```json
{
  "format": "learnkit",
  "schema_version": 1,
  "exporter_version": "0.0.1",
  "sklearn_version": "1.10.0",
  "input": {
    "features": [
      { "name": "tenure_months", "type": "number" },
      { "name": "plan", "type": "category" }
    ]
  },
  "steps": [{ "type": "StandardScaler" }, { "type": "LogisticRegression" }],
  "output": {
    "task": "classification",
    "classes": ["stay", "churn"],
    "methods": ["predict", "predict_proba", "decision_function"]
  },
  "sample": {
    "inputs": [{ "tenure_months": 14, "plan": "pro" }],
    "outputs": { "predict": ["stay"], "predict_proba": [[0.8, 0.2]] }
  }
}
```

## Fields

| Field | Type | Required | Meaning |
| --- | --- | --- | --- |
| `format` | `"learnkit"` | yes | Identifies the file |
| `schema_version` | integer | yes | Version of this spec. The runtime refuses a file newer than it reads |
| `exporter_version` | string | yes | `learnkit-export` version that wrote the file |
| `sklearn_version` | string | yes | scikit-learn version the model was fitted with |
| `input.features` | array | yes | One entry per input column, in order: `name` (unique, from `feature_names_in_`, or `x0`, `x1`, ... for array input) and `type` (`"number"` or `"category"`) |
| `steps` | array | yes | Pipeline steps in order, each `{ "type": <sklearn class name>, ...fitted parameters }`. Step parameters are specified per step as they're added (M1 on) |
| `output.task` | string | yes | `classification`, `regression`, `anomaly_detection` or `transform` |
| `output.classes` | array | classifiers only | `classes_` of the final estimator, strings or numbers |
| `output.methods` | array | yes | Methods the model supports: any of `predict`, `predict_proba`, `decision_function`, `transform`, `score_samples`, `apply` |
| `sample` | object | no | Parity sample: `inputs` (rows keyed by feature name, `null` for missing) and `outputs` (one array per method, one entry per input row) |

## Numbers

- Numbers are written with Python's `repr`, the shortest text that reads back
  to the same double, so the runtime sees exactly the fitted values.
- Missing values in a sample are `null`. Non-finite parameters are written as
  `NaN`, `Infinity` and `-Infinity`, which the runtime's parser accepts.
- Numbers are never written as strings; the runtime rejects them.

## Compatibility

- A runtime reads every `schema_version` up to its own (`schemaVersion` on
  `globalThis.__learnkit`).
- Adding an optional field doesn't change the version. Changing the meaning of
  a field, or adding a required one, does.
- To change the version, update `kSchemaVersion` in `cpp/Model.h`,
  `SCHEMA_VERSION` in `python/learnkit_export/_format.py`, and this page.
