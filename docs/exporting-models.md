---
title: Exporting models
group: Guides
---

# Exporting models

`learnkit-export` turns a fitted estimator or `Pipeline` into a `.lk.json` file, or a binary `.lkb` file for large models. It reads the fitted attributes in Python and writes plain JSON; the app never sees a pickle.

## `export`

```python
from learnkit_export import export

doc = export(pipeline, "churn.lk.json", sample=X_test[:50])
```

- `estimator`: a fitted estimator, or a `Pipeline` whose steps are all [supported](supported-models.md). Nested pipelines are flattened, and `"passthrough"` steps are dropped.
- `path`: where to write the file. With `path=None` nothing is written, and you get the document back as a dict. A path ending in `.lkb` writes a [binary file](loading-models.md#binary-files-for-large-models).
- `sample`: optional input rows, a DataFrame or a 2-D array. The file stores them with the scikit-learn output for every method, so the app can check itself with [`selfTest()`](checking-parity.md). 20 to 100 held-out rows is plenty. Whole-number columns are scored as floats, since the app passes JavaScript numbers.
- `metadata`: an optional dict of your own fields, such as a model version, the training date or metrics. The app reads it as `model.metadata`. It must be plain JSON: string keys, and strings, finite numbers, booleans, `None`, lists and dicts. Anything else, such as NaN, a `datetime` or a numpy integer, is refused rather than converted.

- `text_feature`: the name of the input of a pipeline that starts with a text vectorizer and was fitted on a list of strings (`"text"` by default). The app's rows hold the text under that name: `{ text: "Where is my order?" }`. Its sample is a list of strings too. A vectorizer inside a `ColumnTransformer` reads a named DataFrame column instead.
- `hashed_feature` (from 0.20): the name of the input of a pipeline that starts with a `FeatureHasher` (`"features"` by default). The app's rows hold each sample under that name, as `FeatureHasher` takes it: `{ features: { city: "paris", visits: 3 } }`, or a list of names or of `[name, value]` pairs. Its sample is a list of those. A `FeatureHasher` inside a `ColumnTransformer` reads a named DataFrame column instead.

- `packed`: `True` writes long lists of numbers as base64 of their binary values ([packed arrays](model-format.md#packed-arrays)). Models made mostly of float arrays, such as linear models on many features, TF-IDF classifiers, neighbours and networks, come out about 45% smaller and load faster; tree models change little. A packed file needs react-native-learnkit 0.8 or later; older versions refuse it and say to upgrade. A packed file is still JSON, so the app can `import` it as before; for a large model a binary file (`binary`, below) is smaller and loads faster, and is the better choice when the app can ship the model as an asset.

- `binary`: `True` writes a binary file whatever the path's extension, `False` writes JSON. By default, a path ending in `.lkb` is binary. A binary file loads several times faster than JSON for a large model and needs react-native-learnkit 0.19 or later; `to_binary(document)` gives its bytes from a document.

- `target_encoder`: the fitted `LabelEncoder`, `LabelBinarizer` or `MultiLabelBinarizer` that encoded `y` before the classifier was fitted, so the app gets the original labels rather than the codes. It isn't a pipeline step: it only renames the classes in the file.

```python
le = LabelEncoder().fit(y)
model.fit(X, le.transform(y))
export(model, "plan.lk.json", target_encoder=le)  # model.classes: ['free', 'pro', 'team']

mlb = MultiLabelBinarizer().fit(tags)                # tags: [('sport',), ('tech', 'food'), ...]
OneVsRestClassifier(LogisticRegression()).fit(X, mlb.transform(tags))
export(ovr, "tags.lk.json", target_encoder=mlb)      # model.outputNames: ['food', 'sport', 'tech']
```

  A `LabelEncoder`, or a `LabelBinarizer` of two classes, renames the classes; for a classifier with several outputs, pass a list with one encoder (or `None`) per output. A `MultiLabelBinarizer`, or a `LabelBinarizer` of more than two classes, writes a 0/1 column per label, so the model fitted on it is multilabel: the file names each output, `outputNames` in the app, and `predict` gives 0 or 1 per name.

`build_document(estimator, sample=..., metadata=..., text_feature=..., packed=..., target_encoder=...)` returns the same dict without writing anything.

`file_sha256(path)` gives the SHA-256 of a written file. Publish it with the file, so the app can check that it loads exactly that file (see [Downloading at runtime](loading-models.md#downloading-at-runtime)):

```python
from learnkit_export import export, file_sha256

export(pipeline, "churn-v7.lk.json", sample=X_test[:50], metadata={"version": 7})
print(file_sha256("churn-v7.lk.json"))
```

## What goes in the file

- **The input columns**, in training order. A DataFrame gives the column names; a plain array gives `x0`, `x1`, and so on. Columns that an encoder (or a string `SimpleImputer`) reads first become `"category"` features, which take strings in the app, together with the categories the encoder knows. A column a text vectorizer reads becomes a `"text"` feature, which takes a whole document as a string. Every other column is a `"number"` feature, booleans included: from 0.22 the app may pass `true` and `false` there, or 1 and 0.
- **The steps**, each with its fitted parameters at full double precision.
- **The output**: the task (`classification`, `regression`, `anomaly_detection`, `transform` or `clustering`), the methods the model has, and the class labels for a classifier.
- **Versions**: the schema version, and the exporter and scikit-learn versions it was written with.
- **Your metadata**, if you passed some.
- **The sample**, if you passed one.

The full layout is in [Model file format](model-format.md). A random forest with 100 trees of depth 8 is about 1 MB.

## Text

A text classifier is a vectorizer and a model:

```python
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

pipeline = make_pipeline(CountVectorizer(ngram_range=(1, 2)), LogisticRegression()).fit(texts, intents)
export(pipeline, "intents.lk.json", sample=held_out_texts[:50], text_feature="message")
```

The app reads text as Python does: `str.lower()`, `strip_accents`
(`"unicode"` or `"ascii"`), then the words of the token pattern
(`analyzer="word"`) or character n-grams (`"char"`, `"char_wb"`), by the
Unicode rules of the Python you export with. Python 3.10 to 3.14 work;
export with the Python you trained with, since the rules changed between
them for some rare characters. Settings the runtime can't repeat are refused
by name: a custom `analyzer`, `tokenizer`, `preprocessor` or `strip_accents`
(Python code), and token patterns outside the subset of `re` the runtime
runs: literal characters, `.`, `\w`, `\d`, `\s` and their negations, sets
like `[a-z#@]`, groups (one capturing), lookarounds, `\b`, `^`, `$`, greedy
and lazy repeats and `|` (so `r"\S+"`, `r"#(\w+)"` and
`r"(?<![\d.])\b[a-z]+\b"` work; backreferences and inline flags don't).
See [Token patterns](format/text.md#token-patterns).

`TfidfVectorizer`, and `TfidfTransformer` after a `CountVectorizer`, export
the same way, with their fitted `idf_`. Vocabulary size costs file size
(each term, and a coefficient per class) but little time: the runtime works
on a message's own words. `max_features` keeps both small.

`HashingVectorizer` has no vocabulary to store, but the model after it has
a coefficient per column for each class: with the default 2²⁰ columns, a
linear model's file is tens of megabytes. Choose `n_features` for the file
size you want (2¹⁴ to 2¹⁸ is typical). `alternate_sign` makes some
values negative, which `MultinomialNB` and `TfidfTransformer(sublinear_tf=True)`
can't take; scikit-learn refuses or returns NaN there too.

## Columns the pipeline drops

If the pipeline starts with a `ColumnTransformer` that drops some columns (with `remainder="drop"` or a `"drop"` transformer), those columns are left out of the file. The app doesn't have to provide them, and its rows may still include them: keys that aren't features are ignored.

## What it refuses

The exporter would rather fail in Python than produce a file the app can't reproduce:

- `UnsupportedStepError`: a step has no exporter. The message names the step and its position, and lists what is supported.
- `ExportError` for everything else, with a message that names the problem:
  - the model isn't fitted;
  - a classifier's labels are booleans or other objects (use strings or numbers), or it was fitted on one class;
  - a parameter is infinite, which strict JSON can't hold;
  - the sample doesn't have the model's columns, or has a string in a column the model reads as a number.

From 0.22 every `ExportError` (and `UnsupportedStepError`) has a `reason`, which says what kind
of refusal it is:

| `reason` | Meaning |
| --- | --- |
| `python_code` | It is Python code: a custom function, kernel, metric, analyzer or class (another library's estimator), which a file can't hold. Use a built-in option, or do that work in the app |
| `random` | It draws random numbers when it predicts (`DummyClassifier(strategy="stratified")`, `IterativeImputer(sample_posterior=True)`), which no file can repeat |
| `training_only` | It has no prediction for new rows (`DBSCAN`, `LocalOutlierFactor(novelty=False)`) |
| `not_recorded` | The fitted object doesn't keep what the runtime needs (a search with `refit=False`, a CatBoost model with text features, which CatBoost saves only in its binary format) |
| `unmatchable` | scikit-learn's own result depends on things the runtime can't repeat: the batch a row came in, BLAS rounding left in outputs, or a solver whose stopping rules change with each version (`transform_algorithm="lasso_cd"`) |
| `limit` | The file format or the runtime's bounds can't hold it: an infinite parameter, a column read as two types, more than 2^20 hashed features |
| `invalid` | The model, sample or arguments are wrong, or scikit-learn itself can't run them |
| `not_yet` | The runtime could run it but doesn't yet. No refusal gives this reason since 0.22 (the [list](supported-models.md#not-supported-yet) is empty); it stays so code that checks for it keeps working |

`FunctionTransformer` with a function is never supported: it is arbitrary Python. Do that work in the app before calling the model, or rewrite it with supported steps.

## Versions

Export in the environment the model was fitted in, with scikit-learn 1.6 to 1.10. The file records both versions, and the app shows them as `model.sklearnVersion` and `model.exporterVersion`.

A file's `schema_version` says which runtime can read it. A newer runtime reads older files; an older runtime refuses a newer file with a message that says to upgrade. Files are written with version 1, which every release reads, unless `packed=True` packed something (version 2, react-native-learnkit 0.8 and later) or the model is a classifier with several outputs (version 3, react-native-learnkit 0.15 and later).

## Checking a file in Python

To see what the app will read, open the file as JSON, or export with `path=None`:

```python
doc = export(pipeline)
doc["input"]["features"]   # [{'name': 'plan', 'type': 'category', 'categories': [...]}, ...]
[s["type"] for s in doc["steps"]]   # ['ColumnTransformer', 'RandomForestClassifier']
doc["output"]   # {'task': 'classification', 'methods': [...], 'classes': ['churn', 'stay']}
```
