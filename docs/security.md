---
title: Security
group: Guides
---

# Security

A model file is data the app may have downloaded, and an input row may hold text a user typed. This page says what the library promises about both, what bounds memory and time, and what stays the app's job.

## What a model file can do

A `.lk.json` or `.lkb` file, or an XGBoost, LightGBM or CatBoost model file, holds numbers, strings and the names of steps this library implements. Loading one never runs code from it:

- **No pickles, no code.** The exporter reads fitted objects in Python and writes plain JSON; the runtime reads only that. There is no expression language, no `eval`, and no way for a file to name a function outside a fixed list (a `FunctionTransformer` is one of [about forty numpy functions by name](format/preprocessing.md)).
- **No files, no network.** A model can't name a path or a URL. `loadModelFromFile` reads the one path the app gives it: a path, or a `file://` URI with an absolute path; any other scheme, `%00` and malformed escapes are refused.
- **A token pattern is not a regex engine.** A text vectorizer's `token_pattern` is a small subset of Python's `re`, limited to 512 characters and 64 items once repeats are written out, and matched with memoized backtracking, so no pattern takes more than time proportional to its size times the text's length.

So the worst a hostile file can do is what any model can: give wrong predictions, or be large and slow.

## What the loader checks

Every file is treated as untrusted, whether it was imported into the bundle or downloaded:

- Every number that becomes a count, an index or a size is checked to be a whole number within bounds before it is used. An index into another array is checked against that array.
- Anything that sizes an allocation is backed by arrays that are in the file. A field can't say "a million columns" without the file holding them, so memory grows with the file's size, not with what it claims.
- Nesting is limited: 256 levels of JSON, 8 of a hashed feature's value, 32 of a kernel's sums and products.
- A binary file's arrays are checked against the buffer's length before they are read.
- A file that loads is safe to run. No method reads outside the model's arrays for any input, including NaN, infinities, unknown categories and text that isn't valid UTF-8.

A file that fails a check is refused with a [`bad_file` or `unsupported`](errors.md) error naming the field. Nothing is half loaded.

## Limits in one place

| Limit | Value |
|---|---|
| Columns a call returns per row | 65,536 |
| A `HashingVectorizer`'s or `FeatureHasher`'s columns | 1,048,576 (2^20) |
| Stored points of a Gaussian process | 65,536 |
| Stored points of a kernel map, a density or a label-propagation model | 1,048,576 |
| A solver's `max_iter` (NMF, sparse coding, LDA) | 1,000,000 |
| A character or word n-gram's length | 32 |
| A token pattern | 512 characters, 32 items, 64 once expanded, counted repeats to 1,000 |
| JSON nesting | 256 |

## What bounds memory and time

**Memory** is in proportion to the file. Loading holds the parsed file and the model built from it for a moment, then only the model. A call allocates its output (rows times the method's columns, at most 65,536 per row) and working space per thread.

**Time is not capped.** A call's cost is the model's size times the rows, and some kinds are slow by nature: a neighbour, kernel or Gaussian process model compares each row with every stored point, and a solver step (NMF, sparse coding, LDA) iterates per row up to its `max_iter`. A file from someone else can therefore be slow on purpose. For a model the app didn't ship:

- load it and call it with the `*Async` methods, which run off the JS thread;
- cap the download's size before loading it;
- pass the expected `sha256`, as below, so only a file you published loads at all.

## Downloaded models

The check that matters is that the file is yours. Publish its SHA-256 (the exporter's `file_sha256`) from a place only you can write to, over HTTPS, and pass it to the loader:

```ts
const model = await loadModelFromFileAsync(file.uri, { sha256 });
```

A file with any other content is refused with `hash_mismatch` before it is parsed. See [Loading models](loading-models.md#downloading-at-runtime). A file with a sample can also be checked against scikit-learn's own outputs with [`selfTest()`](checking-parity.md) before the app switches to it.

## Input rows

Values from users are checked as they are read: a row has the model's features, a number is a number, a category is a string or `null`. A value a step can't take (an infinity where scikit-learn refuses one, for example) is a [`value_error`](errors.md) naming the row, column and step. Text is read as UTF-8, with a damaged sequence read as U+FFFD. A hashed feature's value is read with its own nesting limit.

## How this is tested

- **Fuzzing.** A fuzz target loads arbitrary bytes and, when they load, runs every method the model claims on rows of zeros, missing values, extremes and hostile text, under AddressSanitizer and UndefinedBehaviorSanitizer with a 64 MB allocation cap, so a file that drives a large allocation counts as a failure. CI runs 200,000 mutated model files and three minutes of coverage-guided libFuzzer on every change; a weekly job fuzzes for an hour from a corpus kept between runs; a release gets a longer run of mutations (3.2 million for 0.23). The bindings are swept too: every method of the native model and of the wrapper, on iOS and Android's bindings and the web's, is called with values no app should pass, and must return or throw a `LearnkitError`.
- **Sanitizers.** The whole C++ test suite runs under ASan, UBSan and ThreadSanitizer in CI.
- **Format tests.** The loader's refusals are tested by hand-written files: wrong lengths, indexes out of range, missing fields, counts that don't match their arrays.

## Outside the library's scope

- **The model is readable.** A file in the app bundle or on the device can be extracted. Don't ship a model whose parameters are a secret.
- **Adversarial inputs.** Rows chosen to push a model to a wrong answer are a property of the model, not of the runtime, which reproduces scikit-learn exactly.
- **Transport and storage.** Where a file comes from and who can replace it is the app's design; the hash check is the tool the library gives you.

## Reporting a vulnerability

Please report a security problem privately, through "Report a vulnerability" on the repository's Security tab on GitHub, not in a public issue.
