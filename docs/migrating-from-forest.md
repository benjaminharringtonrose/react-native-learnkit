---
title: Migrating from react-native-forest
group: Guides
---

# Migrating from react-native-forest

react-native-learnkit runs the XGBoost and LightGBM models react-native-forest runs, from the same files, with the same results. Its evaluator is forest's, and forest's test models are part of learnkit's test suite. react-native-forest won't get new versions; this page maps its API onto learnkit's.

## Install

```sh
npm uninstall react-native-forest
npm install react-native-learnkit
```

As with forest, there's no other setup: rebuild the app (`npx react-native run-ios`, `run-android`, or a new Expo development build). learnkit needs the New Architecture and React Native 0.88 or newer (see [Installation](installation.md)).

## Your model files stay as they are

`loadModel` and the other loaders take what `save_model` writes, as forest's did: XGBoost JSON and UBJSON (`.ubj`) and LightGBM's model text, told apart by their first bytes. Every objective forest ran loads, including ranking, survival, `binary:hinge`, `multi:softmax` and multi-quantile models, and so do XGBoost files from before 3.0. See [XGBoost and LightGBM files](loading-models.md#xgboost-and-lightgbm-files).

```ts
// forest
import { loadModel } from 'react-native-forest';
// learnkit
import { loadModel } from 'react-native-learnkit';

const model = loadModel(modelJson); // unchanged
```

| forest | learnkit |
|---|---|
| `loadModel(text \| bytes)` | `loadModel(source)`: a string, an `ArrayBuffer` or a `Uint8Array`, or an imported JSON object |
| `loadModelAsync(...)` | `loadModelAsync(...)` |
| `loadModelFromFile(path)`, `loadModelFromFileAsync(path)` | the same, plus `{ sha256 }` to check a download |
| | `useModel(source)` and `useModelFromFile(path)`: a model loaded off the JS thread for a component, freed on unmount |

If your model came from a scikit-learn pipeline (`XGBClassifier` after a `ColumnTransformer`, say), you can now export the whole pipeline with [learnkit-export](exporting-models.md) and pass raw app data instead of preprocessed features.

## Predicting

learnkit names its methods after scikit-learn's. A model loaded from a library file is treated as the scikit-learn wrapper (`XGBClassifier`, `LGBMRegressor`, …) would treat it.

| forest | learnkit |
|---|---|
| `predict(X)` on a classifier (probabilities) | `predictProba(X)`: one value per class, so a binary model gives two per row (forest's value is the second) |
| `predict(X)` on a regressor or ranker | `predict(X)` |
| `predict(X)` with `multi:softmax` (class index) | `predict(X)` |
| | `predict(X)` on a classifier: the predicted class (`0`, `1`, …) |
| `predict(X, { rawScore: true })` | `decisionFunction(X)` |
| `predictLeaf(X)` | `apply(X)` |
| `predict(X, { iterationBegin, iterationEnd })` | load with `{ iterationRange: [begin, end] }` (see below) |
| `predictOne(row)` | `predictOne(row)`, `predictProbaOne(row)` |
| `predictRows(rows)` | the same methods with an array of row objects |
| `predictAsync(X)` | `predictAsync(X)`, and an `*Async` form of every method |

## Input

| forest | learnkit |
|---|---|
| `Float32Array` or `Float64Array`, row-major | `Float64Array`, row-major, read in place. Convert a `Float32Array` with `Float64Array.from(x)`; XGBoost rounds to float32 anyway, so the results don't change |
| a row as an array in feature order | a `Float64Array` of that row |
| a row as an object keyed by feature name | the same; a key that's absent is an error, not a missing value (use `null`), so a misspelled name can't score silently as missing |
| `null`, `undefined` or `NaN` for missing | `null` (`NaN` in a `Float64Array`) |

Feature names are the ones in the model file, as in forest: the names it was trained with, otherwise `f0`, `f1`, … (XGBoost) or `Column_0`, `Column_1`, … (LightGBM). `model.featureNames` lists them.

Results for an array of row objects come back as arrays (`number[]`, or `number[][]` for several values per row); for a `Float64Array`, as a flat `Float64Array`. See [Predicting](predicting.md).

## Iteration ranges

forest took `iterationBegin` and `iterationEnd` on each call. In learnkit the range is a load option, and every method of that model uses it:

```ts
// forest
model.predict(X, { iterationBegin: 0, iterationEnd: 100 });
// learnkit
const first100 = loadModel(modelJson, { iterationRange: [0, 100] });
first100.predictProba(X);
```

It means what XGBoost's `iteration_range=(begin, end)` means (LightGBM's `start_iteration=begin, num_iteration=end - begin`). To compare ranges, load the model once per range.

## Threads

forest's `numThreads` has no counterpart. Sync calls run on the calling thread. The `*Async` methods run on a background thread pool and split a large batch over it by rows, which doesn't change any result. See [Async and threads](async-and-threads.md).

## Model information

| forest | learnkit |
|---|---|
| `format` | `metadata.library` (`'xgboost'` or `'lightgbm'`) |
| `objective` | `metadata.objective` |
| `numFeatures`, `featureNames` | `featureNames.length`, `featureNames` |
| `numOutputs` | `classes.length` for a classifier, `targets` for a regressor |
| `numTrees`, `numIterations`, `memoryUsage` | not available |
| `dispose()` | `dispose()` |

`model.task` says whether the model loaded as a classifier or a regressor, and `model.methods` which methods it has.

## Checking parity

A library file has no parity sample, so `selfTest()` throws for it, and `useModelFromFile` doesn't run it. To check a model on the device against Python, export it with learnkit-export, which stores a sample of the library's own outputs in the file (see [Checking parity](checking-parity.md)).

