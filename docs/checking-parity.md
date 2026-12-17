---
title: Checking parity
group: Guides
---

# Checking parity

The point of running a scikit-learn model on the device is to get the same answers as scikit-learn. learnkit checks that in two places: in CI against every supported step, and on your device against your own model.

## `selfTest()`

Export with a `sample` and the file carries those rows with the scikit-learn output for every method. `selfTest()` runs them through the model on the device and compares:

```ts
const result = model.selfTest(); // or: await model.selfTestAsync()

result.passed;       // true
result.rows;         // 50
result.methods;      // ['predict', 'predict_proba']
result.values;       // 150 values compared
result.failureCount; // 0
result.failures;     // the first 10 that differ: { method, row, column, expected, actual }
```

A model without a sample (`model.hasSample` is `false`) throws `model has no parity sample; export it with sample=... to use selfTest()`.

### When to run it

- **In development**, once per model, to confirm the export.
- **After a download**, before the first use of a model fetched at runtime.
- **In CI on real devices**, if you run builds on a device farm. The [example app](example-apps.md) has a launch argument that runs the check on start and logs the result.

`selfTest()` covers the methods the file lists. `predict_log_proba`, `inverse_transform`, `decision_path`, `kneighbors`, `radius_neighbors` and the `staged_*` methods, which the runtime adds (see [Methods the runtime adds](model-format.md#methods-the-runtime-adds)), aren't in a sample; CI checks them against scikit-learn on every fixture that has them.

It takes about as long as predicting the sample's rows, so it is fine to run in a release build. The sample adds roughly 100 bytes per row and method to the file.

## The parity rule

Transforms (scalers, imputers, encoders, `Binarizer`, `KBinsDiscretizer`, `PolynomialFeatures`, feature selectors, `ColumnTransformer`) are **bit-identical** to scikit-learn: the C++ repeats the same operations in the same order, with no fused multiply-add. The exceptions are `Normalizer` with the `"l1"` or `"l2"` norm, which scikit-learn computes in an order that depends on the machine, `PowerTransformer`, whose logarithms and exponentials differ in the last bits between maths libraries, and the projections (`PCA`, `IncrementalPCA`, `TruncatedSVD`), which scikit-learn computes through BLAS; they match within the tolerance below. [Model file format](model-format.md#parity) lists which transforms are exact.

Estimator outputs match within a tolerance:

```
|expected − actual| ≤ 1e-9 · max(|expected|, |actual|) + 1e-12 · scale
```

`scale` is the size of the terms the estimator adds up for the row: `|intercept| + Σ|coef · x|` for a linear model, the sum of the sizes of the leaf values reached for a boosted model or a forest regressor, and 1 for probabilities averaged from trees. Some of the scikit-learn arithmetic goes through BLAS or SIMD code whose summation order varies by machine, so the last bits can differ between two Python installs, let alone between Python and a phone. For a classifier's `predict`, a different class counts as a failure unless the two classes' decision values are tied within the same tolerance.

The rule in full, with how each estimator defines `scale`, is in [Model file format](model-format.md#parity).

## In CI

Files from older exporters keep working: `test/compat` holds models written by every released learnkit-export, 0.1.0 onwards, each with its sample, and CI loads and checks every one, so a new runtime never refuses or changes a file an app already ships.

The repository has parity fixtures for every supported step: about 80 small fitted models covering parameters, edge values, missing values and unknown categories. CI regenerates them with each scikit-learn version from 1.6 to 1.10 and checks them in the C++ tests (once more split over four threads) and through the JSI bindings in Hermes. The example apps run the same check on iOS and Android; CI builds them, and the check on a simulator or device is run by hand. See [Testing and contributing](contributing.md).
