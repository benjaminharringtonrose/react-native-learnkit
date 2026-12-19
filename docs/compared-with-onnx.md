---
title: Compared with ONNX Runtime
group: Getting started
---

# Compared with ONNX Runtime

The usual way to run a scikit-learn model in a mobile app is to convert it to ONNX with skl2onnx and run it with ONNX Runtime (onnxruntime-react-native). The [benchmark app](example-apps.md#benchmark) runs the same pipelines through both: the churn pipeline (a `ColumnTransformer` and a random forest), and since v0.8 a k-nearest-neighbours classifier and an RBF `SVC`.

## Summary

The churn pipeline, release builds, median of three runs (December 2026):

| | react-native-learnkit | onnxruntime-react-native 1.24.3 |
|---|---|---|
| Matches scikit-learn | identical on 1,000 rows (k-NN within 2.2e-16, SVC 5.9e-14) | off by up to 0.015 in probability (k-NN 0.072, SVC 1.2e-6) |
| One row, Pixel 7 | **5.1 µs** | 566 µs |
| One row, iPhone 17 | **1.7 µs** | 45 µs |
| 10,000 rows async, Pixel 7 | **26 ms** | 47 ms |
| 10,000 rows async, iPhone 17 | **6.6 ms** | 20 ms |
| Load the 1 MB pipeline, Pixel 7 | **33 ms** | 74 ms (+84 ms to decode the bundled bytes) |
| Load the 1 MB pipeline, iPhone 17 | 32 ms | **16 ms** (+54 ms to decode the bundled bytes) |
| Native code, arm64 | 1.7 MB | 36.3 MB |
| Sync calls | yes, and from worklets | no: every call is async |
| iOS | yes | yes, with two workarounds (see [Setup](#setup)) |
| String category inputs | yes | no (see [Setup](#setup)) |
| Models | the [supported steps](supported-models.md) | anything that converts to ONNX, including neural networks |

## Choosing

**react-native-learnkit** fits when the model is a scikit-learn pipeline on tabular data and you want exactly the answers scikit-learn gives: scoring single rows as the user types, small binaries, and rows that are plain objects with strings and gaps.

**ONNX Runtime** fits when you also run neural networks, need a step learnkit doesn't support, or want its float32 kernels for very large models.

## Accuracy

skl2onnx converts this pipeline in float32 only: ONNX Runtime has no float64 `Imputer`. Its probabilities differ from the scikit-learn probabilities by up to 0.015, and 971 of 1,000 rows differ by more than 1e-9 on a Pixel 7 (978 on an iPhone 17). That is enough to flip a prediction close to a threshold. learnkit computes in double precision in the scikit-learn order of operations, and matched every row exactly.

The other two models show the same. ONNX Runtime's k-NN graph computes distances in float32, so where two training points are nearly as close to a row it can pick a different neighbour: its probabilities are off by up to 0.072. Its SVC is off by up to 1.2e-6. learnkit's k-NN is off by 2.2e-16 at most, and its SVC by 5.9e-14, within the [parity tolerance](model-format.md#parity) for sums that scikit-learn hands to BLAS.

## Speed

One row costs ONNX Runtime about 566 µs on a Pixel 7 and 45 µs on an iPhone 17, mostly fixed overhead: building tensors and an async round trip. learnkit's sync call takes 5.1 µs and 1.7 µs, 110× and 27× less.

For batches, ONNX Runtime runs the forest in float32 across several threads. learnkit's async calls split a batch across a [worker pool](async-and-threads.md#worker-threads) in double precision. They are faster at 10,000 rows too: 26 ms against 47 ms on the Pixel 7, 6.6 ms against 20 ms on the iPhone.

| Median of three runs | learnkit, Pixel 7 | ONNX Runtime, Pixel 7 | learnkit, iPhone 17 | ONNX Runtime, iPhone 17 |
|---|---|---|---|---|
| k-NN (5,000 points, 16 features), one row | **55 µs** | 31 ms | **24 µs** | 3.4 ms |
| k-NN, 1,000 rows async | **32 ms** | 209 ms | **14 ms** | 81 ms |
| k-NN, load | **15 ms** | 43 ms | **4.3 ms** | 13 ms |
| SVC (2,322 support vectors), one row | **37 µs** | 1.06 ms | **16 µs** | 45 µs |
| SVC, 1,000 rows async | **20 ms** | 47 ms | **7.6 ms** | 11 ms |
| SVC, load | 88 ms | **24 ms** | **4.5 ms** | 7.8 ms |

The one measure ONNX Runtime wins on the Pixel 7 is loading the SVC: learnkit loads it from an imported object, which is turned back into text first. From a file it loads faster ([Loading models](loading-models.md)).

## Size

ONNX Runtime's Android library is 36.3 MB for arm64 alone. learnkit's C++ core links into the app's own module library, which is 1.7 MB in total for the benchmark app, learnkit included (486 KB in v0.3 and 859 KB in v0.8, before most of the models it runs now).

## Setup

Getting onnxruntime-react-native 1.24.3 to run this pipeline needed these workarounds, as of December 2026:

- **No string tensors.** The binding can't pass string inputs to ONNX Runtime, so the ONNX copy of the pipeline takes category codes, and the app maps strings to codes first.
- **No string outputs.** A classifier with string labels has a string label output, which the binding can't return either; the app fetches only the probabilities.
- **Gradle 9.** The package doesn't build with Gradle 9 (Expo SDK 58) without a patch.
- **Autolinking.** Expo's autolinking skips the package; the app registers it by hand.
- **iOS.** The ONNX Runtime CocoaPod downloads from a server whose TLS certificate doesn't match its host name, so `pod install` fails; the benchmark takes the same framework from Microsoft's NuGet package instead. The binding's iOS module is also written for the old bridge, which React Native 0.88 no longer has, and needs a patch to find the JS runtime.

learnkit needs none of this: rows go in as objects, and the library has no binaries to download.

## Limits of this comparison

- Three models on two phones (a Pixel 7 and an iPhone 17), release builds, December 2026. Every number, with its range over the runs, is in the [benchmark's README](https://github.com/benjaminharringtonrose/react-native-learnkit/tree/main/benchmark#results).
- ONNX Runtime's time includes building its input tensors from the same row objects, which is how an app would call it.
- The JS-thread measurements can't resolve anything below one frame; see [Async and threads](async-and-threads.md#measuring-it-yourself).

## Reproducing

```sh
cd benchmark
pip install -e ../python -r scripts/requirements.txt
npm run models
npm install
npm run android   # or: npm run ios
```

Use release builds, as these scripts do. On Android the app logs each section of results as a line of JSON starting with `[learnkit-bench-section]`. A release build on an iPhone doesn't show `console.log`, so the app also writes its results to `Documents/learnkit-bench.json` in its container. The full write-up is in `benchmark/README.md`.
