---
title: Compared with ONNX Runtime
group: Getting started
---

# Compared with ONNX Runtime

The usual way to run a scikit-learn model in a mobile app is to convert it to ONNX with skl2onnx and run it with ONNX Runtime (onnxruntime-react-native). The [benchmark app](example-apps.md#benchmark) runs the same pipelines through both: the churn pipeline (a `ColumnTransformer` and a random forest), and since v0.8 a k-nearest-neighbours classifier and an RBF `SVC`.

## Summary

| | react-native-learnkit | onnxruntime-react-native 1.24.3 |
|---|---|---|
| Matches scikit-learn | identical on 1,000 rows (k-NN within 2.2e-16, SVC 5.9e-14) | off by up to 0.015 in probability (k-NN 0.072, SVC 1.2e-6) |
| One row | **6.1 µs** | 561 µs |
| 10,000 rows, async | 52 ms | **49 ms** |
| Load the 1 MB pipeline | 53 ms | 58 ms (+89 ms to decode the bundled bytes) |
| Native code, arm64 | 859 KB | 36.3 MB |
| iOS | yes | yes, with two workarounds (see [Setup](#setup)) |
| String category inputs | yes | no (see [Setup](#setup)) |
| Models | the [supported steps](supported-models.md) | anything that converts to ONNX, including neural networks |

## Choosing

**react-native-learnkit** fits when the model is a scikit-learn pipeline on tabular data and you want exactly the answers scikit-learn gives: scoring single rows as the user types, small binaries, and rows that are plain objects with strings and gaps.

**ONNX Runtime** fits when you also run neural networks, need a step learnkit doesn't support, or score very large batches where its multithreaded float32 kernels pull ahead.

## Accuracy

skl2onnx converts this pipeline in float32 only: ONNX Runtime has no float64 `Imputer`. Its probabilities differ from the scikit-learn probabilities by up to 0.015, and 971 of 1,000 rows differ by more than 1e-9 on a Pixel 7 (981 on the emulator). That is enough to flip a prediction close to a threshold. learnkit computes in double precision in the scikit-learn order of operations, and matched every row exactly.

The other two models show the same. ONNX Runtime's k-NN graph computes distances in float32, so where two training points are nearly as close to a row it can pick a different neighbour: its probabilities are off by up to 0.072. Its SVC is off by up to 1.2e-6. learnkit's k-NN is off by 2.2e-16 at most, and its SVC by 5.9e-14, within the [parity tolerance](model-format.md#parity) for sums that scikit-learn hands to BLAS.

## Speed

One row costs ONNX Runtime about 560 µs on a Pixel 7, mostly fixed overhead: building tensors and an async round trip. learnkit's sync call takes about 6 µs there, around 90× less.

For batches, ONNX Runtime runs the forest in float32 across several threads. learnkit's async calls split a batch across a [worker pool](async-and-threads.md#worker-threads) in double precision, and take a little longer at 10,000 rows (52 ms against 49 ms).

| Pixel 7, median of three runs | learnkit | ONNX Runtime |
|---|---|---|
| k-NN (5,000 points, 16 features), one row | **47 µs** | 24.7 ms |
| k-NN, 1,000 rows async | **27 ms** | 205 ms |
| SVC (2,322 support vectors), one row | **40 µs** | 1.06 ms |
| SVC, 1,000 rows async | **29 ms** | 47 ms |

On the iPhone 17 learnkit takes 18 µs and 14 µs for one row.

## Size

ONNX Runtime's Android library is 36.3 MB for arm64 alone. learnkit's C++ core links into the app's own module library, which is 859 KB in total for the benchmark app in v0.8, learnkit included (486 KB in v0.3, before the transformers, text and v0.8's models).

## Setup

Getting onnxruntime-react-native 1.24.3 to run this pipeline needed these workarounds, as of December 2026:

- **No string tensors.** The binding can't pass string inputs to ONNX Runtime, so the ONNX copy of the pipeline takes category codes, and the app maps strings to codes first.
- **No string outputs.** A classifier with string labels has a string label output, which the binding can't return either; the app fetches only the probabilities.
- **Gradle 9.** The package doesn't build with Gradle 9 (Expo SDK 58) without a patch.
- **Autolinking.** Expo's autolinking skips the package; the app registers it by hand.
- **iOS.** The ONNX Runtime CocoaPod downloads from a server whose TLS certificate doesn't match its host name, so `pod install` fails; the benchmark takes the same framework from Microsoft's NuGet package instead. The binding's iOS module is also written for the old bridge, which React Native 0.88 no longer has, and needs a patch to find the JS runtime.

learnkit needs none of this: rows go in as objects, and the library has no binaries to download.

## Limits of this comparison

- One pipeline, one Android phone (a Pixel 7), release builds, December 2026. ONNX Runtime has been measured on the iOS simulator but not yet on an iPhone; those numbers and learnkit's iPhone numbers are in the [benchmark's README](https://github.com/benjaminharringtonrose/react-native-learnkit/tree/main/benchmark#results).
- ONNX Runtime's time includes building its input tensors from the same row objects, which is how an app would call it.
- The JS-thread measurements can't resolve anything below one frame; see [Async and threads](async-and-threads.md#measuring-it-yourself).

## Reproducing

```sh
cd benchmark
pip install -e ../python -r scripts/requirements.txt
npm run models
npm install
npm run android
```

The app logs its results as one line of JSON starting with `[learnkit-bench]`. The full write-up is in `benchmark/README.md`.
