---
title: Compared with ONNX Runtime
group: Internals
---

# Compared with ONNX Runtime

The usual way to run a scikit-learn model in a mobile app is to convert it to ONNX with skl2onnx and run it with ONNX Runtime (onnxruntime-react-native). The [benchmark app](example-apps.md#benchmark) runs the same pipeline through both.

## Summary

| | react-native-learnkit | onnxruntime-react-native 1.24.3 |
|---|---|---|
| Matches scikit-learn | identical on 1,000 rows | off by up to 0.015 in probability |
| One row | **7.3 µs** | 565 µs |
| 10,000 rows, async | 61 ms | **43 ms** |
| Load the 1 MB pipeline | 53 ms | 58 ms (+89 ms to decode the bundled bytes) |
| Native code, arm64 | under 500 KB | 36.3 MB |
| iOS | yes | its CocoaPod fails to install (see [Setup](#setup)) |
| String category inputs | yes | no (see [Setup](#setup)) |
| Models | the [supported steps](supported-models.md) | anything that converts to ONNX, including neural networks |

## Choosing

**react-native-learnkit** fits when the model is a scikit-learn pipeline on tabular data and you want exactly the answers scikit-learn gives: scoring single rows as the user types, small binaries, and rows that are plain objects with strings and gaps.

**ONNX Runtime** fits when you also run neural networks, need a step learnkit doesn't support, or score very large batches where its multithreaded float32 kernels pull ahead.

## Accuracy

skl2onnx converts this pipeline in float32 only: ONNX Runtime has no float64 `Imputer`. Its probabilities differ from the scikit-learn probabilities by up to 0.015, and 971 of 1,000 rows differ by more than 1e-9 on a Pixel 7 (981 on the emulator). That is enough to flip a prediction close to a threshold. learnkit computes in double precision in the scikit-learn order of operations, and matched every row exactly.

## Speed

One row costs ONNX Runtime about 565 µs on a Pixel 7, mostly fixed overhead: building tensors and an async round trip. learnkit's sync call takes about 7 µs there, around 77× less.

For batches, ONNX Runtime runs the forest in float32 across several threads. learnkit's async calls split a batch across a [worker pool](async-and-threads.md#worker-threads) in double precision, and take about 40% longer at 10,000 rows (61 ms against 43 ms).

## Size

ONNX Runtime's Android library is 36.3 MB for arm64 alone. learnkit's C++ core links into the app's own module library, which is 486 KB in total for the benchmark app, learnkit included.

## Setup

Getting onnxruntime-react-native 1.24.3 to run this pipeline needed these workarounds, as of December 2026:

- **No string tensors.** The binding can't pass string inputs to ONNX Runtime, so the ONNX copy of the pipeline takes category codes, and the app maps strings to codes first.
- **No string outputs.** A classifier with string labels has a string label output, which the binding can't return either; the app fetches only the probabilities.
- **Gradle 9.** The package doesn't build with Gradle 9 (Expo SDK 58) without a patch.
- **Autolinking.** Expo's autolinking skips the package; the app registers it by hand.
- **iOS.** The ONNX Runtime CocoaPod downloads from a server whose TLS certificate doesn't match its host name, so `pod install` fails.

learnkit needs none of this: rows go in as objects, and the library has no binaries to download.

## Limits of this comparison

- One pipeline, one Android phone (a Pixel 7), release builds, December 2026. ONNX Runtime couldn't be measured on iOS; learnkit's iPhone numbers are in the [benchmark's README](https://github.com/benjaminharringtonrose/react-native-learnkit/tree/main/benchmark#results).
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
