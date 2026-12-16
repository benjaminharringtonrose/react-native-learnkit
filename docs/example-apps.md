---
title: Example apps
group: Getting started
---

# Example apps

The repository has three apps. Each one uses the library straight from the repository: `../src` through Metro, and `../cpp` and `../ios` through autolinking.

## `example/`

A React Native 0.89 app. It uses Swift Package Manager on iOS, so there is no CocoaPods step.

| Card | Model | Shows |
|---|---|---|
| **Churn** | `ColumnTransformer` (`OneHotEncoder`; `SimpleImputer` + `StandardScaler`) → 100-tree `RandomForestClassifier` | Live scoring of a row object on every tap with `predictProbaOne`, category pickers built from `featureCategories`, a missing value, a category the model never saw, and the columns the forest sees (`transform` on the preprocessing alone) |
| **Unusual payments** | `IsolationForest` | `scoreSamples` and `predict` |
| **Parity check** | every `.lk.json` in the repository | `selfTestAsync()` on the parity fixtures and the demo models |
| **Benchmark** | the churn pipeline | 100,000 row objects through `predictProbaAsync`, then single-row latency |

All library calls are in `example/src/demo.ts`; `App.tsx` is the UI.

```sh
# from the repository root
npm install
cd example
npm install
npm run ios       # or: npm run android
```

On macOS, `npm install` generates the Swift packages for iOS. The first run downloads React Native's prebuilt XCFrameworks.

### Running the parity check without tapping

For CI, or to check a device quickly, the app can open on the parity check and run it:

```sh
# iOS simulator
xcrun simctl launch booted org.reactjs.native.example.LearnkitExample -LearnkitParity YES

# Android
adb shell am start -a android.intent.action.VIEW -d learnkitexample://parity com.learnkitexample
```

It logs `[learnkit-example] parity: N/N passed` when it's done.

### Its models

`example/scripts/train_models.py` trains the demo models on seeded synthetic data and exports them, each with 50 held-out rows for `selfTest()`:

```sh
pip install -e "../python"
npm run train
```

## `example-expo/`

An Expo SDK 58 development build (CocoaPods on iOS). It loads a `ColumnTransformer` pipeline with `useModel` and runs `selfTest()` on every parity fixture on launch. It shows that the library needs no config plugin.

```sh
# from the repository root
npm install && npm run build
cd example-expo
npm install
npm run ios       # or: npm run android (runs expo prebuild first)
```

It logs `[learnkit-expo] parity: N/N passed`.

## `benchmark/`

An Expo app that runs the example's churn pipeline through react-native-learnkit and through onnxruntime-react-native, and measures load time, latency, batches and JS-thread blocking. Its results are on [Compared with ONNX Runtime](compared-with-onnx.md).

```sh
# from the repository root
npm install && npm run build
cd benchmark
pip install -e ../python -r scripts/requirements.txt
npm run models
npm install
npm run android   # a release build; or: npm run ios
```
