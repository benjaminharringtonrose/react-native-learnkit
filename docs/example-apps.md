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

If the iOS build stays at "Resolve Package Graph" with `xcodebuild` busy, the other apps are installed too: `example-expo/node_modules/react-native-learnkit` and `benchmark/node_modules/react-native-learnkit` are links back to the repository's root, which is the Swift package, so the package scan goes round in circles. Remove the two links for the build (`npm install` in those apps puts them back). An app that installs the package from npm has no such link.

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

An Expo SDK 58 development build (CocoaPods on iOS). It loads a `ColumnTransformer` pipeline with `useModel` and runs `selfTest()` on every parity fixture on launch. It also loads models from files, and runs the [worklet functions](worklets.md) on Reanimated's UI runtime and on a worker runtime, comparing them with the JS thread. It shows that the library needs no config plugin.

Its **Worklets** tab has two demos:

- **Gesture callback:** a swipe pad. When a pan ends, a logistic regression scores its translation and velocity on the UI thread: left, right, up, down or tap.
- **Frame processor:** a VisionCamera 5 frame processor takes the mean brightness of a 3×3 grid over each frame. A 25-tree random forest then says where the light is: left, center, right, even or dark. This needs a phone; a simulator has no camera.

`scripts/train_worklet_models.py` trains both models on synthetic data and writes them to `models/`.

Its **Messages** tab routes a message to a support inbox: billing, delivery, account, feedback or spam. A `TfidfVectorizer` (words and word pairs) and a `LogisticRegression` score the text on every keystroke with `predictProbaOne({ message })`, on the JS thread, and the tab shows the time per call. The model was trained on synthetic messages in English, Spanish, French, German and some Japanese, with capitals and emoji, so the runtime's [lowercasing and word splitting](exporting-models.md#text) are exercised too. `scripts/train_message_model.py` writes it to `models/messages.lk.json`.

```sh
# from the repository root
npm install && npm run build
cd example-expo
npm install
npm run ios       # or: npm run android (runs expo prebuild first)
```

It logs `[learnkit-expo] parity: N/N passed`, `[learnkit-expo] files: N/N passed`, `[learnkit-expo] worklets: N/N passed` and `[learnkit-expo] messages: N/N passed` (the message model's parity sample, and the time to score one message: under 1 ms in a release build).

## `benchmark/`

An Expo app that runs the example's churn pipeline through react-native-learnkit and through onnxruntime-react-native, and measures load time, latency, batches and JS-thread blocking. It also times a text classifier (TF-IDF on 20,000 terms and a 10-class logistic regression) on 1,000 messages, after checking it against scikit-learn. Its results are on [Compared with ONNX Runtime](compared-with-onnx.md).

```sh
# from the repository root
npm install && npm run build
cd benchmark
pip install -e ../python -r scripts/requirements.txt
npm run models
npm install
npm run android   # a release build; or: npm run ios
```
