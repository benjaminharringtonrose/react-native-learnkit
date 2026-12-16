---
title: Troubleshooting
group: Reference
---

# Troubleshooting

Every error from the library starts with `[react-native-learnkit]` and names what is wrong: the field, the row, the feature or the step.

## Installation

**`failed to install the JSI bindings`**: the native module isn't in the app binary.

- Rebuild the app after installing; a JavaScript reload doesn't add native code.
- iOS with CocoaPods: run `pod install` in `ios/`, then rebuild.
- Expo: use a development build (`npx expo run:ios`); Expo Go doesn't include the module.
- Check that the New Architecture is on. It is the default since React Native 0.76, but an app can turn it off (`newArchEnabled=false` in `android/gradle.properties`, or `RCT_NEW_ARCH_ENABLED=0` for pods).

**Two copies of React Native.** In a monorepo, or when the library is linked from a folder, Metro can pick up a second `react-native`, which fails in confusing ways. Make sure only the app's copy resolves; the example apps' `metro.config.js` files show one way.

## Loading

| Message | Cause |
|---|---|
| `not a learnkit model file` | the text isn't a `.lk.json` file: a different file, or an HTML error page from a download |
| `model file has schema_version N but this runtime reads up to M` | the file is newer than the library; upgrade react-native-learnkit |
| `step N (...) is not supported by this version of react-native-learnkit` | the file uses a step this version doesn't know; upgrade, or export without it |
| a message naming a field, for example `'steps[1].coef'` | the file was edited or truncated; export it again |
| `cannot open model file '…': No such file or directory` | the path is wrong, or the download hasn't finished; check the path you pass to `loadModelFromFile` |
| `'content://…' is a content: URI, not a file path` | copy the file to the app's cache or documents directory first, and pass that file's path |
| `model file '…': …` | the file opened, but its contents are wrong: the rest of the message says what; often a partial download or an HTML error page saved as the model |

## Predicting

| Message | Fix |
|---|---|
| `row N has no 'x' (use null for a missing value)` | every row needs every feature in `model.featureNames`; check the spelling, or pass `null` |
| `row N: 'x' must be a string or null (got a number)` | `x` is a category feature; pass the string the model was fitted with |
| `row N: 'x' must be a number or null (got a string)` | `x` is a number feature; convert it before calling |
| `row N: 'x' is missing (null or NaN), and step K (...) doesn't accept missing values` | add a `SimpleImputer` to the pipeline, or fill the value in the app |
| `row N: 'x' has a category that step K (OneHotEncoder) didn't see in fitting, and its handle_unknown is 'error'` | the encoder was fitted with `handle_unknown="error"`; see [Strings the model never saw](categories-and-missing.md#strings-the-model-never-saw) |
| `this model has category features ('x'), which a Float64Array can't hold` | pass row objects |
| `this model has no predict_proba (it supports: ...)` | the scikit-learn model doesn't have that method either; for example `LinearSVC` has no `predict_proba` |
| `model has been disposed` | the model was disposed, possibly by `useModel` when its component unmounted |

## Predictions don't match Python

Run `model.selfTest()` on the device first. If it passes, the app reproduces scikit-learn on the sample, and the difference is in the input. Check, in order:

1. **Column values.** Log the row you pass and compare it with the DataFrame row in Python. Common causes: a number sent as a string, a different unit, a date encoded differently.
2. **Missing values.** `null` in JavaScript must correspond to `NaN` or `None` in Python. `0` and `''` are values, not missing.
3. **Category spellings.** `'Pro'` and `'pro'` are different categories, and an unknown one is handled by `handle_unknown`.
4. **The model version.** `model.sklearnVersion` and `model.exporterVersion` tell you which export the app has.

If `selfTest()` fails, please open an issue with the file (or a smaller one that fails the same way) and `result.failures`.

## Performance

- Use the `*Async` methods for batches of thousands of rows and for large models. See [Async and threads](async-and-threads.md).
- For numeric models and large batches, a `Float64Array` avoids building row objects.
- Load once and keep the model: loading is milliseconds to hundreds of milliseconds, while a row is microseconds.
- Ship models over about 1 MB as text rather than imported JSON. See [Loading models](loading-models.md#bundling-a-model-with-the-app).
- Measure in a release build. In a debug build, the C++ is unoptimized and the JS runs without bytecode.
