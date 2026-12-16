# react-native-learnkit example

A React Native 0.89 app that runs scikit-learn pipelines on device:

| Card | Model | Shows |
| --- | --- | --- |
| **Churn** | `ColumnTransformer` (`OneHotEncoder`, `SimpleImputer` + `StandardScaler`) → 100-tree `RandomForestClassifier` | Live scoring of a plain row object on every tap (`predictProbaOne`), category pickers built from `featureCategories`, a missing value (`null`), an unseen category, and the columns the forest sees (`transform` on the preprocessing alone) |
| **Unusual payments** | `IsolationForest` | `scoreSamples` and `predict` |
| **Parity check** | every `.lk.json` in the repository | `selfTestAsync()` on the 80 parity fixtures in [`../test/fixtures`](../test/fixtures) and the demo models: scikit-learn's outputs, embedded in each file, against this device's |
| **Benchmark** | churn pipeline | 100,000 row objects with `predictProbaAsync` (off the JS thread), then single-row latency |

All library usage is in [`src/demo.ts`](src/demo.ts). [`App.tsx`](App.tsx) is the UI.

## Run it

```sh
# from the repository root
npm install
cd example
npm install

npm run ios       # or: npm run android
```

The iOS project uses Swift Package Manager, so there is no CocoaPods step. On macOS, `npm install` runs [`scripts/setup-ios.js`](scripts/setup-ios.js), which runs `npx react-native spm` to generate the Swift packages in the gitignored `ios/build/` folder. The first run downloads React Native's prebuilt XCFrameworks. After that, `npm run ios` and Xcode builds of `ios/LearnkitExample.xcodeproj` keep the packages in sync.

The app uses the library straight from the repository (`../src` for JS, `../cpp` and `../ios` for native code):

- [`react-native.config.js`](react-native.config.js) autolinks the repository root as `react-native-learnkit`.
- [`metro.config.js`](metro.config.js) resolves the package to the root, keeps a single copy of `react` / `react-native`, and enables `require.context` for the fixtures.

Edits to `../src` hot-reload. Edits to `../cpp` need a native rebuild.

## Parity check without tapping

For CI, or to check a device quickly, the app can open on the parity check and run it:

```sh
# iOS simulator (a launch argument becomes a user default the app reads)
xcrun simctl launch booted org.reactjs.native.example.LearnkitExample -LearnkitParity YES

# Android
adb shell am start -a android.intent.action.VIEW -d learnkitexample://parity com.learnkitexample
```

It logs `[learnkit-example] parity: N/N passed` when done (`adb logcat -s ReactNativeJS:I` on Android).

## Models

The models in [`src/models/`](src/models) are ordinary `.lk.json` files, imported as JSON. [`scripts/train_models.py`](scripts/train_models.py) trains them on seeded synthetic data and exports them with `learnkit-export`, each with 50 held-out rows for `selfTest()`:

```sh
pip install -e "../python"
npm run train
```

In a real app, large models can also be read from a file or downloaded and passed to `loadModelAsync` as text or an `ArrayBuffer`.
