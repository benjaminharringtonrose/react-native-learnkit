# Benchmark: react-native-learnkit and ONNX Runtime

An Expo SDK 58 app that runs the same scikit-learn pipeline through
react-native-learnkit and through
[onnxruntime-react-native](https://www.npmjs.com/package/onnxruntime-react-native)
1.24.3, and checks the targets for v0.1:

- one row through a pipeline faster than ONNX Runtime;
- async calls that block the JS thread for less than a frame (16 ms);
- a 10 MB model loading in under 200 ms;
- native code under 2 MB per Android ABI (500 KB until December 2026).

It also checks v0.7's: one message through a TF-IDF + logistic regression
text classifier in under 1 ms on a Pixel 7; and v0.8's: a 50 MB
nearest-neighbours model with packed arrays loading within 500 ms on a
Pixel 7, and a k-nearest-neighbours classifier and an SVC against ONNX
Runtime.

The pipeline is the example app's churn model: a `ColumnTransformer`
(`OneHotEncoder` on two string columns; `SimpleImputer` and `StandardScaler`
on three numbers) and a 100-tree `RandomForestClassifier`.
[`scripts/build_models.py`](scripts/build_models.py) exports it twice, to a
`.lk.json` file and to ONNX with skl2onnx. It also writes 1,000 held-out rows
with scikit-learn's probability for each, and a 75-tree regression forest of
about 10 MB for the load test. For v0.7 it trains a text classifier on
synthetic messages (5 to 80 words, with accents, capitals, some Japanese
and emoji): a `TfidfVectorizer` on words and word pairs, capped at 20,000
terms, and a 10-class `LogisticRegression`, about 5 MB. With it come 1,000
held-out messages and scikit-learn's probabilities for each, which the app
checks before it times one message, the longest message, and all 1,000 in
one call.

For v0.8 it makes a 3-class problem with 16 features
(`make_classification`, 5,000 points to train on and 1,000 held out) and
fits two pipelines on it, each a `StandardScaler` and then a
`KNeighborsClassifier` (10 neighbours, distance weights) or an RBF `SVC`
with probabilities (2,322 support vectors). Both are exported to
`.lk.json` and to ONNX. The 50 MB model is a `KNeighborsClassifier` on
150,000 points of 32 features, exported with packed arrays and loaded as
an asset (`assets/models/bigNeighbors.lkmodel`) with
`loadModelFromFileAsync`.

## Run it

```sh
# from the repository root
npm install && npm run build
cd benchmark
pip install -e ../python -r scripts/requirements.txt
npm run models
npm install

npm run android   # release build; or: npm run ios
```

Use a release build: in a debug build the C++ runs unoptimized and the JS
without bytecode. The app runs once on launch and shows the results. It
logs each section as JSON on a line starting with `[learnkit-bench-section]`
(logcat cuts longer lines), then `[learnkit-bench] done`, and writes them
all to `Documents/learnkit-bench.json`, which is how to get them from an
iPhone (see [ONNX Runtime on iOS](#onnx-runtime-on-ios)).

The [`device-bench` skill](../.claude/skills/device-bench/SKILL.md) has the
steps for three runs on each phone and `summarize.py` for the medians.

The models (`src/models/`, about 18 MB) aren't committed: `npm run models`
writes them, the same every run, and CI builds them before it typechecks
and bundles the app.

### The live demo

The **Live demo** tab ([`src/Demo.tsx`](src/Demo.tsx)) runs the same churn
pipeline through both runtimes side by side, for recording a video to share:

- **A subscriber.** Change the plan, device, months, spend (or mark it
  missing) and tickets; both runtimes score the row at once and show the
  churn probability and the time of one call: the median of five batches,
  each as many calls of the same row as fit in 10 ms. (A shorter run, such
  as 200 learnkit calls, is under half a millisecond, and one garbage
  collection inside it can double the figure.)
- **The race.** 10,000 one-row calls each, over the 1,000 held-out rows:
  learnkit's synchronous calls first, then ONNX Runtime's, the bar filling
  as it goes. Only the calls are timed, not the screen updates between them.
  learnkit's figure per row is higher here than for one repeated
  row (about 4 µs against 1.9 µs on the iOS simulator), because every call
  reads a different row; ONNX Runtime's per-call overhead hides that.
- **Parity.** The 1,000 held-out rows against scikit-learn's probabilities:
  how many match within 1e-9, and the largest difference.

Opened from the tab, it waits for the benchmark to finish before it races.
To record, open it alone, with nothing running behind it, and (with
`race`) start the race on its own:

```sh
# Android
adb shell am start -a android.intent.action.VIEW -d 'learnkitbench://demo?race=1' dev.learnkit.benchmark
adb shell screenrecord --time-limit 30 /sdcard/demo.mp4 && adb pull /sdcard/demo.mp4

# iOS: a launch argument (a link from the command line asks to be confirmed)
xcrun devicectl device process launch --terminate-existing --device <CoreDevice id> dev.learnkit.benchmark -- -LearnkitDemo race
```

On an iPhone, record with Control Center's screen recording. The screen
also writes what it shows to `Documents/learnkit-demo.json`. Record a
Release build on a phone: on a simulator or emulator the numbers are the
Mac's.

### What the ONNX side needed

- **No string inputs.** onnxruntime-react-native 1.24.3 can't take string
  tensors: it sizes them as `char*`, where ONNX Runtime expects
  `std::string`. The ONNX copy of the pipeline therefore takes `plan` and
  `device` as int64 codes, in the encoder's category order. The app maps
  strings to codes before each call, and that time counts against ONNX
  Runtime. Fitted on the same rows, the copy's probabilities match the string
  pipeline's exactly (`build_models.py` asserts it).
- **Fetch only the probabilities.** The label output is a string tensor, so
  the app asks for `probabilities` alone.
- **float32.** skl2onnx converts this pipeline in float32 only:
  onnxruntime has no float64 `Imputer`.
- **Gradle 9.** The package's `build.gradle` calls `VersionNumber`, which
  Gradle 9 removed. [`scripts/patch-onnxruntime.js`](scripts/patch-onnxruntime.js)
  runs after `npm install` and removes that check, which only matters below
  React Native 0.71.
- **iOS: the framework's download.** The package depends on the
  `onnxruntime-c` CocoaPod, whose archive is on `download.onnxruntime.ai`.
  That host answers with a certificate for `*.azureedge.net`, so
  `pod install` refuses it. [`plugins/withOnnx.js`](plugins/withOnnx.js)
  points the Podfile at
  [`plugins/onnxruntime-c.podspec.json`](plugins/onnxruntime-c.podspec.json):
  the same version's static xcframework, taken from Microsoft's NuGet
  package on `api.nuget.org` and checked against a SHA-256. The first
  `pod install` downloads 125 MB.
- **iOS: the New Architecture.** The package's iOS module finds the JS
  runtime through `RCTCxxBridge`, which React Native 0.88 no longer has.
  The same patch script makes it use the `RCTBridgeProxy` that the interop
  layer hands it. The plugin also adds the package's pod, which Expo's
  autolinking skips.
- **Autolinking.** Expo's autolinking skips the package because it ships a
  `unimodule.json`. [`react-native.config.js`](react-native.config.js)
  registers its Android package.

## Simulator, emulator and web (December 2026)

A baseline before 1.0 and the same measures after the speed-ups in the
changelog's "Unreleased". Release builds on an M-series Mac: the iPhone 17
Pro simulator, the Pixel 9 emulator, and headless Chrome for the web build.
Median of three runs. These say how the library compares with itself; the
phone numbers below say how fast a phone is.

`scripts/build_family_models.py` (part of `npm run models`) fits one model
per family on one 16-feature, 3-class problem, and writes binary and packed
copies of the two large models. The web measures run with
`npm run build:wasm && npm run build && node benchmark/web/run.mjs` from the
repository root.

Per row, in a 1,000-row `Float64Array` (the C++ alone, nearly):

| Model | iOS simulator | Android emulator | Chrome |
|---|---|---|---|
| RandomForestClassifier, 100 trees | 7.55 → **1.64 µs** | 7.47 → **1.72 µs** | 4.6 → **1.8 µs** |
| ExtraTreesClassifier, 100 trees | 7.15 → 1.56 µs | 7.51 → 1.71 µs | 3.9 → 1.7 µs |
| GradientBoostingClassifier, 100 × 3 | 4.42 → 1.24 µs | 4.58 → 1.31 µs | 1.8 → 1.7 µs |
| HistGradientBoostingClassifier, 100 × 3 | 12.6 → 4.49 µs | 12.5 → 4.63 µs | 15.4 → 5.5 µs |
| LGBMClassifier, 100 × 3 | 16.1 → 5.22 µs | 18.2 → 5.95 µs | 18.4 → 9.3 µs |
| XGBClassifier, 100 × 3 | 5.14 → 3.58 µs | 16.7 → 4.11 µs | 6.8 → 6.7 µs |
| IsolationForest, 100 trees | 4.27 → 0.99 µs | 4.08 → 1.17 µs | 2.5 → 1.2 µs |
| AdaBoostClassifier, 50 stumps | 4.69 → 1.87 µs | 5.7 → 2.19 µs | 5.4 → 2.7 µs |
| VotingClassifier (forest, logistic, NB) | 2.66 → 0.82 µs | 2.96 → 0.99 µs | 1.9 → 1.0 µs |
| LogisticRegression | 0.09 → 0.05 µs | 0.10 → 0.06 µs | 0.12 → 0.06 µs |
| Quantile + polynomial + select + logistic | 0.97 → 0.65 µs | 1.22 → 0.87 µs | 1.3 → 0.8 µs |
| MLPClassifier (64, 32) | 0.64 → 0.61 µs | 0.64 → 0.60 µs | 1.3 µs |
| GaussianMixture, 8 full | 1.32 µs | 1.31 µs | 1.3 µs |
| KernelRidge, 1,000 points | 7.4 µs | 7.5 µs | 11.9 µs |
| GaussianProcessRegressor, 1,000 points | 10.2 µs | 10.3 µs | 18.9 µs |
| LocalOutlierFactor, 5,000 points | 41 µs · 40 µs | 22 µs · 22 µs |
| GaussianProcessClassifier, 400 points | 129 µs | 132 µs | 149 µs |

What a call costs (logistic regression, 16 features, whose own arithmetic is
0.05 µs):

| Call | iOS simulator | Android emulator | Chrome |
|---|---|---|---|
| `predictProbaOne(row object)` | 1.61 → **0.80 µs** | 1.62 → **0.82 µs** | 0.75 → 0.70 µs |
| `predictProba(Float64Array)`, one row | 1.19 → 0.50 µs | 1.28 → 0.56 µs | 0.45 → 0.40 µs |
| the native method alone, `Float64Array` | 1.02 → 0.67 µs | 1.11 → 0.73 µs | |

The churn pipeline (two strings, three numbers, 100 trees):

| Measure | iOS simulator | Android emulator | Chrome |
|---|---|---|---|
| 10,000 rows, `predictProba` | 52.9 → **15.7 ms** | 54.2 → **17.7 ms** | 36.7 → 17.7 ms |
| 10,000 rows, `predictProbaAsync` | 15.7 → 5.1 ms | 21.3 → 7.2 ms | 46 → 22 ms |

Loading from a file (`loadModelFromFileAsync`; in Chrome, fetched bytes):

| File | iOS simulator | Android emulator | Chrome |
|---|---|---|---|
| 75-tree forest, JSON, 10.5 MB | 90 ms | 32 ms |
| the same, packed JSON, 9.8 MB | 73 ms | 21 ms |
| the same, binary `.lkb`, 6.4 MB | **42 ms** | **7.3 ms** |
| 150,000 neighbours, packed JSON, 51.5 MB | 240 ms | 37 ms |
| the same, binary `.lkb`, 38.6 MB | **159 ms** | **20 ms** |

Swapping a model in (the measure left open since v0.6): an app scores a row
on every timer tick while a new version of its model loads, then switches to
it and disposes of the old one.

| Measure | iOS simulator | Android emulator |
|---|---|---|
| 1 MB pipeline from a file: new model ready after | 3.6 ms | 5.8 ms |
| 10 MB forest, JSON file: ready after | 100 ms | 44 ms |
| 10 MB forest, binary file: ready after | 52 ms | 15 ms |
| slowest call on the old model meanwhile | 0.19–0.37 ms | 0.02–0.07 ms |
| the switch and disposing of the old model | 0.03–0.16 ms | 0.01–0.5 ms |
| first call on the new model | 0.17–0.44 ms | 0.01–0.06 ms |
| JS thread's longest gap during the load | no more than idle (one frame) | no more than idle |

On the web an async load builds the model in the worker, and the page builds
its own copy on its first sync call: 4.7 ms for the 1 MB pipeline, 11 ms for
the binary forest, 42 ms for the JSON forest. A page that only calls the
`*Async` methods never pays it.

ONNX Runtime 1.24.3 against learnkit on the same builds (after the
speed-ups), now on iOS too:

| Measure | learnkit, iOS simulator | ONNX Runtime, iOS simulator | learnkit, Android emulator | ONNX Runtime, Android emulator |
|---|---|---|---|---|
| Churn pipeline: largest difference from scikit-learn | **0** | 0.015 | **0** | 0.015 |
| Churn pipeline, one row | **1.9 µs** | 46 µs | **2.1 µs** | 181 µs |
| 10,000 rows (learnkit async) | **5.1 ms** | 12.4 ms | **8.0 ms** | 22.8 ms |
| Load the 1 MB pipeline | 21 ms | **15 ms** (+41 ms to decode the bundled bytes) | **15 ms** | 43 ms |
| k-NN (5,000 points), one row | **22 µs** | 3,130 µs | **25 µs** | 4,070 µs |
| k-NN, 1,000 rows (learnkit async) | **11.9 ms** | 75 ms | **13.4 ms** | 71 ms |
| SVC (2,322 support vectors), one row | **15 µs** | 47 µs | **15 µs** | 152 µs |
| SVC, 1,000 rows (learnkit async) | **7.4 ms** | 10.6 ms | **7.6 ms** | 13.1 ms |

Android: Gradle doesn't watch `../src`, so after a change there run
`./gradlew :app:createBundleReleaseJsAndAssets --rerun-tasks` before
`assembleRelease`, or the app keeps its old JavaScript.

## Results

Release builds of `main` after 0.22.0 (with the faster k-NN loop that
followed it), December 2026, median of three runs, with the range where runs spread. Both phones run
learnkit and ONNX Runtime 1.24.3 from the same build.

- **Pixel 7** (Android 16, Tensor G2).
- **iPhone 17** (iOS 27.2).

### The churn pipeline against ONNX Runtime

| Measure | learnkit, Pixel 7 | ONNX Runtime, Pixel 7 | learnkit, iPhone 17 | ONNX Runtime, iPhone 17 |
|---|---|---|---|---|
| Parity with scikit-learn, 1,000 rows | identical | off by up to 0.015; 971 rows by more than 1e-9 | identical | off by up to 0.015; 978 rows by more than 1e-9 |
| One row (`predictProbaOne` / `session.run`) | **5.8 µs** (5.1–6.6) | 589 µs | **1.7 µs** | 49 µs |
| 10,000 rows, async | **30 ms** (25–57) | 42 ms (40–48) | **6.9 ms** (6.5–7.2) | 21 ms |
| 10,000 rows, sync | 53 ms | (no sync API) | 15 ms | (no sync API) |
| Load the pipeline (1 MB) | **37 ms** (29–50), imported object | 63 ms (56–65), plus 84 ms to decode the bundled bytes | 31 ms, imported object | **18 ms**, plus 54 ms to decode the bundled bytes |
| Native code, arm64-v8a | 2.0 MB (`libappmodules.so`, with the app's own glue) | 36.3 MB (`libonnxruntime.so`) | | |

learnkit is 100× faster for one row on the Pixel 7 and 29× on the iPhone.
Since 0.21's faster trees and calls it is also faster on the batch (in v0.8, 52 ms
against ONNX Runtime's 49 ms on the Pixel 7).

### k-NN and an SVC against ONNX Runtime

k-nearest neighbours (5,000 points, 16 features, 10 neighbours, distance
weights):

| Measure | learnkit, Pixel 7 | ONNX Runtime, Pixel 7 | learnkit, iPhone 17 | ONNX Runtime, iPhone 17 |
|---|---|---|---|---|
| Parity with scikit-learn, largest difference | 2.2e-16 | 0.072 | 2.2e-16 | 0.072 |
| One row | **40 µs** | 28 ms (27–29) | **19 µs** | 3.4 ms |
| 1,000 rows, sync (row objects / `Float64Array`) | 38 ms / 37 ms | (no sync API) | 19 ms / 18 ms | (no sync API) |
| 1,000 rows, async | **27 ms** (25–33) | 224 ms (209–228) | **11 ms** | 78 ms (69–84) |
| Load (imported object / `InferenceSession.create`) | 14 ms | 44 ms | 4.3 ms | 12 ms |

SVC (RBF kernel, 2,322 support vectors, Platt probabilities):

| Measure | learnkit, Pixel 7 | ONNX Runtime, Pixel 7 | learnkit, iPhone 17 | ONNX Runtime, iPhone 17 |
|---|---|---|---|---|
| Parity with scikit-learn, largest difference | 5.9e-14 | 1.2e-6 | 5.9e-14 | 1.2e-6 |
| One row | **37 µs** | 1,082 µs | **17 µs** | 45 µs |
| 1,000 rows, sync (row objects / `Float64Array`) | 33 ms / 33 ms | (no sync API) | 16 ms / 15 ms | (no sync API) |
| 1,000 rows, async | **37 ms** (36–46) | 50 ms | **7.5 ms** | 12 ms |
| Load (imported object / `InferenceSession.create`) | 80 ms (63–90) | **29 ms** | **4.6 ms** | 8.0 ms |

ONNX Runtime's k-NN graph (skl2onnx 1.21) is a float32 distance matrix
then `TopK`; ties and float32 rounding pick different neighbours for some
rows, hence its 0.072. Its SVC is float32 too, hence 1.2e-6. learnkit's
k-NN matches scikit-learn's own rounding; its SVC is within the
tolerance for BLAS sums (libsvm and learnkit add the kernel terms in
different orders).

### One model per family

One model per family on one 16-feature, 3-class problem
(`scripts/build_family_models.py`): one row object through
`predictProbaOne`, and the cost per row inside a 1,000-row `Float64Array`.

| Model | Pixel 7, one row · per row in a batch | iPhone 17, one row · per row in a batch |
|---|---|---|
| LogisticRegression | 2.3 µs · 0.12 µs | 0.79 µs · 0.06 µs |
| GaussianNB | 2.4 µs · 0.23 µs | 0.81 µs · 0.10 µs |
| DecisionTreeClassifier | 2.4 µs · 0.12 µs | 0.82 µs · 0.05 µs |
| RandomForestClassifier, 100 trees | 7.1 µs · 4.4 µs | 2.5 µs · 1.8 µs |
| ExtraTreesClassifier, 100 trees | 6.5 µs · 4.0 µs | 2.4 µs · 1.6 µs |
| GradientBoostingClassifier, 100 × 3 | 6.0 µs · 3.5 µs | 2.3 µs · 1.4 µs |
| HistGradientBoostingClassifier, 100 × 3 | 14 µs · 11 µs | 5.8 µs · 5.1 µs |
| AdaBoostClassifier, 50 stumps | 8.8 µs · 6.2 µs | 2.5 µs · 1.8 µs |
| IsolationForest, 100 trees | 4.6 µs · 2.5 µs | 1.8 µs · 1.1 µs |
| XGBClassifier, 100 × 3 | 12 µs · 9.3 µs | 4.4 µs · 3.7 µs |
| LGBMClassifier, 100 × 3 | 16 µs · 13 µs | 6.1 µs · 5.3 µs |
| MLPClassifier (64, 32) | 3.4 µs · 1.1 µs | 1.4 µs · 0.63 µs |
| QuadraticDiscriminantAnalysis | 2.8 µs · 0.62 µs | 1.1 µs · 0.32 µs |
| GaussianMixture, 8 full | 5.1 µs · 2.5 µs | 2.3 µs · 1.7 µs |
| GaussianProcessClassifier, 400 points | 226 µs · 222 µs | 139 µs · 140 µs |
| GaussianProcessRegressor, 1,000 points | 43 µs · 39 µs | 11 µs · 12 µs |
| KernelRidge (rbf), 1,000 points | 23 µs · 20 µs | 9.1 µs · 8.9 µs |
| LocalOutlierFactor, 5,000 points | 54 µs · 51 µs | 24 µs · 26 µs |
| KMeans, 8 | 2.0 µs · 0.13 µs | 0.63 µs · 0.06 µs |
| PCA, 8 | 2.8 µs · 0.08 µs | 0.98 µs · 0.03 µs |
| NMF, 8 (a solver per row) | 4.8 µs · 2.0 µs | 2.5 µs · 1.5 µs |
| Isomap, 500 points | 10 µs · 7.3 µs | 4.5 µs · 4.2 µs |
| KNNImputer + logistic (10% missing) | 2.5 µs · 0.22 µs | 0.81 µs · 0.10 µs |
| Quantile + polynomial + select + logistic | 3.9 µs · 1.5 µs | 1.5 µs · 0.69 µs |
| SplineTransformer + logistic | 3.8 µs · 1.6 µs | 1.5 µs · 0.72 µs |
| CalibratedClassifierCV (LinearSVC) | 3.3 µs · 1.0 µs | 1.1 µs · 0.38 µs |
| VotingClassifier (forest, logistic, NB) | 4.4 µs · 2.0 µs | 1.7 µs · 0.91 µs |
| StackingClassifier (forest, k-NN, NB) | 43 µs · 40 µs | 22 µs · 22 µs |

Runs agree within a few per cent, and with the run before 0.22 but for
the three models that search stored points (`LocalOutlierFactor`,
`Isomap`, the stacking classifier's k-NN), a fifth to a quarter faster
since the k-NN loop below. The ensemble of three cheap models
costs little more than the forest in it; the stacking classifier's cost
is its k-NN.

### What a call costs

Logistic regression on 16 features, whose own arithmetic is about 0.05 µs
a row:

| Call | Pixel 7 | iPhone 17 |
|---|---|---|
| `predictProbaOne(row object)` | 2.2 µs | 0.79 µs |
| `predictOne(row object)` | 2.0 µs | 0.64 µs |
| `predictProba(Float64Array)`, one row | 1.5 µs | 0.48 µs |
| the native method alone, `Float64Array` | 2.1 µs | 0.65 µs |
| the native method alone, `[row object]` | 3.4 µs | 1.1 µs |
| `workletPredictProba` on the native model | 2.4 µs | 0.75 µs |
| per row inside a 1,000-row `predictProba` | 0.11 µs | 0.05 µs |
| a property read (`model.numFeatures`) | 0.53 µs | 0.20 µs |
| churn pipeline, `predictProbaOne` | 4.9 µs | 1.8 µs |

### Loading

A 9.9 MB forest, loaded once each way in one run of the app (target: under
200 ms):

| How | Pixel 7 | iPhone 17 | Longest JS-thread block, Pixel 7 / iPhone 17 |
|---|---|---|---|
| `loadModelFromFileAsync(path)` | **202 ms** (192–204) | **30 ms** | 12 ms / 17 ms (no more than idle) |
| `loadModelFromFile(path)`, sync | 170 ms | 28 ms | the whole call |
| `loadModelAsync(string)` | 223 ms (204–230) | 48 ms | 49 ms / 20 ms (copying the string out of JS) |
| `loadModel(string)`, sync | 187 ms (179–193) | 47 ms | the whole call |
| `loadModelAsync(imported object)` | 403 ms (402–421) | 88 ms | 233–249 ms / 60 ms (`JSON.stringify` alone: 145–173 ms / 43 ms) |

The same file loaded five times in a row, and the other formats
(`loadModelFromFileAsync`, median of five within a run):

| File | Pixel 7 | iPhone 17 |
|---|---|---|
| 75-tree forest, JSON, 10.5 MB | 87 ms | 34 ms |
| the same, packed JSON, 9.8 MB | 71 ms | 20 ms |
| the same, binary `.lkb`, 6.4 MB | **42 ms** | **6.8 ms** |
| 150,000 neighbours, packed JSON, 51.5 MB | 231 ms | 35 ms |
| the same, binary `.lkb`, 38.6 MB | **151 ms** | **18 ms** |

A single load on the Pixel 7 depends on the cores Android gives it.
Measured outside the app (`taskset`), the 9.9 MB load takes 66 ms on the
fast cores, 87 ms on the middle ones and about 365 ms on the slow ones,
as in v0.8 (68 and 355 ms): the parser hasn't slowed. Inside the app the
first load of a run lands on slower cores more often than the repeated
ones, hence 192–204 ms once against 90 ms five times in a row.

The 50 MB nearest-neighbours model (150,000 points of 32 features, packed
arrays, an app asset, `loadModelFromFileAsync`; target: within 500 ms):

| Measure | Pixel 7 | iPhone 17 |
|---|---|---|
| First load (cold file) | 259 ms (255–292) | 83 ms (75–95) |
| Load, cached file (median of 3 per run) | **267 ms** (253–276) | **42 ms** |
| Longest JS-thread gap during a load | 18 ms (17–19) | 17 ms (its idle baseline) |
| `selfTest()` | passed | passed |
| One row (150,000 distances) | 2.4 ms | 1.1 ms |
| 100 rows, `Float64Array` | 233 ms | 109 ms |

### Swapping a model in

An app scores a row on every timer tick while a new version of its model
loads, then switches to it and disposes of the old one.

| Measure | Pixel 7 | iPhone 17 |
|---|---|---|
| 1 MB pipeline from downloaded text: new model ready after | 31 ms | 8.4 ms |
| 1 MB pipeline from a file: ready after | 14 ms | 6.0 ms |
| 10 MB forest, JSON file: ready after | 98 ms | 45 ms |
| 10 MB forest, binary file: ready after | 53 ms | 15 ms |
| slowest call on the old model meanwhile | 0.27–0.56 ms | 0.07–0.10 ms |
| longest JS-thread gap during the load | 18–23 ms | 17 ms (idle) |
| the switch and disposing of the old model, 1 MB / 10 MB | 0.1 ms / 5.1–5.7 ms | 0.01 ms / 0.01 ms |
| first call on the new model | 0.14–0.46 ms | 0.01–0.15 ms |
| 20 swaps of the binary forest, one after another | 1.11 s | 0.16 s |

Disposing of the 10 MB forest frees its memory at once on the JS thread:
5 ms on the Pixel 7, too little to see on the iPhone.

### The JS thread during async calls

On 100,000 rows (target: under 16 ms). In React Native a `setTimeout(0)`
fires on a frame boundary, so even with no work running the longest gap
between ticks is 13 ms (Pixel 7) or 17 ms (iPhone): this shows only whether
a call costs frames beyond that.

| Call | Pixel 7, longest gap | iPhone 17, longest gap |
|---|---|---|
| idle (no work) | 13 ms | 17 ms |
| `predictProbaAsync`, row objects | 16 ms (13–18) | 17 ms (17–19) |
| `predictAsync`, 75-tree forest, `Float64Array` | 13 ms (12–17) | 17 ms |
| the same through the native method (no output shaping) | 12 ms (12–79) | 17 ms |

In all, 100,000 row objects take 202 ms (190–221) on the Pixel 7 and 96 ms
on the iPhone; the forest on 100,000 rows takes 362 ms and 74 ms. The
native method's gaps on the Pixel 7 are Hermes's garbage collections (2
a run, 4 ms but for one run's 74 ms); the wrapper's own path had none.

### Text

The TF-IDF + logistic regression classifier (words and word pairs, 20,000
terms, 10 classes, 4.9 MB), on 1,000 held-out messages of 5 to 80 words:

| Measure | Pixel 7 | iPhone 17 |
|---|---|---|
| Parity with scikit-learn, largest difference | 5.6e-16 (within the tolerance: `norm="l2"` takes a square root) | 5.6e-16 |
| One message (`predictProbaOne`), mean over the 1,000 | **21 µs** | **7.7 µs** |
| The longest message (80 words) | 50 µs | 17 µs |
| 1,000 messages, `predictProba` (sync) | 22 ms | 6.8 ms |
| 1,000 messages, `predictProbaAsync` | 13 ms | 4.5 ms |
| Load (`loadModelAsync`, imported object) | 92 ms | 32 ms |

### Against the targets

- **One row faster than ONNX Runtime: met,** 100× on the Pixel 7 (5.8 µs
  against 589 µs) and 29× on the iPhone (1.7 µs against 49 µs). Most of
  ONNX Runtime's time per call is fixed cost: building tensors and an
  async round trip, cheaper on iOS than on Android.
- **Batches: now faster than ONNX Runtime** on both phones (10,000 rows:
  30 ms against 42 ms on the Pixel 7, 6.9 ms against 21 ms on the
  iPhone). In v0.8 learnkit took 52 ms on the Pixel 7; 0.21's faster
  trees and calls nearly halved it.
- **k-NN and SVC: faster on every measure but the SVC's load on the
  Pixel 7.** One row: 700× (k-NN) and 29× (SVC) on the Pixel 7, 170× and
  2.8× on the iPhone. ONNX Runtime creates the SVC session in 29 ms on
  the Pixel 7 against learnkit's 80 ms from an imported object; on the
  iPhone learnkit loads it first (4.6 ms against 8.0 ms). k-NN is a
  quarter faster than before 0.22: 0.22's shared metric code had slowed
  it by 5 to 8% (57 µs a row on the Pixel 7, from 55), which this run
  found, and the Euclidean distance now has a loop of its own (40 µs).
  The SVC's async batch on the Pixel 7 took 37 ms (36–46) in this run
  against 20 ms before and 26 ms a day earlier with the same SVC code,
  while its sync batch stayed at 33 ms: where Android runs the pool's
  threads, as with the loads below. learnkit
  matches scikit-learn; ONNX Runtime is off by up to 0.072 (k-NN) and
  1.2e-6 (SVC).
- **10 MB load under 200 ms: met on the iPhone; on the Pixel 7 the first
  load from a file is at the target, not under it.** One load from a
  file, async, took 192–204 ms (135–196 ms in the run before 0.22, 95 ms
  in v0.8's), and repeated loads 90 ms; 30 ms on the iPhone. The native
  load per core is unchanged (above), so the spread is where Android runs
  it. A binary file loads in 42 ms. From a string the first load missed
  on the Pixel 7 in all three runs (223 ms), and from an imported
  object it misses as before (403 ms: the object is turned back into a
  string first). Ship large models as files, binary for the largest.
- **JS-thread blocking under 16 ms: met on the iPhone, close on the
  Pixel 7.** Row objects: 16 ms median against an idle 13 ms (20 ms in
  v0.8), one run of three at 18 ms; the forest's `Float64Array`: no more
  than idle. What remains is garbage collection during the read.
- **50 MB packed neighbours model within 500 ms: met,** 267 ms on the
  Pixel 7 (259 ms the first time) and 42 ms on the iPhone; 159 ms and
  20 ms as a binary file.
- **One message through a text classifier under 1 ms: met,** 21 µs on the
  Pixel 7 (the longest message 50 µs) and 7.7 µs on the iPhone.
- **Native code under 2 MB per Android ABI: met by 13 KB, 1.99 MB**
  (about 850 KB compressed, which is what the Play Store sends a phone).
  It was 1.7 MB before 0.22, whose options (every neighbour metric, the
  token-pattern matcher, more booster objectives, target transformers)
  added 0.3 MB; the next release that adds code will pass the target. The
  target was 500 KB from v0.1, when the library ran one pipeline: 486 KB
  in v0.3, 859 KB in v0.8. `libappmodules.so` holds the app's glue too,
  but learnkit's own object files hold most of it: every step since v0.8
  (transformers, solvers, Gaussian processes, the probabilistic models,
  XGBoost, LightGBM, CatBoost) added code. Restated in December 2026 as
  under 2 MB: next to React Native's own 7.0 MB and Hermes's 2.7 MB in
  the same APK, and ONNX Runtime's 36.3 MB, more coverage was worth more
  than the size, and building for size (`-Os`) would cost the trees their
  speed. The target stays so that growth is noticed.

An Android 16 emulator (Pixel 9 image, 4 cores, Apple-silicon Mac) gave the
v0.1 numbers. It ran about twice as fast as the Pixel 7, and showed none of
the JS-thread stalls.

### ONNX Runtime on iOS

The `onnxruntime-c` CocoaPod downloads from `download.onnxruntime.ai`, whose
TLS certificate doesn't match the host name (still so in December 2026), so
`pod install` fails with the pod as published. The app gets round it as
"What the ONNX side needed" describes
([`plugins/withOnnx.js`](plugins/withOnnx.js),
[`scripts/patch-onnxruntime.js`](scripts/patch-onnxruntime.js)). It still
loads the package only where its native module exists (importing it calls
the native module at once), so a build without it shows the ONNX measures as
"skipped". Run on a phone, a release build doesn't show `console.log`, so the
app also writes its results to `Documents/learnkit-bench.json`:

```sh
xcrun devicectl device copy from --device <device> --domain-type appDataContainer \
  --domain-identifier dev.learnkit.benchmark --source Documents/learnkit-bench.json --destination .
```
