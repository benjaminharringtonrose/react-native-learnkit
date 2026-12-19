# Benchmark: react-native-learnkit and ONNX Runtime

An Expo SDK 58 app that runs the same scikit-learn pipeline through
react-native-learnkit and through
[onnxruntime-react-native](https://www.npmjs.com/package/onnxruntime-react-native)
1.24.3, and checks the targets for v0.1:

- one row through a pipeline faster than ONNX Runtime;
- async calls that block the JS thread for less than a frame (16 ms);
- a 10 MB model loading in under 200 ms;
- native code under 500 KB per Android ABI.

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
without bytecode. The app runs once on launch, shows the results, and logs
them as JSON on one line starting with `[learnkit-bench]`.

The models (`src/models/`, about 18 MB) aren't committed: `npm run models`
writes them, the same every run, and CI builds them before it typechecks
and bundles the app.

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

Until December 2026 the app linked ONNX Runtime on Android only, so the
iPhone results below have no ONNX column.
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
| LocalOutlierFactor, 5,000 points | 21.9 µs | 24.2 µs | 39.3 µs |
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
| 75-tree forest, JSON, 10.5 MB | 35 ms | 40 ms | 46 ms |
| the same, packed JSON, 9.8 MB | 24.5 → 22.9 ms | 27.9 → 26.7 ms | 48 → 33 ms |
| the same, binary `.lkb`, 6.4 MB | **9.9 ms** | **12 ms** | **13 ms** |
| 150,000 neighbours, packed JSON, 51.5 MB | 62 → 54 ms | 86 → 76 ms | 230 → 99 ms |
| the same, binary `.lkb`, 38.6 MB | 28 ms | 43 ms | 52 ms |

Swapping a model in (the measure left open since v0.6): an app scores a row
on every timer tick while a new version of its model loads, then switches to
it and disposes of the old one.

| Measure | iOS simulator | Android emulator |
|---|---|---|
| 1 MB pipeline from a file: new model ready after | 3.6 ms | 5.8 ms |
| 10 MB forest, JSON file: ready after | 35 ms | 49 ms |
| 10 MB forest, binary file: ready after | 10.8 ms | 17.7 ms |
| slowest call on the old model meanwhile | 17–50 µs | 19–33 µs |
| the switch and disposing of the old model | 0.03–0.16 ms | 0.01–0.5 ms |
| first call on the new model | 15–127 µs | 18–29 µs |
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

Release builds, December 2026, median of three runs (ranges where runs
spread). The first table is from v0.3; the load and JS-thread tables were
measured again for v0.8.

- **Pixel 7** (Android 16, Tensor G2): the Android numbers, learnkit and ONNX
  Runtime.
- **iPhone 17** (iOS 27.2): learnkit only; ONNX Runtime wasn't linked on
  iOS when these were measured (see above).

| Measure | learnkit, Pixel 7 | learnkit, iPhone 17 | ONNX Runtime, Pixel 7 |
|---|---|---|---|
| Parity with scikit-learn, 1,000 rows | identical | identical | largest difference 0.015; 971 rows off by more than 1e-9 |
| One row (`predictProbaOne` / `session.run`) | **6.1 µs** | **4.4 µs** | 561 µs |
| 10,000 rows, async | 52 ms | 18 ms | 49 ms |
| 10,000 rows, sync | 90 ms | 58 ms | (no sync API) |
| Load the churn pipeline (1 MB, imported object) | 53 ms | 32 ms | 58 ms, plus 89 ms to decode the bundled bytes |
| Native code, arm64-v8a | 486 KB in v0.3, 859 KB in v0.8 (`libappmodules.so`, which also holds the app's own native glue) | | 36.3 MB (`libonnxruntime.so`) |

Load a 9.9 MB model (target: under 200 ms):

| How | Pixel 7 | iPhone 17 | Longest JS-thread block (Pixel 7) |
|---|---|---|---|
| `loadModelFromFileAsync(path)` | **95 ms** (95–96) | **29 ms** | 12 ms (no more than idle) |
| `loadModelFromFile(path)`, sync | 164 ms (159–171) | 28 ms | the whole call |
| `loadModelAsync(string)` | 158 ms (136–180) | 48 ms | 51 ms (copying the string out of JS) |
| `loadModel(string)`, sync | 121 ms (115–139) | 45 ms | the whole call |
| `loadModelAsync(imported object)` | 285 ms (276–359) | 88 ms | 204–223 ms (`JSON.stringify` alone takes about 120 ms) |

JS thread during an async call on 100,000 rows (target: under 16 ms). In
React Native a `setTimeout(0)` fires on a frame boundary, so even with no
work running the longest gap between ticks is 12 ms (Pixel 7) or 17 ms
(iPhone): this test shows only whether a call costs frames beyond that.

| Call | Pixel 7, longest gap | iPhone 17, longest gap |
|---|---|---|
| idle (no work) | 12 ms | 17 ms |
| `predictProbaAsync`, row objects | 20 ms (20–22); 43 ms (33–56) before v0.8's fix | 17 ms |
| `predictAsync`, 75-tree forest, `Float64Array` | 28 ms (13–33) | 17 ms |

In all, 100,000 row objects take 270 ms on the Pixel 7 and 177 ms on the
iPhone (184 ms with v0.3's fixed chunks); the forest on
100,000 rows takes 820 ms. In v0.2 the Pixel 7's longest gaps were 49 ms
(row objects) and 82 ms (`Float64Array`); in v0.3, 12 ms and 17 ms.
The benchmark notes each gap's start, and Hermes's garbage collections, to
show where a stall comes from.

### Text (v0.7)

The TF-IDF + logistic regression classifier (words and word pairs, 20,000
terms, 10 classes, 4.9 MB), on 1,000 held-out messages of 5 to 80 words.
Release builds of v0.7, December 2026, median of three runs.

| Measure | Pixel 7 | iPhone 17 |
|---|---|---|
| Parity with scikit-learn, largest difference | 5.6e-16 (within the tolerance: `norm="l2"` takes a square root) | 5.6e-16 |
| One message (`predictProbaOne`), mean over the 1,000 | **23 µs** (23–29) | **8.1 µs** |
| The longest message (80 words) | 51 µs (49–51) | 18 µs |
| 1,000 messages, `predictProba` (sync) | 23 ms (21–24) | 6.7 ms |
| 1,000 messages, `predictProbaAsync` | 24 ms (22–26) | 7.9 ms |
| Load (`loadModelAsync`, imported object) | 105 ms (98–125) | 31 ms |

On an M-series Mac a larger model (50,000 terms, 20 classes) scores one
message in 7 µs.

### Nearest neighbours and an SVC against ONNX Runtime (v0.8)

Both pipelines on the 1,000 held-out rows, release builds of v0.8,
December 2026, median of three runs. ONNX Runtime runs on the Pixel 7
only.

k-nearest neighbours (5,000 points, 16 features, 10 neighbours, distance
weights):

| Measure | learnkit, Pixel 7 | learnkit, iPhone 17 | ONNX Runtime, Pixel 7 |
|---|---|---|---|
| Parity with scikit-learn, largest difference | 2.2e-16 | 2.2e-16 | 0.072 |
| One row | **47 µs** | **18 µs** | 24.7 ms (24.3–25.5) |
| 1,000 rows, sync (row objects / `Float64Array`) | 41 ms / 40 ms | 17 ms / 17 ms | (no sync API) |
| 1,000 rows, async | 27 ms (23–39) | 10 ms | 205 ms (195–226) |
| Load (imported object / `InferenceSession.create`) | 30 ms (14–30) | 3.9 ms | 42 ms |

SVC (RBF kernel, 2,322 support vectors, Platt probabilities):

| Measure | learnkit, Pixel 7 | learnkit, iPhone 17 | ONNX Runtime, Pixel 7 |
|---|---|---|---|
| Parity with scikit-learn, largest difference | 5.9e-14 | 5.9e-14 | 1.2e-6 |
| One row | **40 µs** (39–42) | **14 µs** | 1,055 µs (957–1,093) |
| 1,000 rows, sync (row objects / `Float64Array`) | 33 ms / 32 ms | 13 ms / 13 ms | (no sync API) |
| 1,000 rows, async | 29 ms (28–42) | 7.4 ms | 47 ms (44–53) |
| Load (imported object / `InferenceSession.create`) | 86 ms (60–96) | 6.5 ms | 35 ms |

ONNX Runtime's k-NN graph (skl2onnx 1.21) is a float32 distance matrix
then `TopK`; ties and float32 rounding pick different neighbours for some
rows, hence its 0.072. Its SVC is float32 too, hence 1.2e-6. learnkit's
k-NN matches scikit-learn's own rounding; its SVC is within the
tolerance for BLAS sums (libsvm and learnkit add the kernel terms in
different orders).

### A 50 MB model (v0.8)

`KNeighborsClassifier` (5 neighbours) on 150,000 points of 32 features,
packed arrays, 50.3 MB on disk, loaded with `loadModelFromFileAsync` from
an app asset. Release builds of v0.8, median of three runs.

| Measure | Pixel 7 | iPhone 17 |
|---|---|---|
| First load (cold file) | 300 ms (262–318) | 64 ms (54–88) |
| Load, cached file (median of 3 per run) | **255 ms** (253–272) | **42 ms** |
| Longest JS-thread gap during a load | 19 ms (18–20) | 17 ms (its idle baseline) |
| `selfTest()` | passed | passed |
| One row (150,000 distances) | 2.5 ms | 0.91 ms |
| 100 rows, `Float64Array` | 241 ms | 91 ms |

Before v0.8's parser changes the same load took 581 ms (578–590) on the
Pixel 7. Most of it was the JSON parser copying the base64 strings one
character at a time, and building a path string for each of the
150,000 rows while checking their lengths.

### Against the targets

- **One row: met, about 92× faster than ONNX Runtime** on the Pixel 7. Most
  of ONNX Runtime's time per call is fixed cost: building tensors and an
  async round trip.
- **Batches: close.** ONNX Runtime's float32 kernels take 49 ms for 10,000
  rows on the Pixel 7, learnkit's double-precision trees 52 ms.
- **10 MB load: met on both phones**, from a file (97 ms and 30 ms) or a
  string. The first Pixel 7 run of v0.2 took about 400 ms: Android's
  `strtod` spends about 400 ns on each 17-digit number, which is most of a
  forest's thresholds and leaf values. The JSON parser now reads numbers
  itself, exactly (Clinger's fast path and the Eisel–Lemire algorithm, as
  in fast_float), and checks every result against `strtod` in the tests.
  Loading from an imported object still misses on the Pixel 7, because the
  object is turned back into a string first. Ship large models as files.
- **JS-thread blocking: met on both phones** in v0.3 (v0.2 missed it on the
  Pixel 7; the emulator had hidden it). Two things held the Pixel's JS
  thread: reading 10,000 row objects at a time took 17–30 ms a chunk, and
  `Array.from`, which Hermes runs slowly on typed arrays, took 36–94 ms to
  turn 100,000 results into an array. Async calls now read 2,500 rows at a
  time and let the event loop run after about 8 ms of reading, and results
  are copied with a loop. A garbage collection can still pause the JS
  thread for 20–40 ms in an app with a heap as large as this one's (it
  holds the 9.9 MB model as an imported object).
- **Native size: missed in v0.8, 859 KB** against 500 KB (486 KB in v0.3).
  It grew step by step from v0.4 on; nothing measured it since v0.3. v0.8's
  own additions (neighbours, SVMs, MLPs, packed arrays) are about 115 KB
  of object code, and the JSI bindings alone are about 150 KB. Building
  with `-O2 -ffunction-sections -fdata-sections` instead of `-O3` saves
  only 40 KB. Getting back under 500 KB needs work of its own, chiefly in
  the bindings; until then the target stands as missed.
- **One message through a text classifier in under 1 ms (v0.7): met,
  about 43× under on the Pixel 7** (23 µs; the longest message 51 µs) and
  8 µs on the iPhone. A message costs the work of its own words: the
  vectorizer's output stays sparse through TF-IDF and the linear model.

- **50 MB packed neighbours model within 500 ms (v0.8): met, 255 ms on the
  Pixel 7** (300 ms the first time) and 42 ms on the iPhone. The JS thread
  stays free while it loads.
- **k-NN and SVC against ONNX Runtime (v0.8): faster on every measure but
  the SVC's load.** One row: 530× faster for k-NN and 27× for the SVC on
  the Pixel 7; 1,000 rows async: 7.5× and 1.6×. ONNX Runtime creates the SVC
  session in 35 ms against learnkit's 86 ms from an imported object.
  learnkit matches scikit-learn; ONNX Runtime is off by up to 0.072 (k-NN)
  and 1.2e-6 (SVC).
- **JS-thread blocking: missed on the Pixel 7 by 4–8 ms, met on the
  iPhone.** In v0.7 the Pixel 7's stalls came back: reading a 2,500-row
  chunk had come to take 20–30 ms on the same phone (the app built with
  v0.3.0's library stalled as much, so the phone or its toolchain changed,
  not learnkit). v0.8 sizes chunks by measured reading time instead: at
  most 1,000 rows, each sized for 2 ms at the slowest rate seen so far,
  yielding before one that wouldn't fit in a 6 ms budget. That halved the
  longest gap, from 43 ms to 20 ms (2,000-row chunks in an 8 ms budget
  gave 29 ms), against an idle baseline of 12 ms.
  What remains is mostly Hermes's garbage collection (3 collections, 23–28
  ms in all, during the read) and, for the forest, shaping 100,000 results
  into an array at the end (about 30 ms). The iPhone stays at its idle
  baseline.

Measured outside the app, a 9.9 MB load takes 68 ms on the Pixel 7's fast
cores and 355 ms on its slow ones (`taskset`). That gap explains most of
the spread between runs: Android decides which cores run the work.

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
