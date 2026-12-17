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
text classifier in under 1 ms on a Pixel 7.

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
- **Autolinking.** Expo's autolinking skips the package because it ships a
  `unimodule.json`. [`react-native.config.js`](react-native.config.js)
  registers its Android package.

## Results

Release builds, December 2026, median of three runs (ranges where runs
spread). The 9.9 MB load table is from v0.2; v0.3 changed batches and the
JS-thread numbers, not loading.

- **Pixel 7** (Android 16, Tensor G2): the Android numbers, learnkit and ONNX
  Runtime.
- **iPhone 17** (iOS 27.2): learnkit only; ONNX Runtime can't be installed
  on iOS (see above).

| Measure | learnkit, Pixel 7 | learnkit, iPhone 17 | ONNX Runtime, Pixel 7 |
|---|---|---|---|
| Parity with scikit-learn, 1,000 rows | identical | identical | largest difference 0.015; 971 rows off by more than 1e-9 |
| One row (`predictProbaOne` / `session.run`) | **6.1 µs** | **4.4 µs** | 561 µs |
| 10,000 rows, async | 52 ms | 18 ms | 49 ms |
| 10,000 rows, sync | 90 ms | 58 ms | (no sync API) |
| Load the churn pipeline (1 MB, imported object) | 53 ms | 32 ms | 58 ms, plus 89 ms to decode the bundled bytes |
| Native code, arm64-v8a | 486 KB (`libappmodules.so`, which also holds the app's own native glue) | | 36.3 MB (`libonnxruntime.so`) |

Load a 9.9 MB model (target: under 200 ms):

| How | Pixel 7 | iPhone 17 | Longest JS-thread block (Pixel 7) |
|---|---|---|---|
| `loadModelFromFileAsync(path)` | **97 ms** (85–98) | **30 ms** | 12 ms (no more than idle) |
| `loadModelFromFile(path)`, sync | 128 ms (95–131) | 28 ms | the whole call |
| `loadModelAsync(string)` | 127 ms (126–188) | 47 ms | 49–53 ms (copying the string out of JS) |
| `loadModel(string)`, sync | 112 ms (108–142) | 46 ms | the whole call |
| `loadModelAsync(imported object)` | 285 ms (260–316) | 88 ms | 190–213 ms (`JSON.stringify` alone takes about 120 ms) |

JS thread during an async call on 100,000 rows (target: under 16 ms). In
React Native a `setTimeout(0)` fires on a frame boundary, so even with no
work running the longest gap between ticks is 12 ms (Pixel 7) or 17 ms
(iPhone): this test shows only whether a call costs frames beyond that.

| Call | Pixel 7, longest gap | iPhone 17, longest gap |
|---|---|---|
| idle (no work) | 12 ms | 17 ms |
| `predictProbaAsync`, row objects | 12 ms (12–13) | 17 ms |
| `predictAsync`, 75-tree forest, `Float64Array` | 17 ms (16–18) | 17 ms |

In all, 100,000 row objects take 450 ms on the Pixel 7 and 184 ms on the
iPhone; the forest on 100,000 rows takes 790 ms and 250 ms. In v0.2 the
Pixel 7's longest gaps were 49 ms (row objects) and 82 ms (`Float64Array`).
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
- **Native size: met** (under 500 KB).
- **One message through a text classifier in under 1 ms (v0.7): met,
  about 43× under on the Pixel 7** (23 µs; the longest message 51 µs) and
  8 µs on the iPhone. A message costs the work of its own words: the
  vectorizer's output stays sparse through TF-IDF and the linear model.

**Re-measured in v0.7: the Pixel 7's JS-thread stalls are back.** During
the 100,000-row async call on row objects, the longest gap between ticks
was 40 ms (29–44) on the Pixel 7, against 12 ms in v0.3; the iPhone still
meets the target (17 ms, its idle baseline). It isn't v0.7, nor anything
since v0.3: the same app built today with v0.6.0's library gives 34 ms
(25–34), and with v0.3.0's 36 ms (31–52). So what changed is the phone
or the app's toolchain (React Native, Hermes, Android updates) since the
v0.3 measurement. The gaps come every 20–30 ms through the read, so a
2,500-row chunk now takes longer than the 8 ms reading budget allows for;
smaller chunks are the likely fix.

Measured outside the app, a 9.9 MB load takes 68 ms on the Pixel 7's fast
cores and 355 ms on its slow ones (`taskset`). That gap explains most of
the spread between runs: Android decides which cores run the work.

An Android 16 emulator (Pixel 9 image, 4 cores, Apple-silicon Mac) gave the
v0.1 numbers. It ran about twice as fast as the Pixel 7, and showed none of
the JS-thread stalls.

### iOS without ONNX Runtime

The `onnxruntime-c` CocoaPod downloads from `download.onnxruntime.ai`, whose
TLS certificate doesn't match the host name (still so in December 2026), so
`pod install` fails. On iOS the app therefore leaves ONNX Runtime out:
[`plugins/withOnnxAndroid.js`](plugins/withOnnxAndroid.js) applies the
package's config plugin for Android only, `package.json` excludes it from
iOS autolinking, and the app loads it only where its native module exists
(importing it calls the native module at once). The ONNX measures show as
"skipped". Run on a phone, a release build doesn't show `console.log`, so the
app also writes its results to `Documents/learnkit-bench.json`:

```sh
xcrun devicectl device copy from --device <device> --domain-type appDataContainer \
  --domain-identifier dev.learnkit.benchmark --source Documents/learnkit-bench.json --destination .
```
