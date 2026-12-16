# Benchmark: react-native-learnkit and ONNX Runtime

An Expo SDK 58 app that runs the same scikit-learn pipeline through
react-native-learnkit and through
[onnxruntime-react-native](https://www.npmjs.com/package/onnxruntime-react-native)
1.24.3, and checks the targets for v0.1:

- one row through a pipeline faster than ONNX Runtime;
- async calls that block the JS thread for less than a frame (16 ms);
- a 10 MB model loading in under 200 ms;
- native code under 500 KB per Android ABI.

The pipeline is the example app's churn model: a `ColumnTransformer`
(`OneHotEncoder` on two string columns; `SimpleImputer` and `StandardScaler`
on three numbers) and a 100-tree `RandomForestClassifier`.
[`scripts/build_models.py`](scripts/build_models.py) exports it twice, to a
`.lk.json` file and to ONNX with skl2onnx. It also writes 1,000 held-out rows
with scikit-learn's probability for each, and a 75-tree regression forest of
about 10 MB for the load test.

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

The models (`src/models/`, about 13 MB) aren't committed: `npm run models`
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

Android 16 emulator (Pixel 9 image, arm64-v8a, 4 cores, on an Apple-silicon
Mac), release build, December 2026. The numbers are from one of three runs;
the other two agree except where a range is given.

| Measure | react-native-learnkit | ONNX Runtime |
|---|---|---|
| Parity with scikit-learn, 1,000 rows | identical (largest difference 0) | largest difference 0.015; 981 rows off by more than 1e-9 |
| One row (`predictProbaOne` / `session.run`) | **3.2 µs** | 178 µs |
| 10,000 rows, async | 26 ms | 22 ms |
| 10,000 rows, sync | 60 ms | (no sync API) |
| Load the churn pipeline (1 MB) | 26 ms | 22 ms, plus 30 ms to decode the bundled bytes |
| Native code, arm64-v8a | under 436 KB (`libappmodules.so`, which also holds the app's codegen glue) | 36.3 MB (`libonnxruntime.so`) |

Load a 9.9 MB model (target: under 200 ms):

| How | Total | Longest JS-thread block |
|---|---|---|
| `loadModelAsync(string)` | 174 ms | 28 ms (copying the string out of JS) |
| `loadModelAsync(imported object)` | 230 ms | 82 ms (`JSON.stringify` alone takes 56 ms) |
| `loadModel(string)`, sync | 176 ms | the whole call |

JS thread during an async call on 100,000 rows (target: under 16 ms). In
React Native a `setTimeout(0)` fires on a frame boundary, so with no work
running the longest gap between ticks is already 17–20 ms: this test can only
show whether a call costs frames beyond that floor.

| Call | Total | Longest gap between ticks |
|---|---|---|
| idle (no work) | | 20 ms |
| `predictProbaAsync`, row objects | 199 ms | 23 ms (22–40 ms over three runs) |
| `predictAsync`, 75-tree forest, `Float64Array` | 347 ms | 18 ms (18–28 ms) |

### Against the targets

- **One row: met, about 55× faster.** Most of ONNX Runtime's time per call is
  fixed cost: building tensors and an async round trip.
- **Batches: close.** Async calls split a large batch over a pool of worker
  threads (one fewer than the cores, at most 4), which brought 10,000 rows
  from 60 ms to 26 ms on 4 cores; ONNX Runtime takes 22 ms in float32.
- **10 MB load: met from a string** (174 ms). Loading from an imported
  object misses (230 ms), because the object is turned back into a string
  first. Ship large models as strings or files.
- **JS-thread blocking: near the floor.** More than 10,000 row objects are
  read 10,000 at a time, and each chunk's results are shaped as it arrives,
  so no single step holds the JS thread for long. A sharper measurement
  needs a physical phone and frame timings.
- **Native size: met.**

Not measured yet: iOS. The `onnxruntime-c` CocoaPod downloads from
`download.onnxruntime.ai`, whose TLS certificate doesn't match the host
name, so `pod install` fails.
