# react-native-learnkit

Runs fitted scikit-learn models and pipelines in React Native over JSI. A pure
C++ TurboModule (no Java/Kotlin/Obj-C logic) installs `globalThis.__learnkit`;
a thin TypeScript wrapper in `src/` sits on top. Models reach the app as
`.lk.json` files written by the Python exporter in `python/`. The C++ core has
no dependencies and must match scikit-learn's outputs.

Status: released (npm and PyPI, 0.23.0), feature complete and heading for
1.0 (APIs, format and error codes frozen): preprocessing, linear, tree,
ensemble, neighbours, SVM, naive Bayes, MLP, clustering, decomposition,
text, multi-output and XGBoost/LightGBM/CatBoost models run end to end (C++, JSI,
TS, WebAssembly), sync and `*Async`, object rows and `Float64Array`. The
roadmap (`ROADMAP.md`) is private: it's in `.git/info/exclude`, never commit
it. `docs/supported-models.md` is the public list of what runs.

The design comes from the sibling project react-native-forest (XGBoost and
LightGBM); its patterns for layouts, parity testing and threading apply here.

## Layout

| Path | What |
|---|---|
| `src/` | TS API: `index.ts` (exports), `errors.ts` (`LearnkitError`, the codes), `load.ts` (lazy install, `loadModel*`), `useModel.ts` (React hook), `LearnkitModel.ts` (wrapper class), `worklet.ts` (output shaping and the `worklet*` functions), `types.ts` (public + native types), `NativeLearnkit.ts` (codegen spec, one method `install()`) |
| `cpp/JsonValue.*` | JSON DOM parser; reads numbers itself (Clinger's fast path, then Eisel–Lemire with the table in `cpp/Pow5Table.h`, written by `scripts/generate_pow5_table.py`), bit for bit as `strtod`, which falls back for the rest. Android's `strtod` made it most of a large model's load time. Also `parseUbjson()` for XGBoost's `.ubj` files |
| `cpp/Model.*` | `learnkit::Model`: reads and validates a `.lk.json` file (or an XGBoost/LightGBM model file, turned into one by `xgboostDocument`/`lightgbmDocument` in `Boosters.cpp`; `libraryFormat()` tells them apart), builds the pipeline, parses the sample; the step registry (`stepKinds()`); `loadModelFile()` and the path/URI rules (`modelFilePath()`) |
| `cpp/Steps.*` | Step interfaces (`StepInput`, `Transformer`, `Estimator`, `StringTable`, `ValueError`), scalers, `SimpleImputer`, linear models; `Steps.h` declares every factory. A transformer with scikit-learn's `inverse_transform` overrides `hasInverse()`, `inverseInput()` and `inverseTransform()`; `inverseRow()` in `Inference.cpp` runs them last step first |
| `cpp/Params.h` | Shared readers for step parameters |
| `cpp/Errors.h` | The core's error kinds and `errorCode()`: the stable code each reaches JS with (header only) |
| `cpp/Trees.cpp` | Tree estimators: flat per-estimator node arrays in sklearn's node numbering, numeric and categorical splits; gradient boosting's staged methods (`isStaged()` in `Steps.h`: stages × the method's width per row) |
| `cpp/Encoders.cpp` | `OneHotEncoder`, `OrdinalEncoder`, `ColumnTransformer` and `FeatureUnion` (nested step chains, branch weights), `DictVectorizer` (its keys are the model's optional features: `Feature::optional`, `absentValue()` in `Model.h`) |
| `cpp/NaiveBayes.cpp` | `GaussianNB` and the discrete naive Bayes models |
| `cpp/Neighbors.cpp` | `KNeighbors*`, `RadiusNeighbors*`, `LocalOutlierFactor` (novelty) and `NearestNeighbors` (task `neighbors`, `kneighbors` and `radius_neighbors`): brute force over the stored points, exact distances; `unsettled()` marks rows sklearn's BLAS rounding decides (ties at the cut-off), which `selfTest()` skips; `alignOutput()` accepts `kneighbors`' and `radius_neighbors`' BLAS distances, tied points in another order, and points on the radius. `radius_neighbors` is the one ragged method (`isRagged()` in `Steps.h`): its rows have their own lengths, padded to the width in `run()` and packed by `runRagged()`, which JSI, `lk_run` (`lk_packed()`) and the TS (`radiusNeighborsOf`) use |
| `cpp/Preprocessing.cpp` | Transformers that aren't scaling or encoding: `Binarizer`, `Normalizer`, `KBinsDiscretizer`, `PolynomialFeatures`, `SplineTransformer`, `PowerTransformer`, `QuantileTransformer`, `FunctionTransformer`, the fitted feature selectors (`SelectKBest`, `RFE`, ...) |
| `cpp/Imputers.cpp` | `KNNImputer`, `IterativeImputer` (any supported regressor as its estimator) |
| `cpp/Ensembles.cpp` | Steps that hold whole pipelines, each read by `readNestedPipeline()` (`Model.cpp`): voting, stacking, bagging, AdaBoost, the multi-output wrappers and chains, `TransformedTargetRegressor`; a nested regressor must predict one value per row |
| `cpp/Clustering.cpp`, `cpp/Decomposition.cpp` | `KMeans`/`MiniBatchKMeans`; `PCA`, `IncrementalPCA`, `TruncatedSVD`. Through BLAS in sklearn, so `exact()` is false and they match within the tolerance (`magnitude()`) |
| `cpp/Solvers.cpp` | Transforms that run a solver per row (0.18): `NMF`/`MiniBatchNMF` (cd, mu), sparse coding (`SparseCoder`, the dictionary learners: threshold, OMP, LARS, lasso LARS; not `lasso_cd`), `LatentDirichletAllocation`'s E-step. Within the solver tolerance (1e-6 of the row's largest output); a close call (a stop test near its threshold, near-tied atoms) is `unsettled()`. scikit-learn's NMF transform is batch-dependent, so the exporter scores NMF samples one row at a time (`ROW_BY_ROW`) |
| `cpp/Probabilistic.cpp` | 0.19's probabilistic models: `GaussianMixture`/`BayesianGaussianMixture` (task `clustering`, no `transform`: their clusters are `predict_proba`'s width), `QuadraticDiscriminantAnalysis`, `EllipticEnvelope`, `KernelRidge` (on `PairwiseKernel`, `Projections.cpp`'s kernels), `KernelDensity` (task `density`: `score_samples` only), `LabelPropagation`/`LabelSpreading` (rbf kernel or `NeighbourSearch`), the covariance estimators (task `covariance`: `mahalanobis` only; `EllipticEnvelope` without the offset). Within the parity tolerance |
| `cpp/GaussianProcess.cpp` | 0.19's Gaussian processes: the kernel tree (`GpKernel`: RBF, Matern, RationalQuadratic, ExpSineSquared, DotProduct, Constant, White, sums, products, powers), `GaussianProcessRegressor` (`predict`, and `predict_std`/`predict_cov` by forward substitution on `L_`'s lower triangle), `GaussianProcessClassifier` (Laplace, one-vs-rest). `predict_cov` pairs a call's rows, so it goes through `runPacked()` (`isPacked()` in `Steps.h`), never `run()`; JSI and wasm send it the packed way, as `radius_neighbors` |
| `cpp/Projections.cpp` | Linear projections, PLS, LDA, the kernel maps and approximations (0.17); `Isomap` and `LocallyLinearEmbedding` (0.18), on `NeighbourSearch` (`Neighbors.cpp`, also behind `KNeighborsTransformer`/`RadiusNeighborsTransformer`) |
| `cpp/Inspect.*` | `inspectModelFile`: a file's header, task, methods and steps, and whether this runtime can run it, without loading it (skips the large arrays) |
| `cpp/Sha256.*` | SHA-256, for the optional expected hash `loadModel*` takes |
| `cpp/Mlp.cpp` | `MLPClassifier`, `MLPRegressor`: `_forward_pass_fast` per row, layer by layer |
| `cpp/Boosters.cpp` | XGBoost and LightGBM (`XGB*`, `LGBM*`): the library's own model (XGBoost JSON object, LightGBM text) lowered into one node array, from react-native-forest's loader; XGBoost's arithmetic in float32 as XGBoost does it (the softmax sum in double; DART's tolerance allows for XGBoost's arm64 builds fusing `leaf * weight` and the add), LightGBM's in double |
| `cpp/CatBoost.cpp` | CatBoost (`CatBoostClassifier`, `CatBoostRegressor`): CatBoost's own JSON model (`save_model(format="json")`, trimmed by the exporter), symmetric and non-symmetric trees, float32 inputs against borders; a categorical feature is text (a `category` feature read with `textOf()`, or a whole number as its digits) hashed with CityHash64 v1.0; one-hot splits and CTRs (tables in `ctr_data`, keys folded with `foldHash()`, values in float32). `catboostDocument()` turns CatBoost's own file into a document, as `Boosters.cpp` does for the other two. Raw scores are exact; CatBoost's x86 builds use a fast `exp` for probabilities. `apply` only for symmetric trees (the JSON doesn't keep the others' leaf numbers) |
| `cpp/Svm.cpp` | Kernel SVMs (`SVC`, `NuSVC`, `SVR`, `NuSVR`, `OneClassSVM`) as libsvm predicts: kernels, pairwise decisions and votes, Platt probabilities with `multiclass_probability` |
| `cpp/Text.*` | Python's `str.lower()` and `re` word splitting, per Unicode version (other token patterns from 0.22: `TokenPattern`, a subset of `re` with memoized backtracking; the exporter's `token_pattern_problem()` repeats its rules), from `cpp/UnicodeTables.h` (written by `scripts/generate_unicode_tables.py`, which asks Python 3.10 to 3.14 about every code point); tested against `test/text/cases.json` (`scripts/generate_text_cases.py`) |
| `cpp/Vectorizers.cpp` | `CountVectorizer` (`Analyzer`: words, or from 0.22 character n-grams, `text::charNgrams`/`charWbNgrams`), `TfidfVectorizer`, `TfidfTransformer`, `HashingVectorizer` (MurmurHash3; up to 2^20 columns, named on demand by `ColumnNames`; `kMaxOutputColumns` caps what a call returns); a text column holds string ids, read back with `textOf()` from the call's strings (`CallStringsScope`, set by `run()`). They write `SparseRow`s (`Steps.h`), which `forward()` in `Inference.cpp` passes to steps that take them (`sparseInput()`: TF-IDF, linear models, discrete naive Bayes) and writes out densely before any other; both paths must give the same bits |
| `cpp/Packed.*` | Packed arrays (`schema_version` 2): `unpackArrays()` turns each `{packed, shape, base64}` under `steps` into the plain number list it stands for, right after parsing, so steps never see them; the exporter side is `python/learnkit_export/_packed.py` (`export(..., packed=True)`, packs a list only when it gets shorter). Also binary files (`.lkb`, 0.19): `readBinaryFile()` splits "LKB1", the JSON header and the buffer, and `unpackArrays()` turns each `{raw, shape, offset}` into its list the same way; `loadModel`/`inspectModel` take either kind of file by its first bytes. The exporter's `to_binary()` stores each list in the narrowest exact type (int8 to float64); `generate_fixtures.py`'s `BINARY` fixtures get a `.lkb` twin that `learnkit_test` checks bit for bit |
| `cpp/Inference.*` | `run()` a method over rows, `runParallel()` over a `WorkerPool`, `selfTest()`, the parity tolerance (float32's, `Float32Tolerance`, for a model with a step's `"fit_dtype": "float32"`: fitted on float32 data, which scikit-learn computes in float32; the exporter's `register` adds the field and scores the sample as float32) |
| `wasm/LearnkitWasm.cpp` | The WebAssembly build's C interface (`lk_load`, `lk_run`, `lk_info`, …): numbered model handles, JSON for properties, errors through `lk_error()`. Built only by `scripts/build-wasm.sh` (Emscripten, `-Oz`; `.emsdk/` holds the toolchain), whose `scripts/wasm-sources.mjs` writes `src/web/learnkit-wasm*.js` (generated, not committed): the glue as code, the glue as text for the worker, the module as a string of one character per byte |
| `src/web/` | The web's `NativeLearnkit` (`WebLearnkit.ts`) on that interface; bundlers pick `src/runtime.web.ts` over `runtime.ts`, so the rest of `src/` runs unchanged. `ready()` resolves when the module has loaded. Async calls go to a Blob Web Worker (`worker.ts`) that gets the page's compiled module; `core.ts` holds the calls into the module both sides run, copied into the worker as source text, so they stand alone (no imports, outer names, async/await, classes, spread) |
| `cpp/LearnkitJsi.*` | JSI bindings: `installLearnkit()`, `ModelHostObject`, async calls started on a fixed `JobQueue` (never a thread per call) and computed on the shared `WorkerPool`; `wrapModel()` tells the engine a model's size |
| `cpp/NativeLearnkitModule.*` | TurboModule shim: `install()` → `installLearnkit(rt, CallInvoker dispatcher)` |
| `ios/LearnkitModuleProvider.*` | iOS module provider (wired by `codegenConfig.ios.modulesProvider`) |
| `cpp/sources.cmake` | The C++ sources, listed once (the core, and the two JSI files); `cpp/CMakeLists.txt` (Android), `test/cpp`, `test/jsi` and `test/fuzz` include it, and configuring fails on a `cpp/*.cpp` it doesn't list. The podspec, `Package.swift` and the WebAssembly build take the directory |
| `react-native.config.js` | Android autolinking of `cpp/CMakeLists.txt` as a pure C++ module |
| `python/tests/` | Exporter tests, a file per family (`test_format.py` for the document as a whole: header, registry, samples, packed and binary files), shared helpers in `support.py`; `test_coverage.py` checks every scikit-learn class is registered or listed, `test_fixtures.py` that the fixtures regenerate |
| `python/learnkit_export/` | Exporter: `build_document`/`export`, step registry in `_steps/` (a module per family, named after the C++ file that runs it; `_base.py` holds `register` and the value helpers, `coverage.py` the won't-support list), constants in `_format.py`, target decoders (`target_encoder=`: `LabelEncoder`, `LabelBinarizer`, `MultiLabelBinarizer`) in `_targets.py` |
| `example/` | React Native 0.89 app (SPM on iOS); `scripts/train_models.py` writes its models; `learnkitexample://parity` (Android) or launch argument `-LearnkitParity YES` (iOS) runs `selfTest()` on every fixture |
| `example-expo/` | Expo SDK 58 development build (CocoaPods); runs the parity check, the `loadModelFromFile` checks (an asset, a written file) and the worklet checks (UI and worker runtimes) on launch; a Worklets tab with a gesture and a VisionCamera frame-processor demo (`scripts/train_worklet_models.py` writes their models); a Messages tab with a text classifier scored as you type (`scripts/train_message_model.py`), also checked on launch; native folders come from `expo prebuild` and aren't committed. On the web (`npm run web`) Metro picks `App.web.tsx` (parity in the Web Worker, the web's checks, the Messages tab), and `npm run check:web` (CI) exports it and runs it in headless Chrome; `metro.config.js` resolves the library to `../src` on every platform |
| `benchmark/` | Expo app comparing the churn pipeline with onnxruntime-react-native, plus the v0.1 targets and v0.7's (one message through a 20,000-term TF-IDF classifier); `npm run models` writes its models (not committed); results (Pixel 7, iPhone 17) in its README. ONNX Runtime runs on both platforms: on iOS `plugins/withOnnx.js` takes the `onnxruntime-c` pod from Microsoft's NuGet package (the pod's own host has a bad TLS certificate) and `scripts/patch-onnxruntime.js` patches the package for the New Architecture; results are also written to `Documents/learnkit-bench.json` |
| `test/cpp/` | Core tests (`learnkit_test <format dir> <fixtures dir> [library dir]`, `--fixtures`, `--library`, or `--load <files>`): `learnkit_test.cpp` has `main()`, `TestSupport.h` the shared helpers (`check`, `load`, `doc`, `pipeline`, `throwsWith`, `runRows`) and a declaration of every test function, and a file per area defines them (`format_test.cpp`, `steps_test.cpp`, `trees_test.cpp`, `ensembles_test.cpp`, `projections_test.cpp`, `text_test.cpp`, `neighbors_test.cpp`, `svm_mlp_test.cpp`, `boosters_test.cpp`, `fixtures_test.cpp`: the fixture, library and compat harness); a new test file goes into `test/cpp/CMakeLists.txt` |
| `test/jsi/` | Hermes host (`jsi_host.cpp`) running `jsi_test.js` against the bindings and `lib/commonjs` |
| `test/web/` | The web entry's checks (`web_checks.js`: every fixture's `selfTest()`, library files against exports, the wrapper's errors), run in Node (`node_test.cjs`) and headless Chrome (`browser_test.mjs`, esbuild + playwright-core on the installed Chrome) |
| `test/fuzz/` | Loader fuzzing: `fuzz_load.cpp` (load, then run every claimed method), `standalone_main.cpp` (replay and JSON-aware mutations where libFuzzer is missing); CI runs both |
| `test/format/` | Hand-written format test files (not generated) |
| `test/library/` | react-native-forest's test models, saved by XGBoost and LightGBM themselves, with the libraries' outputs (`*.expected.json`); `scripts/generate_library_fixtures.py` writes them, and `learnkit_test` checks every one (`--library DIR` alone) |
| `test/compat/` | Files written by every released learnkit-export (`<version>/*.lk.json`, with samples), from `scripts/generate_compat_files.py` (each version in a `uv` environment; `.venv/bin/python`); `learnkit_test`'s fourth argument checks each as a fixture, so no runtime change breaks a file apps ship. Committed once per release, never regenerated; a Python test wants a folder for every released version |
| `test/fixtures/` | Parity fixtures from `scripts/generate_fixtures.py` (sklearn 1.10; the cases are in `scripts/fixturegen/`, a module per family with `add_fixtures(add)`, the datasets in `data.py`, fitting and writing in `writer.py`); never hand-edit, regenerate. `<name>.expected.json` holds scikit-learn's outputs for the methods the runtime adds beyond a file's (`predict_log_proba`, `inverse_transform`, `decision_path`, `kneighbors`, `radius_neighbors`, the `staged_*` methods, `predict_std`, `predict_cov` (row i: its covariance with each row); `deriveMethods()` in `cpp/Model.cpp`): a file can't list them, since older runtimes refuse unknown methods. `inverse_transform`'s is of the sample's `transform` output, a category as its string. `learnkit_test` adds them to the sample; the JSI and web checks read them too |
| `docs/` | The documentation site's pages (front matter `title`, `group`), including `model-format.md` (the file spec: layout, header fields, the rules every step follows, Parity), `format/*.md` (each step's fields and arithmetic, a page per family: a heading, a fields table or list, then the formula) and `supported-models.md`; the builder routes `format/trees.md` as `#format-trees` and resolves relative links; `docs/site/` holds its CSS and JS. `npm run docs:build` (`scripts/build-docs.mjs`) builds `build/docs/index.html` and fails on broken links; `.github/workflows/docs.yml` publishes it to GitHub Pages from `main` |

## Commands

```sh
npm run test:cpp     # C++ core + parity fixtures (cmake + a C++17 compiler; seconds)
npm run test:jsi     # needs npm install, ninja, CMake >= 3.21; builds Hermes into .hermes/ on first run (slow)
npm run test:python  # exporter; needs pip install -e "python[test]"; run test:cpp first so the cross-checks run
scripts/regen-fixtures.sh            # rewrite test/fixtures (sets the OpenMP path XGBoost/LightGBM need on macOS),
                                     # revert exporter_version-only and k-means noise, list new files to git add
scripts/check-old-sklearn.sh [1.6 ...]  # fixtures from scikit-learn 1.6-1.9 (uv envs in ~/.cache/learnkit-sklearn), checked
npm run test:web     # builds the WebAssembly module (sets up .emsdk/ on first run), then the web checks in Node and Chrome
npm test             # C++, JSI and Python
npm run typecheck    # tsc --noEmit
npm run build        # lib/module, lib/commonjs, lib/typescript
npm run docs:build   # build/docs/index.html

# Sanitizers (CI runs this)
cmake -S test/cpp -B build/asan -DCMAKE_BUILD_TYPE=Debug -DLEARNKIT_SANITIZE=ON && cmake --build build/asan -j && ./build/asan/learnkit_test test/format test/fixtures test/library test/compat
cmake -S test/cpp -B build/tsan -DCMAKE_BUILD_TYPE=Debug -DLEARNKIT_TSAN=ON && cmake --build build/tsan -j && ./build/tsan/learnkit_test test/format test/fixtures test/library test/compat
scripts/test-cpp-sharded.sh build/asan  # the same tests in one process per core (learnkit_test --shard I/N); CI runs the sanitizers so
LEARNKIT_TSAN=ON scripts/test-jsi.sh  # JSI tests under TSan (one model from two runtimes on two threads)

# Loader fuzzing (ASan + UBSan; a failing input is left in fuzz-crash.lk.json, or --crash FILE's)
cmake -S test/fuzz -B build/fuzz && cmake --build build/fuzz -j && ASAN_OPTIONS=max_allocation_size_mb=64:allocator_may_return_null=0 ./build/fuzz/learnkit_fuzz_standalone --mutate 100000 test/format/*.lk.json test/fixtures/*.lk.json test/fixtures/*.lkb test/fixtures/*.model.* test/library/*.json test/library/*.ubj test/library/*.txt test/compat/*/*.lk.json
```

## Checking the example apps on devices

Before a major release or an RC: both apps as Release builds, which run
`selfTest()` on every fixture. Debug builds need Metro and prove less.

```sh
# Android phone (export ANDROID_SERIAL=<serial from adb devices>)
cd example-expo && CI=1 npx expo prebuild --platform android && (cd android && ./gradlew :app:assembleRelease -q)
adb install -r android/app/build/outputs/apk/release/app-release.apk && adb logcat -c
adb shell monkey -p dev.learnkit.expoexample -c android.intent.category.LAUNCHER 1
adb logcat -d -s ReactNativeJS:V | grep -o '\[learnkit-expo\].*'     # parity: N/N passed, files, worklets, messages

cd example/android && ./gradlew :app:assembleRelease -q -PreactNativeArchitectures=arm64-v8a
adb install -r app/build/outputs/apk/release/app-release.apk
adb shell am start -a android.intent.action.VIEW -d "learnkitexample://parity" com.learnkitexample
adb logcat -d -s ReactNativeJS:V | grep -o '\[learnkit-example\].*'

# iOS simulator (SIM=<id from xcrun simctl list devices available>)
cd example/ios && xcodebuild -project LearnkitExample.xcodeproj -scheme LearnkitExample -configuration Release \
  -sdk iphonesimulator -destination "id=$SIM" -derivedDataPath build/DerivedData CODE_SIGNING_ALLOWED=NO build
xcrun simctl install $SIM build/DerivedData/Build/Products/Release-iphonesimulator/LearnkitExample.app
xcrun simctl launch $SIM org.reactjs.native.example.LearnkitExample -LearnkitParity YES
xcrun simctl io $SIM screenshot shot.png      # a Release build logs nothing: read "N of N models match" off the screen

cd example-expo/ios && xcodebuild -workspace LearnkitExpo.xcworkspace -scheme LearnkitExpo -configuration Release \
  -sdk iphonesimulator -destination "id=$SIM" -derivedDataPath build/DerivedData CODE_SIGNING_ALLOWED=NO build
xcrun simctl install $SIM build/DerivedData/Build/Products/Release-iphonesimulator/LearnkitExpo.app
xcrun simctl launch $SIM dev.learnkit.expoexample
cat "$(xcrun simctl get_app_container $SIM dev.learnkit.expoexample data)/Documents/learnkit-expo.json"
```

- **`example/`'s iOS build hangs at "Resolve Package Graph"** (xcodebuild at full CPU, no compilers) when
  `example-expo/node_modules/react-native-learnkit` or `benchmark/node_modules/react-native-learnkit`
  exist: they link to the repository root, which is the Swift package, so the scan loops. Remove the
  two links, build, then put them back (`ln -s ../.. <path>`).
- **"Build input files cannot be found" in `example-expo/ios`**: the generated project is older than
  `node_modules`. `CI=1 arch -arm64 npx expo prebuild --clean --platform ios` regenerates it (and drops
  the signing team a phone build needs; the device-bench skill says how to add it).
- A native build outlasts a foreground command's ten minutes: start it with `nohup ... > log 2>&1 &` and
  wait for "BUILD SUCCEEDED" or the APK. Don't wait on the Gradle process: its daemon stays alive.
- The installs touch the apps' `package-lock.json`: `git checkout` them afterwards.
- A real iPhone: as the device-bench skill's iPhone section, with these apps' bundle ids.

## Rules that are easy to break

- **React Native first.** New Architecture only. API choices start from the
  app: plain-object rows keyed by feature name, imported `.lk.json` objects as
  sources, sync for small work and `*Async` for anything heavy.
- **Parity is the product.** Outputs must match scikit-learn within the rule in
  `docs/model-format.md` ("Parity"); transforms bit-identical. Every supported
  step gets parity fixtures in `scripts/fixturegen/` (its family's module). Steps work one
  row at a time so every path (batch, single row, async) gives the same bits.
- **Repeat sklearn's arithmetic.** Same operations in the same order
  (`x -= mean; x /= scale`), no fused multiply-add: `-ffp-contract=off` in the
  CMake builds and `#pragma clang fp contract(off)` in every step file.
  numpy's `np.sum` order is in `numpySum()`. Trees see float32-rounded input
  where sklearn casts to float32 (`Estimator::float32Input`, applied in
  `Inference.cpp`). Batches split over threads (`runParallel`) by rows,
  never inside a row, so the bits don't change.
- **The file is strict JSON** so apps can import it: NaN is `null`, infinities
  are refused by the exporter. The C++ reads `null` as NaN in numeric places.
- **The format only grows** by the rule in `docs/model-format.md` ("Compatibility"): a new
  step, method or option value needs no new `schema_version` (older runtimes refuse it by
  name); a new optional field an older runtime must not ignore raises it, only for files that
  carry the field; nothing changes meaning or becomes required.
- **The format has two sides.** A change to the file format touches
  `cpp/Model.*`, `python/learnkit_export/`, and `docs/model-format.md`.
  `schema_version` lives in `kSchemaVersion` (`cpp/Model.h`) and
  `SCHEMA_VERSION` (`_format.py`); a test checks they agree.
- **A new step kind is registered twice:** `stepKinds()` in `cpp/Model.cpp`
  and in the exporter's family module under `_steps/` (a test checks they match). Document its
  parameters in its family's page under `docs/format/` (a heading naming the step in backticks;
  a test checks the page names every field the fixtures' steps carry, and "`X`'s fields" counts
  as naming X's), list it in `docs/supported-models.md`, and add fixtures.
- **Keep the core C++17.** `test/cpp` builds `JsonValue`/`Model` as C++17.
  Only `LearnkitJsi.cpp` and `NativeLearnkitModule.cpp` may use C++20. The
  core also builds as WebAssembly (`scripts/build-wasm.sh` takes every
  `cpp/*.cpp` but those two): no threads or files on that path.
- **Example apps use the library from the repository** (`../src` through
  Metro, `../cpp` and `../ios` through autolinking). Their Metro configs block
  the root's `node_modules` so there is one React Native. Edits to `../cpp`
  need a native rebuild.
- **Models can be called from other runtimes.** A worklet library
  (react-native-worklets) wraps a captured `ModelHostObject` in its own
  runtime on its own thread. Keep `get()` and the sync methods free of
  per-runtime state, read `model_` only through `current()` (it is guarded
  by a mutex), and offer the `*Async` methods only on the home runtime.
  `runInWorklet` in `test/jsi/jsi_host.cpp` tests this.
- **`src/worklet.ts` is copied into worklet runtimes.** Every function in it
  starts with `'worklet'`, and it imports nothing at run time (types only):
  the worklets Babel plugin copies a worklet and the functions it calls, and
  nothing else. `LearnkitModel` shapes outputs with these same functions so
  both paths agree. `jsi_test.js` checks the directives and runs the
  compiled module in a second runtime.
- **Native API changes touch seven places:** `cpp/LearnkitJsi.cpp` (including
  `getPropertyNames`), `src/types.ts` (`NativeLearnkitModel` /
  `NativeLearnkit`), `src/LearnkitModel.ts` or `src/load.ts`,
  `test/jsi/jsi_test.js`, the web side (`wasm/LearnkitWasm.cpp` and
  `src/web/WebLearnkit.ts`, which repeats `readInput()`'s checks and
  messages), `test/web/web_checks.js`, and the docs.
- **Version is duplicated:** `package.json` `version`, `kVersion` in
  `cpp/LearnkitJsi.cpp`, and `__version__` / `version` in the exporter
  (`python/learnkit_export/__init__.py`, `python/pyproject.toml`). A test
  checks package.json against the exporter. The WebAssembly build takes
  package.json's at build time (`LEARNKIT_VERSION`), so it has no copy.
- **Category strings** are ids in the model's `StringTable` (unknown strings
  are `kUnknownString`). Steps say which column kinds they take
  (`acceptsStrings()`); the loader refuses string columns anywhere else.
  The exporter derives encoder tables from sklearn's own `transform`, not
  from private attributes, wherever it can.
- **Untrusted files.** A model may come from a download. Every number the
  loader turns into a count, index or size is bounds-checked
  (`params::wholeNumber`), and anything that sizes an allocation must be
  backed by arrays present in the file. A file that loads must be safe to
  run: the fuzzer runs every method on every model it loads.
  `docs/security.md` states the limits in one table: a new or changed limit
  goes there too.
- **Errors:** C++ throws `std::runtime_error`; the JSI layer prefixes messages
  with `[react-native-learnkit] `. Keep that prefix in user-facing TS errors.
  Every error carries a stable `code` (`LearnkitErrorCode`, `src/errors.ts`;
  `docs/errors.md` lists them): the core's kinds are the subclasses in
  `cpp/Errors.h` (`ValueError`, `UnsupportedError`, `HashError`, `FileError`,
  `ArgumentError`), anything else is `bad_file` while loading and `bad_input`
  during a call (`errorCode()`). Add context to a message with
  `rethrowWith()`, which keeps the kind. JSI's `throwJs()`, wasm's
  `setError()`, the web's `fail()` and `lkError()` in `worklet.ts` take the
  code; TS throws `LearnkitError`. Codes only grow.
  Messages name the field, feature or step at fault. A bad input value
  throws `ValueError` from the step (naming column and step); the runtime
  adds the row.
- **Never load pickles.** The exporter reads fitted objects in Python and
  writes plain JSON; the runtime reads only that.
- **Format:** `.clang-format` (Google, 120 cols); `.clang-format-ignore` keeps it off `LearnkitJsi.cpp`, `LearnkitWasm.cpp` and the generated `UnicodeTables.h`, which are laid out by hand. TS is `strict` with
  `noUnusedLocals`/`noUnusedParameters`.
