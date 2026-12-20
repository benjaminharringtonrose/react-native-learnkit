---
title: API reference
group: Reference
---

# API reference

Everything below is exported from `react-native-learnkit`. Errors are [`LearnkitError`](#learnkiterror)s: `Error`s whose message starts with `[react-native-learnkit] `, with a `code`.

## Conventions

The API follows a few rules, so a method you haven't used behaves as the ones you have:

- **Names are scikit-learn's, in camelCase**: `predict_proba` is `predictProba`, `kneighbors` is `kneighbors`. `model.methods` and `SklearnMethod` keep scikit-learn's own spelling (`'predict_proba'`).
- **Row objects in, arrays out; a `Float64Array` in, a `Float64Array` out** (flat, row-major), for every method whose rows all have the same length. The methods with nested or ragged results (`decisionPath`, `kneighbors`, `radiusNeighbors`, the `staged*` methods, `predict` with `returnStd` or `returnCov`) give arrays for either input.
- **`*One(row)`** takes one row object and gives what the batch gives for that row. Every method that takes rows has one except `score`.
- **`*Async(...)`** takes the same arguments, returns a promise and computes off the JS thread. Every method has one except the `*One` forms and `dispose`.
- **`workletX(model.worklet, ...)`** is method `x` for a worklet, with the same arguments after the model and the same result.
- **A property a model doesn't have is `undefined`; one it has none of is empty.** `classes` is `undefined` for a regressor, `featureNamesOut` for a model without `transform`; `optionalFeatures` is `[]` and `featureCategories` is `{}` for most models.
- **Missing values** are `null` in a row object and `NaN` in a `Float64Array`.

## Loaders

### `loadModel(source, options?)`

```ts
function loadModel(source: ModelSource, options?: LoadOptions): LearnkitModel;

interface LoadOptions {
  sha256?: string; // 64 hex digits
  iterationRange?: readonly [number, number]; // XGBoost, LightGBM and CatBoost: rounds [begin, end)
}
```

Parses a model on the JS thread. `source` is an imported `.lk.json` object, the file's text, or its bytes as an `ArrayBuffer`. Throws if the file isn't a valid model.

With `sha256`, every loader checks the bytes first and refuses a file with any other content: `the file's SHA-256 is …, not the expected …`. It can't check an imported object, which is no longer the file's bytes, so that combination throws.

With `iterationRange`, a model whose final step is XGBoost, LightGBM or CatBoost keeps only boosting rounds `[begin, end)`, as XGBoost's `iteration_range=(begin, end)` (LightGBM's `start_iteration=begin, num_iteration=end - begin`; CatBoost's `ntree_start=begin, ntree_end=end`, which adds the model's bias only when `begin` is 0); every method then uses those trees. The file's parity sample, computed with all of them, is dropped. A range outside the model's rounds, or on any other model, throws.

### `loadModelAsync(source, options?)`

```ts
function loadModelAsync(source: ModelSource, options?: LoadOptions): Promise<LearnkitModel>;
```

Like `loadModel`, but parses on a background thread. An imported object is first turned back into text on the JS thread; see [Loading models](loading-models.md#bundling-a-model-with-the-app).

### `loadModelFromFile(path, options?)`, `loadModelFromFileAsync(path, options?)`

```ts
function loadModelFromFile(path: string, options?: LoadOptions): LearnkitModel;
function loadModelFromFileAsync(path: string, options?: LoadOptions): Promise<LearnkitModel>;
```

Reads and parses the model file at `path` in native code (the async form on a background thread), so the file's text never passes through JavaScript. `path` is a plain path or a `file://` URI; other URIs, such as Android `content://` ones, are refused. See [Paths and URIs](loading-models.md#paths-and-uris).

### `inspectModelFile(path)`, `inspectModelFileAsync(path)`

```ts
function inspectModelFile(path: string): ModelInfo;
function inspectModelFileAsync(path: string): Promise<ModelInfo>;

interface ModelInfo {
  bytes: number;
  schemaVersion: number; // 0 when missing or invalid
  exporterVersion: string;
  sklearnVersion: string;
  task: string;
  methods: string[]; // as model.methods, but without inverse_transform, which depends on the steps' settings
  steps: string[]; // the pipeline's step types, in order
  unsupportedSteps: string[]; // step types, nested ones too, this runtime lacks
  numFeatures: number;
  hasSample: boolean;
  metadata?: ModelMetadata;
  supported: boolean; // problems is empty
  problems: string[];
}
```

What the file at `path` is, and whether this runtime can run it, without loading it. It reads the header fields and the step types, and skips the rest (trees, coefficients, the sample) without parsing it, so it is several times cheaper than loading. `problems` says, in the loader's words, why this runtime can't run the file: a newer `schema_version`, a step it lacks (`this runtime can't run GaussianProcessClassifier; upgrade react-native-learnkit`), an unknown task or method, or text that isn't JSON. A file with no problems should load, but its contents are only checked when it does.

It throws only when the file can't be read.

### `useModel(source, options?)`

```ts
function useModel(
  source: ModelSource | null | undefined,
  options?: UseModelOptions, // { selfTest?: boolean; iterationRange?: readonly [number, number] }; selfTest defaults to false
): UseModelResult;

interface UseModelResult {
  model: LearnkitModel | undefined; // the model in use
  error: LearnkitError | undefined; // why the last load failed (error.code: 'bad_file', 'hash_mismatch', ...)
  loading: boolean; // a load is in progress
}
```

A React hook that loads `source` with `loadModelAsync`. When `source` changes, the current model stays in use until the new one has loaded; then it is replaced, and disposed after the render that stopped using it. If the new one fails, `error` says why and the current model stays. With `selfTest: true`, a model with a sample must also pass [`selfTest()`](checking-parity.md) to be used. `null` or `undefined` drops the model. The model is disposed when the component unmounts. Pass a stable `source`: a new object on every render reloads the model every render.

### `useModelFromFile(path, options?)`

```ts
function useModelFromFile(
  path: string | null | undefined,
  options?: UseModelFromFileOptions, // UseModelOptions and { sha256?: string }; selfTest defaults to true
): UseModelResult;
```

`useModel` for a file, for models the app downloads. The new file replaces the current model only once it has loaded, matched `sha256` if given, and passed `selfTest()` if it has a sample. So a bad update never replaces a good model: the current one stays in use, and `error` says what was wrong. See [Updating a model](loading-models.md#updating-a-model).

### `ready()`

```ts
function ready(): Promise<void>;
```

Resolves when the runtime can take sync calls: at once on iOS and Android. On the web the WebAssembly module loads in the background, and a sync call before it has loaded throws `the WebAssembly runtime is still loading: await ready() before a sync call, or use loadModelAsync or useModel`. The async loaders and the hooks wait by themselves. See [Web](installation.md#web).

### `nativeVersion()`, `supportedSteps()`

```ts
function nativeVersion(): string;    // the native runtime's version
function supportedSteps(): string[]; // the scikit-learn classes it can run
```

## `LearnkitError`

```ts
class LearnkitError extends Error {
  readonly code: LearnkitErrorCode;
  constructor(code: LearnkitErrorCode, message: string);
}

type LearnkitErrorCode =
  | 'bad_input' | 'value_error' | 'no_method'             // a call
  | 'bad_file' | 'unsupported' | 'hash_mismatch' | 'io'   // a file
  | 'disposed' | 'self_test_failed' | 'not_ready' | 'not_installed' | 'internal';
```

Every error the library throws or rejects with. `instanceof LearnkitError` holds for errors made in native code and in worklets too, which are plain `Error`s with a `code`. Branch on `code`; messages may be reworded. [Errors](errors.md) says what each code means.

## `LearnkitModel`

A loaded model. Rows are `Rows`: an array of row objects, or a `Float64Array` of `rows × featureNames.length` numbers in feature order. Row objects give JavaScript arrays back; a `Float64Array` gives a flat `Float64Array`. See [Predicting](predicting.md#outputs) for each method's shape.

### Methods

| Method | Returns for row objects | Notes |
|---|---|---|
| `predict(rows)` | `Prediction[]` | class labels, regression values, or `1` / `-1` for `IsolationForest`; `predict<number[]>(rows)` for a multi-output regressor (an array per row), `predict<string[]>(rows)` for a multi-output classifier (a label per output) |
| `predict(rows, { returnStd: true })` | `{ mean, std }` | `PredictionWithStd`: Gaussian process regression, `BayesianRidge`, `ARDRegression` (0.19); see [Predicting](predicting.md#uncertainty-returnstd-and-returncov) |
| `predict(rows, { returnCov: true })` | `{ mean, cov }` | `PredictionWithCov`: the covariance between every pair of the rows, Gaussian process regression (0.19) |
| `predictOne(row)` | `Prediction` | |
| `predictProba(rows)` | `number[][]` | one probability per class, in the order of `classes` |
| `predictProbaOne(row)` | `number[]` | |
| `predictLogProba(rows)` | `number[][]` | the log of each probability, as scikit-learn's `predict_log_proba`; see [Predicting](predicting.md#predictlogproba) |
| `predictLogProbaOne(row)` | `number[]` | |
| `predictJointLogProba(rows)` | `number[][]` | naive Bayes: each class's joint log likelihood, as scikit-learn's `predict_joint_log_proba`; see [Predicting](predicting.md#predictjointlogproba) |
| `predictJointLogProbaOne(row)` | `number[]` | |
| `decisionFunction(rows)` | `number[]` or `number[][]` | `number[]` for a binary classifier and `IsolationForest` |
| `decisionFunctionOne(row)` | `number` or `number[]` | |
| `transform(rows)` | `TransformValue[][]` | pipelines that end in a transformer |
| `transformOne(row)` | `TransformValue[]` | |
| `inverseTransform(rows)` | `Row[]` | rows of `transform` output (`InverseRows`) back to the features; see [Predicting](predicting.md#inversetransform) |
| `inverseTransformOne(row)` | `Row` | |
| `scoreSamples(rows)` | `number[]` | `IsolationForest` and the other outlier detectors, `KernelDensity` |
| `scoreSamplesOne(row)` | `number` | |
| `mahalanobis(rows)` | `number[]` | the squared Mahalanobis distance: covariance estimators, `EllipticEnvelope` (0.19) |
| `mahalanobisOne(row)` | `number` | |
| `apply(rows)` | `number[][]` | leaf index per tree: trees, forests, `GradientBoosting*` |
| `applyOne(row)` | `number[]` | |
| `decisionPath(rows)` | `number[][][]` | per row, each tree's node ids from the root to the leaf: trees and forests; see [Predicting](predicting.md#decisionpath) |
| `decisionPathOne(row)` | `number[][]` | |
| `kneighbors(rows)` | `KNeighbors` | `{ distances, indices }`: per row, the `n_neighbors` nearest training points, nearest first: `KNeighbors*`, `LocalOutlierFactor`, `NearestNeighbors`; see [Predicting](predicting.md#kneighbors) |
| `kneighborsOne(row)` | `KNeighborsRow` | `{ distances, indices }` for one row |
| `radiusNeighbors(rows)` | `RadiusNeighbors` | `{ distances, indices }`: per row, every training point within the model's radius, nearest first (maybe none): `RadiusNeighbors*`, `NearestNeighbors`; see [Predicting](predicting.md#radiusneighbors) |
| `radiusNeighborsOne(row)` | `RadiusNeighborsRow` | `{ distances, indices }` for one row |
| `stagedPredict<P>(rows)` | `P[][]` | per row, `predict`'s answer after each boosting stage: `GradientBoosting*`, `HistGradientBoosting*`; see [Predicting](predicting.md#staged-predictions) |
| `stagedPredictOne<P>(row)` | `P[]` | |
| `stagedPredictProba(rows)` | `number[][][]` | per row, per stage, a probability per class (the boosting classifiers) |
| `stagedPredictProbaOne(row)` | `number[][]` | |
| `stagedDecisionFunction(rows)` | `DecisionValues[]` | per row, per stage, `decisionFunction`'s score (or a score per class beyond two) |
| `stagedDecisionFunctionOne(row)` | `DecisionValues` | |
| `score(rows, y?, { sampleWeight }?)` | `number` | scikit-learn's `score`: accuracy, R², D², -inertia, a log-likelihood (0.20); see [Predicting](predicting.md#score) |
| `selfTest()` | `SelfTestResult` | see [Checking parity](checking-parity.md) |
| `dispose()` | `void` | frees native memory now; later calls throw |

Each of `predict`, `predictProba`, `predictLogProba`, `decisionFunction`, `transform`, `inverseTransform`, `scoreSamples`, `apply`, `decisionPath`, `kneighbors`, `radiusNeighbors`, `stagedPredict`, `stagedPredictProba`, `stagedDecisionFunction`, `predictJointLogProba`, `mahalanobis`, `score` and `selfTest` has an `*Async` form (`predictAsync` takes `predict`'s options too) that returns a promise and computes off the JS thread. See [Async and threads](async-and-threads.md).

A method the model doesn't have throws `this model has no <method> (it supports: ...)`, with the code `no_method`.

### Properties

All read-only.

| Property | Type | |
|---|---|---|
| `task` | `Task` | `'classification'`, `'regression'`, `'anomaly_detection'`, `'transform'`, `'clustering'`, `'neighbors'`, `'density'` (`KernelDensity`, from 0.19) or `'covariance'` (the covariance estimators, from 0.19) |
| `classes` | `ClassLabel[] \| undefined` | classifiers with one output only |
| `outputClasses` | `ClassLabel[][] \| undefined` | a classifier with several outputs: each output's classes |
| `outputNames` | `ClassLabel[] \| undefined` | each output's name, when the file has them (a multilabel model exported with a `MultiLabelBinarizer` as `target_encoder`) |
| `targets` | `number` | values `predict` gives per row: 1, a multi-output regressor's number of targets, or a multi-output classifier's number of outputs |
| `featureNames` | `string[]` | input columns, in order |
| `numFeatures` | `number` | how many input columns (`featureNames.length`) |
| `featureTypes` | `FeatureType[]` | `'number'`, `'category'`, `'text'` or `'hashed'` per input column |
| `featureCategories` | `Record<string, string[]>` | the fitted strings of each category feature |
| `optionalFeatures` | `string[]` | features a row may leave out (a `DictVectorizer`'s keys): a left-out number is 0, a left-out category an unknown string. Empty for most models |
| `featureNamesOut` | `string[] \| undefined` | `transform` output columns |
| `featureTypesOut` | `FeatureType[] \| undefined` | `transform` output column types |
| `steps` | `string[]` | the pipeline's step types |
| `methods` | `SklearnMethod[]` | scikit-learn method names the model has |
| `sklearnVersion` | `string` | scikit-learn version at export |
| `exporterVersion` | `string` | learnkit-export version |
| `hasSample` | `boolean` | whether `selfTest()` can run |
| `metadata` | `ModelMetadata \| undefined` | the fields written with `export(..., metadata={...})` |
| `isDisposed` | `boolean` | |
| `worklet` | `WorkletModel` | the native model, for a worklet to capture; see [Worklets](worklets.md) |

## Worklet functions

`workletPredict`, `workletPredictProba`, `workletPredictLogProba`, `workletDecisionFunction`, `workletTransform`, `workletInverseTransform`, `workletScoreSamples`, `workletMahalanobis`, `workletApply`, `workletDecisionPath`, `workletKneighbors`, `workletRadiusNeighbors`, `workletStagedPredict`, `workletStagedPredictProba`, `workletStagedDecisionFunction`, `workletPredictJointLogProba` and `workletScore` take a `WorkletModel` (`model.worklet`) and rows, and give what the `LearnkitModel` method of the same name gives (`workletPredict` takes `predict`'s options). They are worklets: call them inside a Reanimated or VisionCamera worklet, on its thread. See [Worklets](worklets.md).

```ts
const label = workletPredict(model.worklet, [row])[0];
```

## Types

```ts
type FeatureValue = number | string | boolean | null | HashedValue; // null = missing; a boolean is 1 or 0 (0.22)
type HashedValue =                                  // a FeatureHasher's sample (from 0.20)
  | Readonly<Record<string, number | string | boolean | null>> // input_type "dict"
  | ReadonlyArray<string>                                       // "string"
  | ReadonlyArray<readonly [string, number | string | boolean | null]>; // "pair"
type Row = Readonly<Record<string, FeatureValue>>; // keyed by feature name
type Rows = ReadonlyArray<Row> | Float64Array;     // NaN = missing in a Float64Array
type ModelSource = LearnkitModelFile | string | ArrayBuffer | Uint8Array; // a .lk.json, or an XGBoost, LightGBM or CatBoost model file

type ClassLabel = string | number | boolean; // boolean: a model fitted on boolean labels (0.22)
type Prediction = ClassLabel;
type DecisionValues = number[] | number[][];
type TransformValue = number | string | null;
type InverseRows = ReadonlyArray<ReadonlyArray<number | null>> | Float64Array; // transform output

interface KNeighbors { distances: number[][]; indices: number[][] } // per row, nearest first
interface KNeighborsRow { distances: number[]; indices: number[] }
type RadiusNeighbors = KNeighbors;       // a row's arrays may be empty
type RadiusNeighborsRow = KNeighborsRow;

interface PredictOptions { returnStd?: boolean; returnCov?: boolean } // at most one
type ScoreTargets = ReadonlyArray<ClassLabel | ReadonlyArray<ClassLabel>> | Float64Array; // y: a label or value per row
interface ScoreOptions { sampleWeight?: ReadonlyArray<number> | Float64Array }
interface PredictionWithStd<P = number> { mean: P[]; std: P[] }      // std shaped as the predictions
interface PredictionWithCov<P = number, C = number[][]> { mean: P[]; cov: C } // cov[i][j] (cov[i][j][t] per target)

type Task = 'classification' | 'regression' | 'anomaly_detection' | 'transform' | 'clustering' | 'neighbors' | 'density' | 'covariance';
type FeatureType = 'number' | 'category' | 'text' | 'hashed'; // text: a document, as a string; hashed: a HashedValue
type SklearnMethod =
  | 'predict' | 'predict_proba' | 'decision_function' | 'transform' | 'score_samples' | 'apply'
  | 'predict_log_proba' | 'inverse_transform' | 'decision_path' | 'radius_neighbors' // added by the runtime
  | 'staged_predict' | 'staged_predict_proba' | 'staged_decision_function'     // added by the runtime
  | 'predict_joint_log_proba' | 'predict_std' | 'predict_cov'                  // added by the runtime
  | 'mahalanobis'
  | 'kneighbors'; // added by the runtime, but listed by NearestNeighbors files

interface SelfTestResult {
  passed: boolean;
  rows: number;
  values: number;            // values compared
  methods: SklearnMethod[];
  failureCount: number;
  failures: SelfTestFailure[]; // the first 10
}

interface SelfTestFailure {
  method: SklearnMethod;
  row: number;
  column: number;            // the output column, e.g. the class for predict_proba
  expected: number | ClassLabel;
  actual: number | ClassLabel;
}
```

`WorkletModel` is the native model: the properties `task`, `classes`, `featureNames`, `featureTypes`, `featureCategories`, `optionalFeatures`, `featureNamesOut`, `featureTypesOut`, `steps`, `methods` and `isDisposed`, and the sync methods with raw outputs (class indices from `predict`, flat row-major `Float64Array`s).

`LearnkitModelFile` is the shape of an imported `.lk.json` (`format`, `schema_version` and the rest); the loader checks the contents.

## Python: `learnkit_export`

| | |
|---|---|
| `export(estimator, path=None, *, sample=None, metadata=None, text_feature="text", packed=False, target_encoder=None, binary=None, hashed_feature="features")` | writes the file and returns the document as a dict; nothing is written with `path=None` |
| `build_document(estimator, *, sample=None, metadata=None, text_feature="text", packed=False, target_encoder=None, hashed_feature="features")` | the document as a dict |
| `file_sha256(path)` | a written file's SHA-256, for `loadModelFromFile(path, { sha256 })` |
| `to_binary(document)` | the bytes of a binary `.lkb` file for a document from `build_document` (what `export(..., binary=True)` writes) |
| `supported_steps()` | the class names the exporter can write, sorted |
| `ExportError` | the model can't be exported; a `ValueError`, with `reason` (0.22): why, one of `REASONS`'s keys ([What it refuses](exporting-models.md#what-it-refuses)) |
| `REASONS` | a dict: each reason and what it means |
| `UnsupportedStepError` | a step has no exporter; has `index` and `step_type` |
| `SCHEMA_VERSION`, `FORMAT`, `__version__` | |

These names (`learnkit_export.__all__`) are the package's API, and the functions are type-annotated (`py.typed`). Everything else, the modules whose names start with an underscore included, may change in any release. The errors' messages may be reworded; `reason`, `index` and `step_type` are for code.

See [Exporting models](exporting-models.md).
