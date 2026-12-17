---
title: API reference
group: Reference
---

# API reference

Everything below is exported from `react-native-learnkit`. Errors are `Error`s whose message starts with `[react-native-learnkit] `.

## Loaders

### `loadModel(source)`

```ts
function loadModel(source: ModelSource): LearnkitModel;
```

Parses a model on the JS thread. `source` is an imported `.lk.json` object, the file's text, or its bytes as an `ArrayBuffer`. Throws if the file isn't a valid model.

### `loadModelAsync(source)`

```ts
function loadModelAsync(source: ModelSource): Promise<LearnkitModel>;
```

Like `loadModel`, but parses on a background thread. An imported object is first turned back into text on the JS thread; see [Loading models](loading-models.md#bundling-a-model-with-the-app).

### `loadModelFromFile(path)`, `loadModelFromFileAsync(path)`

```ts
function loadModelFromFile(path: string): LearnkitModel;
function loadModelFromFileAsync(path: string): Promise<LearnkitModel>;
```

Reads and parses the model file at `path` in native code (the async form on a background thread), so the file's text never passes through JavaScript. `path` is a plain path or a `file://` URI; other URIs, such as Android `content://` ones, are refused. See [Paths and URIs](loading-models.md#paths-and-uris).

### `useModel(source)`

```ts
function useModel(source: ModelSource | null | undefined): {
  model: LearnkitModel | undefined;
  error: Error | undefined;
  loading: boolean;
};
```

A React hook that loads `source` with `loadModelAsync`. It disposes the model when the component unmounts or `source` changes. `null` or `undefined` loads nothing. Pass a stable `source`: a new object on every render reloads the model every render.

### `useModelFromFile(path)`

```ts
function useModelFromFile(path: string | null | undefined): {
  model: LearnkitModel | undefined;
  error: Error | undefined;
  loading: boolean;
};
```

`useModel` for a file: loads `path` with `loadModelFromFileAsync`, reloads when it changes, disposes the model on change and on unmount. `null` or `undefined` loads nothing.

### `nativeVersion()`, `supportedSteps()`

```ts
function nativeVersion(): string;    // the native runtime's version
function supportedSteps(): string[]; // the scikit-learn classes it can run
```

## `LearnkitModel`

A loaded model. Rows are `Rows`: an array of row objects, or a `Float64Array` of `rows × featureNames.length` numbers in feature order. Row objects give JavaScript arrays back; a `Float64Array` gives a flat `Float64Array`. See [Predicting](predicting.md#outputs) for each method's shape.

### Methods

| Method | Returns for row objects | Notes |
|---|---|---|
| `predict(rows)` | `Prediction[]` | class labels, regression values, or `1` / `-1` for `IsolationForest`; `predict<number[]>(rows)` for a multi-output regressor (an array per row) |
| `predictOne(row)` | `Prediction` | |
| `predictProba(rows)` | `number[][]` | one probability per class, in the order of `classes` |
| `predictProbaOne(row)` | `number[]` | |
| `decisionFunction(rows)` | `number[]` or `number[][]` | `number[]` for a binary classifier and `IsolationForest` |
| `transform(rows)` | `TransformValue[][]` | pipelines that end in a transformer |
| `transformOne(row)` | `TransformValue[]` | |
| `scoreSamples(rows)` | `number[]` | `IsolationForest` |
| `apply(rows)` | `number[][]` | leaf index per tree: trees, forests, `GradientBoosting*` |
| `selfTest()` | `SelfTestResult` | see [Checking parity](checking-parity.md) |
| `dispose()` | `void` | frees native memory now; later calls throw |

Each of `predict`, `predictProba`, `decisionFunction`, `transform`, `scoreSamples`, `apply` and `selfTest` has an `*Async` form that returns a promise and computes off the JS thread. See [Async and threads](async-and-threads.md).

A method the model doesn't have throws `this model has no <method> (it supports: ...)`.

### Properties

All read-only.

| Property | Type | |
|---|---|---|
| `task` | `Task` | `'classification'`, `'regression'`, `'anomaly_detection'`, `'transform'` or `'clustering'` |
| `classes` | `ClassLabel[] \| undefined` | classifiers only |
| `targets` | `number` | values `predict` gives per row: 1, or a multi-output regressor's number of targets |
| `featureNames` | `string[]` | input columns, in order |
| `featureTypes` | `FeatureType[]` | `'number'` or `'category'` per input column |
| `featureCategories` | `Record<string, string[]>` | the fitted strings of each category feature |
| `featureNamesOut` | `string[] \| undefined` | `transform` output columns |
| `featureTypesOut` | `FeatureType[] \| undefined` | `transform` output column types |
| `steps` | `string[]` | the pipeline's step types |
| `methods` | `SklearnMethod[]` | scikit-learn method names the model has |
| `sklearnVersion` | `string` | scikit-learn version at export |
| `exporterVersion` | `string` | learnkit-export version |
| `hasSample` | `boolean` | whether `selfTest()` can run |
| `isDisposed` | `boolean` | |
| `worklet` | `WorkletModel` | the native model, for a worklet to capture; see [Worklets](worklets.md) |

## Worklet functions

`workletPredict`, `workletPredictProba`, `workletDecisionFunction`, `workletTransform`, `workletScoreSamples` and `workletApply` take a `WorkletModel` (`model.worklet`) and rows, and give what the `LearnkitModel` method of the same name gives. They are worklets: call them inside a Reanimated or VisionCamera worklet, on its thread. See [Worklets](worklets.md).

```ts
const label = workletPredict(model.worklet, [row])[0];
```

## Types

```ts
type FeatureValue = number | string | null;        // null = missing
type Row = Readonly<Record<string, FeatureValue>>; // keyed by feature name
type Rows = ReadonlyArray<Row> | Float64Array;     // NaN = missing in a Float64Array
type ModelSource = LearnkitModelFile | string | ArrayBuffer;

type ClassLabel = string | number;
type Prediction = ClassLabel;
type DecisionValues = number[] | number[][];
type TransformValue = number | string | null;

type Task = 'classification' | 'regression' | 'anomaly_detection' | 'transform' | 'clustering';
type FeatureType = 'number' | 'category';
type SklearnMethod = 'predict' | 'predict_proba' | 'decision_function' | 'transform' | 'score_samples' | 'apply';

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

`WorkletModel` is the native model: the properties `task`, `classes`, `featureNames`, `featureTypes`, `featureCategories`, `featureNamesOut`, `featureTypesOut`, `steps`, `methods` and `isDisposed`, and the sync methods with raw outputs (class indices from `predict`, flat row-major `Float64Array`s).

`LearnkitModelFile` is the shape of an imported `.lk.json` (`format`, `schema_version` and the rest); the loader checks the contents.

## Python: `learnkit_export`

| | |
|---|---|
| `export(estimator, path=None, *, sample=None)` | writes the file and returns the document as a dict; nothing is written with `path=None` |
| `build_document(estimator, *, sample=None)` | the document as a dict |
| `supported_steps()` | the scikit-learn classes the exporter can write |
| `ExportError` | the model can't be exported; a `ValueError` |
| `UnsupportedStepError` | a step has no exporter; has `index` and `step_type` |
| `SCHEMA_VERSION`, `FORMAT`, `__version__` | |

See [Exporting models](exporting-models.md).
