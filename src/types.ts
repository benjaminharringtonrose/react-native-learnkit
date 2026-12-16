/** What a model predicts, from `output.task` in the model file. */
export type Task = 'classification' | 'regression' | 'anomaly_detection' | 'transform';

/**
 * How an input column is read: `'number'` (a number or `null`), `'category'`
 * (a string or `null`), or `'unused'` (dropped by the pipeline, so any value
 * or none).
 */
export type FeatureType = 'number' | 'category' | 'unused';

/** A class label as scikit-learn stores it in `classes_`. */
export type ClassLabel = string | number;

/** scikit-learn method names a model file can declare. */
export type SklearnMethod =
  | 'predict'
  | 'predict_proba'
  | 'decision_function'
  | 'transform'
  | 'score_samples'
  | 'apply';

/**
 * The top of a `.lk.json` file, as Metro gives it to you when you import the
 * file: `import churn from './models/churn.lk.json'`. The full format is in
 * docs/model-format.md.
 */
export interface LearnkitModelFile {
  readonly format: 'learnkit';
  readonly schema_version: number;
  readonly [key: string]: unknown;
}

/**
 * A model to load: the imported JSON object, the file's text, or its bytes
 * (for example read from an asset or the file system).
 */
export type ModelSource = LearnkitModelFile | string | ArrayBuffer;

/**
 * One input value: a number for a `'number'` feature, a string for a
 * `'category'` feature, or `null` for a missing value.
 */
export type FeatureValue = number | string | null;

/**
 * One input row: every feature, by the names in `model.featureNames`. A row
 * without a feature is an error (except `'unused'` ones); use `null` for a
 * missing value.
 */
export type Row = Readonly<Record<string, FeatureValue>>;

/**
 * Rows to score: an array of row objects, or a `Float64Array` of
 * `rows * featureNames.length` values in feature order (NaN for missing).
 * A `Float64Array` is read in place, without a copy, by the sync methods; it
 * can't hold strings, so models with category features take row objects.
 */
export type Rows = ReadonlyArray<Row> | Float64Array;

/** What `predict` returns per row: a class label, or a regression value. */
export type Prediction = ClassLabel;

/**
 * `decisionFunction` output for row objects, shaped as scikit-learn shapes
 * it: one number per row for a binary classifier, one array per row (a
 * score per class) otherwise.
 */
export type DecisionValues = number[] | number[][];

/** A value `selfTest()` found that differs from scikit-learn's output. */
export interface SelfTestFailure {
  readonly method: SklearnMethod;
  readonly row: number;
  /** Column of the output (the class, for `predict_proba`). */
  readonly column: number;
  readonly expected: number | ClassLabel;
  readonly actual: number | ClassLabel;
}

/** Result of `selfTest()`: the model run on the parity sample in its file. */
export interface SelfTestResult {
  /** Every output matched scikit-learn's within the parity tolerance. */
  readonly passed: boolean;
  /** Sample rows run. */
  readonly rows: number;
  /** Output values compared. */
  readonly values: number;
  /** Methods compared. */
  readonly methods: SklearnMethod[];
  /** Values that differ. */
  readonly failureCount: number;
  /** The first few values that differ. */
  readonly failures: SelfTestFailure[];
}

/** The raw model object created by the native module. */
export interface NativeLearnkitModel {
  readonly schemaVersion: number;
  readonly exporterVersion: string;
  readonly sklearnVersion: string;
  readonly task: Task;
  /** Classification only. */
  readonly classes: ClassLabel[] | undefined;
  readonly featureNames: string[];
  readonly featureTypes: FeatureType[];
  /** scikit-learn class name of each pipeline step, in order. */
  readonly steps: string[];
  readonly methods: SklearnMethod[];
  readonly hasSample: boolean;
  readonly isDisposed: boolean;
  /** Class indices into `classes` for a classifier, values for a regressor. */
  predict(input: Rows): Float64Array;
  /** Row-major, `classes.length` values per row. */
  predictProba(input: Rows): Float64Array;
  /** Row-major: 1 value per row for a binary classifier, else 1 per class. */
  decisionFunction(input: Rows): Float64Array;
  selfTest(): SelfTestResult;
  /** The async methods are absent only outside React Native (no JS-thread dispatcher). */
  predictAsync?(input: Rows): Promise<Float64Array>;
  predictProbaAsync?(input: Rows): Promise<Float64Array>;
  decisionFunctionAsync?(input: Rows): Promise<Float64Array>;
  selfTestAsync?(): Promise<SelfTestResult>;
  dispose(): void;
}

/** The raw object installed by the native module at `globalThis.__learnkit`. */
export interface NativeLearnkit {
  readonly version: string;
  /** Highest model file `schema_version` this runtime reads. */
  readonly schemaVersion: number;
  /** scikit-learn classes this runtime can run. */
  readonly supportedSteps: string[];
  loadModel(source: string | ArrayBuffer): NativeLearnkitModel;
  /** Absent only outside React Native (no JS-thread dispatcher). */
  loadModelAsync?(source: string | ArrayBuffer): Promise<NativeLearnkitModel>;
}
