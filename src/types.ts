/** What a model predicts, from `output.task` in the model file. */
export type Task =
  | 'classification'
  | 'regression'
  | 'anomaly_detection'
  | 'transform'
  | 'clustering'
  | 'neighbors'
  | 'density'
  | 'covariance';

/**
 * How an input column is read: `'number'` (a number or `null`),
 * `'category'` (a category string or `null`), `'text'` (a document a text
 * vectorizer reads, a string) or `'hashed'` (what a `FeatureHasher` reads: a
 * {@link HashedValue}).
 */
export type FeatureType = 'number' | 'category' | 'text' | 'hashed';

/** A class label as scikit-learn stores it in `classes_` (booleans from 0.22). */
export type ClassLabel = string | number | boolean;

/**
 * scikit-learn method names a model offers. A model file declares all but
 * `predict_log_proba`, `inverse_transform`, `decision_path`,
 * `radius_neighbors`, the `staged_*` methods, `predict_joint_log_proba`,
 * and `predict_std` and `predict_cov` (`predict(return_std=True)` and
 * `predict(return_cov=True)`), which the runtime offers wherever
 * scikit-learn has them, and `kneighbors`, which only a
 * `NearestNeighbors` file declares. `mahalanobis` is the covariance
 * estimators' and `EllipticEnvelope`'s. `score` (0.20) is scikit-learn's
 * `score(X, y)`, which the runtime offers where scikit-learn has it.
 */
export type SklearnMethod =
  | 'predict'
  | 'predict_proba'
  | 'decision_function'
  | 'transform'
  | 'score_samples'
  | 'apply'
  | 'predict_log_proba'
  | 'inverse_transform'
  | 'decision_path'
  | 'kneighbors'
  | 'radius_neighbors'
  | 'staged_predict'
  | 'staged_predict_proba'
  | 'staged_decision_function'
  | 'predict_joint_log_proba'
  | 'predict_std'
  | 'predict_cov'
  | 'mahalanobis'
  | 'score';

/**
 * The top of a `.lk.json` file, as Metro gives it to you when you import the
 * file: `import churn from './models/churn.lk.json'`. The full format is in
 * docs/model-format.md. (`format` is typed `string` because TypeScript types
 * an imported JSON file's strings that way; the loader checks it.)
 */
export interface LearnkitModelFile {
  readonly format: string;
  readonly schema_version: number;
  readonly [key: string]: unknown;
}

/**
 * A model to load: the imported JSON object, the file's text, or its bytes
 * as an `ArrayBuffer` or `Uint8Array` (for example read from an asset or the
 * file system). A `.lk.json` file, or
 * an XGBoost (JSON or UBJSON), LightGBM (text) or CatBoost (JSON) model as
 * `save_model` writes it.
 */
export type ModelSource = LearnkitModelFile | string | ArrayBuffer | Uint8Array;

/** Options for the `loadModel*` functions. */
export interface LoadOptions {
  /**
   * The SHA-256 the file must have, as 64 hex digits (for example from the
   * server the app downloaded the model from; `learnkit_export.file_sha256`
   * computes it). A file with any other content is refused before it is
   * parsed. Only for a file, a string or an `ArrayBuffer`: an imported
   * object is no longer the file's bytes.
   */
  sha256?: string;
  /**
   * For a model whose final step is XGBoost, LightGBM or CatBoost: use only
   * boosting rounds `[begin, end)`, as XGBoost's `iteration_range` (LightGBM's
   * `start_iteration=begin, num_iteration=end - begin`; CatBoost's
   * `ntree_start=begin, ntree_end=end`). Every method uses
   * them. The file's parity sample, computed with every round, is dropped.
   */
  iterationRange?: readonly [number, number];
}

/** What `inspectModelFile` finds in a model file, without loading it. */
export interface ModelInfo {
  /** The file's size in bytes. */
  readonly bytes: number;
  /** 0 when missing or invalid. */
  readonly schemaVersion: number;
  readonly exporterVersion: string;
  readonly sklearnVersion: string;
  readonly task: string;
  readonly methods: string[];
  /** The pipeline's step types, in order. */
  readonly steps: string[];
  /** Step types, nested ones too, that this runtime can't run. */
  readonly unsupportedSteps: string[];
  readonly numFeatures: number;
  readonly hasSample: boolean;
  readonly metadata?: ModelMetadata;
  /**
   * Whether this runtime should be able to load the file. A file can still
   * fail to load if its contents are invalid.
   */
  readonly supported: boolean;
  /** Why it isn't supported, in the loader's words; empty when it is. */
  readonly problems: string[];
}

/** App-defined fields written at export (`export(..., metadata={...})`). */
export type ModelMetadata = { readonly [key: string]: unknown };

/**
 * A `'hashed'` feature's value: what scikit-learn's `FeatureHasher` takes for
 * one row, by its `input_type`: an object of feature names to numbers or
 * strings (`'dict'`), a list of names (`'string'`), or a list of
 * `[name, value]` pairs (`'pair'`). Names the model never saw are hashed
 * like any other.
 */
export type HashedValue =
  | Readonly<Record<string, number | string | boolean | null>>
  | ReadonlyArray<string>
  | ReadonlyArray<readonly [string, number | string | boolean | null]>;

/**
 * One input value: a number for a `'number'` feature (or `true` and `false`,
 * read as 1 and 0 as numpy reads them), a string for a `'category'` or
 * `'text'` feature, a {@link HashedValue} for a `'hashed'` feature, or `null`
 * for a missing value (which text and hashed features don't take).
 */
export type FeatureValue = number | string | boolean | null | HashedValue;

/**
 * One input row: every feature, by the names in `model.featureNames`. A row
 * without a feature is an error; use `null` for a missing value. Other keys
 * are ignored.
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
 * `predict`'s options (0.19), as scikit-learn's `predict(return_std=True)`
 * and `predict(return_cov=True)`: Gaussian process regression, and
 * `BayesianRidge` and `ARDRegression` (`returnStd` only). At most one.
 */
export interface PredictOptions {
  returnStd?: boolean;
  returnCov?: boolean;
}

/**
 * `score`'s targets (0.20), one per row as `predict` gives them: a class
 * label (or a value) per row, or an array of `targets` labels (values) per
 * row for several outputs. A `Float64Array` holds them as `predict` gives
 * them for a `Float64Array` input: class indices for a classifier (-1 for a
 * label it doesn't know), `targets` per row.
 */
export type ScoreTargets = ReadonlyArray<ClassLabel | ReadonlyArray<ClassLabel>> | Float64Array;

/** `score`'s options (0.20). */
export interface ScoreOptions {
  /** scikit-learn's `sample_weight`: one finite weight per row. */
  sampleWeight?: ReadonlyArray<number> | Float64Array;
}

/**
 * `predict(rows, { returnStd: true })`: the predictions, and their standard
 * deviations in the same shape (a number per row, or an array of `targets`
 * numbers per row for several targets).
 */
export interface PredictionWithStd<P = number> {
  mean: P[];
  std: P[];
}

/**
 * `predict(rows, { returnCov: true })`: the predictions, and the covariance
 * between every pair of the call's rows: `cov[i][j]`, or `cov[i][j][t]` per
 * target for several targets (`number[][][]`), as scikit-learn's array.
 */
export interface PredictionWithCov<P = number, C = number[][]> {
  mean: P[];
  cov: C;
}

/**
 * `decisionFunction` output for row objects, shaped as scikit-learn shapes
 * it: one number per row for a binary classifier, one array per row (a
 * score per class) otherwise.
 */
export type DecisionValues = number[] | number[][];

/**
 * One value of `transform` output for row objects: a number, or for a column
 * of category strings (as a `SimpleImputer` or a passthrough gives one) the
 * string, or `null` where it is missing.
 */
export type TransformValue = number | string | null;

/**
 * Input to `inverseTransform`: rows of `transform` output, each an array of
 * `featureNamesOut.length` numbers (null or NaN for missing), or a
 * `Float64Array` of `rows * featureNamesOut.length` values.
 */
export type InverseRows = ReadonlyArray<ReadonlyArray<number | null>> | Float64Array;

/**
 * `kneighbors`' output, as scikit-learn's `(distances, indices)`: per row,
 * the k nearest stored (training) points, nearest first, and their indices
 * in the order the model was fitted on.
 */
export interface KNeighbors {
  distances: number[][];
  indices: number[][];
}

/** `kneighborsOne`'s output: one row's k nearest points. */
export interface KNeighborsRow {
  distances: number[];
  indices: number[];
}

/**
 * `radiusNeighbors`' output, as scikit-learn's
 * `radius_neighbors(X, sort_results=True)`: per row, every stored (training)
 * point within the radius, nearest first, and their indices; a row's lists
 * may be empty.
 */
export type RadiusNeighbors = KNeighbors;

/** `radiusNeighborsOne`'s output: one row's points within the radius. */
export type RadiusNeighborsRow = KNeighborsRow;

/**
 * Native `transform` output when some output columns hold category strings:
 * in those columns, `values` holds an index into `strings` (NaN for missing).
 */
/** @internal The native methods that have an `*Async` form taking rows. */
export type AsyncMethod =
  | 'predict'
  | 'predictProba'
  | 'decisionFunction'
  | 'transform'
  | 'scoreSamples'
  | 'apply'
  | 'predictLogProba'
  | 'decisionPath'
  | 'kneighbors'
  | 'radiusNeighbors'
  | 'stagedPredict'
  | 'stagedPredictProba'
  | 'stagedDecisionFunction'
  | 'predictJointLogProba'
  | 'predictStd'
  | 'predictCov'
  | 'mahalanobis';

export interface NativeTransformOutput {
  readonly values: Float64Array;
  readonly strings: string[];
}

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
  /** Classification with one output only. */
  readonly classes: ClassLabel[] | undefined;
  /** A classifier with several outputs: each output's classes. */
  readonly outputClasses: ClassLabel[][] | undefined;
  /** Each output's name, when the file has them (a multilabel model's labels). */
  readonly outputNames: ClassLabel[] | undefined;
  /** Values `predict` gives per row: more than 1 for a multi-output model. */
  readonly targets: number;
  /** The input columns: `featureNames.length`, without building the names. */
  readonly numFeatures: number;
  readonly featureNames: string[];
  readonly featureTypes: FeatureType[];
  /** Each category feature's known strings, by feature name. */
  readonly featureCategories: Readonly<Record<string, string[]>>;
  /**
   * Features a row may leave out (a `DictVectorizer`'s keys): a left-out
   * number reads as 0, a left-out category as a string the model doesn't
   * know. Empty for most models.
   */
  readonly optionalFeatures: string[];
  /** Names of the `transform` output columns; transform pipelines only. */
  readonly featureNamesOut: string[] | undefined;
  /** Type of each `transform` output column; transform pipelines only. */
  readonly featureTypesOut: FeatureType[] | undefined;
  /** scikit-learn class name of each pipeline step, in order. */
  readonly steps: string[];
  readonly methods: SklearnMethod[];
  readonly hasSample: boolean;
  /** The file's `metadata` object (a new copy on each read), if it has one. */
  readonly metadata: ModelMetadata | undefined;
  readonly isDisposed: boolean;
  /** Class indices into `classes` for a classifier, values for a regressor. */
  predict(input: Rows): Float64Array;
  /** Row-major, `classes.length` values per row. */
  predictProba(input: Rows): Float64Array;
  /** Row-major: 1 value per row for a binary classifier, else 1 per class. */
  decisionFunction(input: Rows): Float64Array;
  /** Row-major, `featureNamesOut.length` values per row. */
  transform(input: Rows): Float64Array | NativeTransformOutput;
  /** One value per row. */
  scoreSamples(input: Rows): Float64Array;
  /** Row-major, one leaf index per tree. */
  apply(input: Rows): Float64Array;
  /** Row-major, `classes.length` values per row. */
  predictLogProba(input: Rows): Float64Array;
  /**
   * Reads `featureNamesOut.length` values per row; writes `featureNames.length`
   * per row, a category feature's as an index into `strings`.
   */
  inverseTransform(input: Float64Array): Float64Array | NativeTransformOutput;
  /**
   * Row-major: per row, each tree's path from its root (node 0) to a leaf,
   * in a slot of the tree's depth + 1 values padded with -1.
   */
  decisionPath(input: Rows): Float64Array;
  /** Row-major: per row, the k distances, then the k indices. */
  kneighbors(input: Rows): Float64Array;
  /** Per row, its own length: [count, count distances, count indices]. */
  radiusNeighbors(input: Rows): Float64Array;
  /**
   * Row-major: per row, `predict`'s, `predictProba`'s or
   * `decisionFunction`'s values after each boosting stage, the stages one
   * after another (`predict`'s as class indices for a classifier).
   */
  stagedPredict(input: Rows): Float64Array;
  stagedPredictProba(input: Rows): Float64Array;
  stagedDecisionFunction(input: Rows): Float64Array;
  /** Row-major, `classes.length` values per row (naive Bayes). */
  predictJointLogProba(input: Rows): Float64Array;
  /** Row-major, `targets` values per row: `predict(return_std=True)`'s std. */
  predictStd(input: Rows): Float64Array;
  /**
   * `predict(return_cov=True)`'s covariance between every pair of the rows:
   * rows × rows × targets, row i's with row j's at (i * rows + j) * targets.
   */
  predictCov(input: Rows): Float64Array;
  /** One value per row: the squared Mahalanobis distance. */
  mahalanobis(input: Rows): Float64Array;
  /**
   * scikit-learn's `score(X, y, sample_weight)`: `y` holds `targets` values
   * per row (a classifier's as class indices, -1 for a label it doesn't
   * know), absent where score takes none (a clusterer, a density model).
   */
  score(input: Rows, y?: Float64Array, sampleWeight?: Float64Array): number;
  selfTest(): SelfTestResult;
  /** The async methods are absent only outside React Native (no JS-thread dispatcher). */
  predictAsync?(input: Rows): Promise<Float64Array>;
  predictProbaAsync?(input: Rows): Promise<Float64Array>;
  decisionFunctionAsync?(input: Rows): Promise<Float64Array>;
  transformAsync?(input: Rows): Promise<Float64Array | NativeTransformOutput>;
  scoreSamplesAsync?(input: Rows): Promise<Float64Array>;
  applyAsync?(input: Rows): Promise<Float64Array>;
  predictLogProbaAsync?(input: Rows): Promise<Float64Array>;
  inverseTransformAsync?(input: Float64Array): Promise<Float64Array | NativeTransformOutput>;
  decisionPathAsync?(input: Rows): Promise<Float64Array>;
  kneighborsAsync?(input: Rows): Promise<Float64Array>;
  radiusNeighborsAsync?(input: Rows): Promise<Float64Array>;
  stagedPredictAsync?(input: Rows): Promise<Float64Array>;
  stagedPredictProbaAsync?(input: Rows): Promise<Float64Array>;
  stagedDecisionFunctionAsync?(input: Rows): Promise<Float64Array>;
  predictJointLogProbaAsync?(input: Rows): Promise<Float64Array>;
  predictStdAsync?(input: Rows): Promise<Float64Array>;
  predictCovAsync?(input: Rows): Promise<Float64Array>;
  mahalanobisAsync?(input: Rows): Promise<Float64Array>;
  scoreAsync?(input: Rows, y?: Float64Array, sampleWeight?: Float64Array): Promise<number>;
  selfTestAsync?(): Promise<SelfTestResult>;
  dispose(): void;
}

/**
 * A model's native object, for use inside a worklet: `LearnkitModel.worklet`.
 * react-native-worklets passes it to a worklet's runtime as it is (a
 * `LearnkitModel` would lose its methods on the way). Its methods are
 * synchronous and give raw output: class indices from `predict`, flat
 * row-major arrays. Shape it with `workletPredict` and the other `worklet*`
 * functions, which give what the `LearnkitModel` methods give.
 */
export type WorkletModel = Pick<
  NativeLearnkitModel,
  | 'task'
  | 'classes'
  | 'outputClasses'
  | 'outputNames'
  | 'targets'
  | 'numFeatures'
  | 'featureNames'
  | 'featureTypes'
  | 'featureCategories'
  | 'optionalFeatures'
  | 'featureNamesOut'
  | 'featureTypesOut'
  | 'steps'
  | 'methods'
  | 'isDisposed'
  | 'predict'
  | 'predictProba'
  | 'decisionFunction'
  | 'transform'
  | 'scoreSamples'
  | 'apply'
  | 'predictLogProba'
  | 'inverseTransform'
  | 'decisionPath'
  | 'kneighbors'
  | 'radiusNeighbors'
  | 'stagedPredict'
  | 'stagedPredictProba'
  | 'stagedDecisionFunction'
  | 'predictJointLogProba'
  | 'predictStd'
  | 'predictCov'
  | 'mahalanobis'
  | 'score'
>;

/** The raw object installed by the native module at `globalThis.__learnkit`. */
export interface NativeLearnkit {
  readonly version: string;
  /** Highest model file `schema_version` this runtime reads. */
  readonly schemaVersion: number;
  /** scikit-learn classes this runtime can run. */
  readonly supportedSteps: string[];
  loadModel(source: string | ArrayBuffer, sha256?: string, iterationRange?: readonly [number, number]): NativeLearnkitModel;
  /** Absent only outside React Native (no JS-thread dispatcher). */
  loadModelAsync?(
    source: string | ArrayBuffer,
    sha256?: string,
    iterationRange?: readonly [number, number],
  ): Promise<NativeLearnkitModel>;
  /** Reads and parses the file at a path or `file://` URI in native code. */
  loadModelFromFile(path: string, sha256?: string, iterationRange?: readonly [number, number]): NativeLearnkitModel;
  /** Absent only outside React Native (no JS-thread dispatcher). */
  loadModelFromFileAsync?(
    path: string,
    sha256?: string,
    iterationRange?: readonly [number, number],
  ): Promise<NativeLearnkitModel>;
  inspectModelFile(path: string): ModelInfo;
  /** Absent where there is no background thread (a worklet runtime). */
  inspectModelFileAsync?(path: string): Promise<ModelInfo>;
}
