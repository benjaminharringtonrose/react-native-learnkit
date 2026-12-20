import { LearnkitError } from './errors';
import type {
  AsyncMethod,
  ClassLabel,
  DecisionValues,
  FeatureType,
  InverseRows,
  KNeighbors,
  KNeighborsRow,
  RadiusNeighbors,
  RadiusNeighborsRow,
  ModelMetadata,
  NativeLearnkitModel,
  NativeTransformOutput,
  Prediction,
  PredictOptions,
  PredictionWithCov,
  PredictionWithStd,
  Row,
  Rows,
  ScoreOptions,
  ScoreTargets,
  SelfTestResult,
  SklearnMethod,
  Task,
  TransformValue,
  WorkletModel,
} from './types';
import {
  checkPredictOptions,
  covarianceOf,
  inverseInput,
  inverseRows,
  labelsOf,
  neighborsOf,
  radiusNeighborsOf,
  stagedOf,
  pathsOf,
  shapeRows,
  scoreTargets,
  scoreWeights,
  toArray,
  transformRows,
} from './worklet';

/**
 * A loaded scikit-learn model or pipeline.
 *
 * Methods take rows as an array of objects keyed by feature name, or as a
 * `Float64Array` in feature order. Row objects give JavaScript arrays back;
 * a `Float64Array` gives a flat `Float64Array` back (row-major), which is the
 * fast path for large batches. Every path gives bit-identical numbers.
 *
 * Native memory is freed when the object is garbage-collected; call
 * `dispose()` to free it earlier.
 */
/**
 * Rows of objects an async call reads first, before it knows how fast this
 * model's rows read on this phone. Later chunks are sized for
 * CHUNK_TARGET_MS of reading at the slowest rate seen so far, between
 * MIN_CHUNK and MAX_CHUNK rows. On a Pixel 7 a fixed 2,500 rows came to take
 * 20-30 ms to read (under 8 ms when v0.3 was measured), and the rate swings
 * 2-3x from one chunk to the next, so the slowest rate is the estimate.
 * Shaping a chunk's results when they arrive costs about as much as reading
 * it, so MAX_CHUNK bounds that too. Measured on a Pixel 7 (v0.8): chunks of
 * up to 2,000 rows for 3 ms within an 8 ms budget left 29 ms gaps; these
 * values, 20 ms (12 ms idle).
 */
const FIRST_CHUNK = 500;
const MIN_CHUNK = 100;
const MAX_CHUNK = 1_000;
const CHUNK_TARGET_MS = 2;

/**
 * JS-thread time an async call spends reading chunks back to back before it
 * lets the event loop run; it yields before a chunk that wouldn't fit.
 * Yielding after every chunk instead cost a frame per chunk on iOS, where
 * setTimeout(0) waits for the next frame: 10,000 rows went from 23 ms to
 * 57 ms on an iPhone 17.
 */
const READ_BUDGET_MS = 6;

/**
 * Milliseconds from a monotonic clock where there is one. Through globalThis:
 * an app's TypeScript setup may not declare `performance`.
 */
const clock = (globalThis as { performance?: { now(): number } }).performance;
const now = (): number => (clock ? clock.now() : Date.now());

/** Lets the event loop run (timers, rendering) before going on. */
function nextTurn(): Promise<void> {
  return new Promise<void>((resolve) => setTimeout(() => resolve(), 0));
}

/** Moves "row N" in a native error by `offset`, for a chunk of a larger array. */
function offsetRowError(error: unknown, offset: number): unknown {
  if (offset === 0 || !(error instanceof Error)) return error;
  const message = error.message.replace(/^(\[react-native-learnkit\] row )(\d+)/, (_, head: string, n: string) =>
    head + String(Number(n) + offset),
  );
  if (message === error.message) return error;
  const moved = new Error(message) as Error & { code?: unknown };
  moved.code = (error as { code?: unknown }).code;
  moved.stack = error.stack;
  return moved;
}

/** A chunk's result, or its error with rows numbered from `first`. */
function settle<T>(promise: Promise<T>, first: number): Promise<{ value?: T; error?: unknown }> {
  return promise.then(
    (value) => ({ value }),
    (error) => ({ error: offsetRowError(error, first) }),
  );
}

/** The native methods that take rows and give their output. */
type NativeMethod =
  | 'predict'
  | 'predictProba'
  | 'predictLogProba'
  | 'predictJointLogProba'
  | 'decisionFunction'
  | 'transform'
  | 'decisionPath'
  | 'kneighbors'
  | 'radiusNeighbors'
  | 'stagedPredict'
  | 'stagedPredictProba'
  | 'stagedDecisionFunction'
  | 'scoreSamples'
  | 'mahalanobis'
  | 'apply';

export class LearnkitModel {
  private readonly native: NativeLearnkitModel;
  private cachedClasses: ClassLabel[] | undefined;
  private cachedOutputClasses: ClassLabel[][] | undefined;
  private cachedMetadata: ModelMetadata | undefined | null = null;
  // Read once: an async call that finishes after dispose() still shapes its
  // result.
  private readonly targetCount: number;
  // dispose() during async calls frees the native model when the last one
  // ends (docs: a running call finishes normally); until then only this
  // flag says the model is disposed.
  private disposed = false;
  private inFlight = 0;

  /** @internal Use `loadModel` or `loadModelAsync`. */
  constructor(native: NativeLearnkitModel) {
    this.native = native;
    this.targetCount = native.targets ?? 1;
  }

  /** What the model predicts. */
  get task(): Task {
    return this.live().task;
  }

  /**
   * `classes_` of a classifier, in the order of `predictProba` columns.
   * Undefined for a classifier with several outputs: see `outputClasses`.
   */
  get classes(): ClassLabel[] | undefined {
    return this.live().classes;
  }

  /**
   * A classifier with several outputs (`MultiOutputClassifier`, or a tree,
   * forest or k-neighbours classifier fitted on several class columns): each
   * output's `classes_`, in order. `predict` gives an array of labels per
   * row, one per output; `predictProba` gives each output's probabilities
   * one after another, `outputClasses[0].length` values first.
   */
  get outputClasses(): ClassLabel[][] | undefined {
    return this.live().outputClasses;
  }

  /**
   * Each output's name, for a model with several outputs exported with a
   * `target_encoder` that names them: a multilabel model fitted on a
   * `MultiLabelBinarizer`'s columns has one output per label, named here,
   * in the order of `predict`'s values.
   */
  get outputNames(): ClassLabel[] | undefined {
    return this.live().outputNames;
  }

  /**
   * The values `predict` gives per row: 1, or the number of targets of a
   * multi-output regressor or outputs of a multi-output classifier, whose
   * `predict` gives one array per row (`model.predict<number[]>(rows)`,
   * `model.predict<string[]>(rows)`).
   */
  get targets(): number {
    this.live();
    return this.targetCount;
  }

  /** Input column names (`feature_names_in_`), in order. */
  get featureNames(): string[] {
    return this.live().featureNames;
  }

  /** How many input columns: `featureNames.length`. */
  get numFeatures(): number {
    return this.live().numFeatures;
  }

  /** Type of each input column, aligned with `featureNames`. */
  get featureTypes(): FeatureType[] {
    return this.live().featureTypes;
  }

  /**
   * The strings each category feature is known to take (its encoder's
   * categories), by feature name: for a picker, say. A string outside them
   * is an unknown category, which the encoder's `handle_unknown` decides.
   */
  get featureCategories(): Readonly<Record<string, string[]>> {
    return this.live().featureCategories;
  }

  /**
   * Features a row may leave out: a `DictVectorizer`'s keys, as scikit-learn
   * takes dicts that have only some of them. A left-out number counts as 0,
   * a left-out category as a string the model doesn't know (no column set).
   * Every other feature must be in each row (`null` where missing).
   */
  get optionalFeatures(): string[] {
    return this.live().optionalFeatures;
  }

  /**
   * Names of the `transform` output columns (scikit-learn's
   * `get_feature_names_out()`), for a pipeline of transformers only.
   */
  get featureNamesOut(): string[] | undefined {
    return this.live().featureNamesOut;
  }

  /**
   * Type of each `transform` output column, aligned with `featureNamesOut`:
   * `'category'` or `'text'` for a column of strings passed through.
   */
  get featureTypesOut(): FeatureType[] | undefined {
    return this.live().featureTypesOut;
  }

  /** scikit-learn class name of each pipeline step, in order. */
  get steps(): string[] {
    return this.live().steps;
  }

  /** scikit-learn methods this model supports. */
  get methods(): SklearnMethod[] {
    return this.live().methods;
  }

  /** scikit-learn version the model was exported from. */
  get sklearnVersion(): string {
    return this.live().sklearnVersion;
  }

  /** learnkit-export version that wrote the file. */
  get exporterVersion(): string {
    return this.live().exporterVersion;
  }

  /** Whether the file embeds a parity sample for `selfTest()`. */
  get hasSample(): boolean {
    return this.live().hasSample;
  }

  /**
   * The fields the app wrote at export (`export(..., metadata={...})`), such
   * as a model version or training metrics; `undefined` if there are none.
   */
  get metadata(): ModelMetadata | undefined {
    const live = this.live();
    if (this.cachedMetadata === null) this.cachedMetadata = live.metadata;
    return this.cachedMetadata;
  }

  get isDisposed(): boolean {
    return this.disposed || this.native.isDisposed;
  }

  /**
   * The native model, for a worklet (a Reanimated gesture callback, a
   * VisionCamera frame processor) to capture in place of this object: call
   * it with `workletPredict(model.worklet, rows)` and the other `worklet*`
   * functions, on the worklet's own thread. See "Worklets" in the docs.
   */
  get worklet(): WorkletModel {
    return this.live();
  }

  // --- predict ---------------------------------------------------------------

  /**
   * scikit-learn's `predict`: a class label per row for a classifier, a value
   * per row for a regressor, and an array of `targets` values per row for a
   * multi-output regressor (or labels, one per output, for a multi-output
   * classifier); name that type to get it: `model.predict<number[]>(rows)`.
   */
  predict<P = Prediction>(input: Rows): P[];
  /**
   * With `{ returnStd: true }`, scikit-learn's `predict(X, return_std=True)`:
   * `{ mean, std }`, the standard deviation shaped as the predictions
   * (Gaussian process regression, `BayesianRidge`, `ARDRegression`).
   */
  predict<P = number>(input: Rows, options: { returnStd: true }): PredictionWithStd<P>;
  /**
   * With `{ returnCov: true }`, `predict(X, return_cov=True)` (Gaussian
   * process regression): `{ mean, cov }`, the covariance between every pair
   * of the call's rows (`cov[i][j]`; `cov[i][j][t]` for several targets,
   * typed with `C`). It depends on all the rows passed together.
   */
  predict<P = number, C = number[][]>(input: Rows, options: { returnCov: true }): PredictionWithCov<P, C>;
  predict<P = Prediction>(input: Rows, options?: PredictOptions): P[] | PredictionWithStd<P> | PredictionWithCov<P, unknown>;
  predict<P = Prediction>(input: Rows, options?: PredictOptions): P[] | PredictionWithStd<P> | PredictionWithCov<P, unknown> {
    checkPredictOptions(options);
    const mean = this.labels(this.call('predict', input)) as unknown as P[];
    if (!options) return mean;
    const native = this.live();
    if (options?.returnStd) return { mean, std: labelsOf(native.predictStd(input), [], this.targetCount) as unknown as P[] };
    if (options?.returnCov) return { mean, cov: covarianceOf(native.predictCov(input), mean.length, this.targetCount) };
    return mean;
  }

  /** `predict` for one row. */
  predictOne<P = Prediction>(row: Row): P {
    return this.predict<P>([row])[0] as P;
  }

  /** `predict` off the JS thread; see "Async calls" above. */
  predictAsync<P = Prediction>(input: Rows): Promise<P[]>;
  predictAsync<P = number>(input: Rows, options: { returnStd: true }): Promise<PredictionWithStd<P>>;
  predictAsync<P = number, C = number[][]>(input: Rows, options: { returnCov: true }): Promise<PredictionWithCov<P, C>>;
  predictAsync<P = Prediction>(
    input: Rows,
    options?: PredictOptions,
  ): Promise<P[] | PredictionWithStd<P> | PredictionWithCov<P, unknown>>;
  async predictAsync<P = Prediction>(
    input: Rows,
    options?: PredictOptions,
  ): Promise<P[] | PredictionWithStd<P> | PredictionWithCov<P, unknown>> {
    checkPredictOptions(options);
    if (options?.returnCov) {
      // Every pair of rows: one call, never in chunks.
      return this.track(async (native) => {
        const [mean, cov] = await Promise.all([
          native.predictAsync ? native.predictAsync(input) : Promise.resolve(native.predict(input)),
          native.predictCovAsync ? native.predictCovAsync(input) : Promise.resolve(native.predictCov(input)),
        ]);
        const labels = this.labels(mean) as unknown as P[];
        return { mean: labels, cov: covarianceOf(cov, labels.length, this.targetCount) };
      });
    }
    const mean = this.runAsync('predict', input, (_, out) => this.labels(out as Float64Array)) as unknown as Promise<P[]>;
    if (!options?.returnStd) return mean;
    const std = this.runAsync('predictStd', input, (_, out) =>
      labelsOf(out as Float64Array, [], this.targetCount),
    ) as unknown as Promise<P[]>;
    const [m, sd] = await Promise.all([mean, std]);
    return { mean: m, std: sd };
  }

  // --- predict_proba ---------------------------------------------------------

  /**
   * scikit-learn's `predict_proba`: one probability per class, in the order of
   * `classes`. Row objects give one array per row; a `Float64Array` gives a
   * flat `Float64Array` of `classes.length` values per row. A classifier with
   * several outputs gives each output's probabilities one after another (in
   * the order of `outputClasses`), where scikit-learn gives a list of arrays.
   */
  predictProba(rows: ReadonlyArray<Row>): number[][];
  predictProba(matrix: Float64Array): Float64Array;
  predictProba(input: Rows): number[][] | Float64Array;
  predictProba(input: Rows): number[][] | Float64Array {
    return this.shape(input, this.call('predictProba', input), false) as number[][] | Float64Array;
  }

  /** `predictProba` for one row: one probability per class. */
  predictProbaOne(row: Row): number[] {
    return this.predictProba([row])[0] as number[];
  }

  /** `predictProba` off the JS thread; see "Async calls" above. */
  predictProbaAsync(rows: ReadonlyArray<Row>): Promise<number[][]>;
  predictProbaAsync(matrix: Float64Array): Promise<Float64Array>;
  predictProbaAsync(input: Rows): Promise<number[][] | Float64Array>;
  async predictProbaAsync(input: Rows): Promise<number[][] | Float64Array> {
    return this.runAsync('predictProba', input, (part, out) => this.shape(part, out as Float64Array, false)) as Promise<
      number[][] | Float64Array
    >;
  }

  // --- predict_log_proba -----------------------------------------------------

  /**
   * scikit-learn's `predict_log_proba`: the log of each class's probability,
   * in the order of `classes`, shaped as `predictProba`. A probability of 0
   * gives `-Infinity`, as in numpy. Offered wherever scikit-learn has it
   * (`methods` lists `predict_log_proba`); naive Bayes computes it directly,
   * so a tiny probability keeps its log rather than becoming `-Infinity`.
   */
  predictLogProba(rows: ReadonlyArray<Row>): number[][];
  predictLogProba(matrix: Float64Array): Float64Array;
  predictLogProba(input: Rows): number[][] | Float64Array;
  predictLogProba(input: Rows): number[][] | Float64Array {
    return this.shape(input, this.call('predictLogProba', input), false) as number[][] | Float64Array;
  }

  /** `predictLogProba` for one row: one log probability per class. */
  predictLogProbaOne(row: Row): number[] {
    return this.predictLogProba([row])[0] as number[];
  }

  /** `predictLogProba` off the JS thread; see "Async calls" above. */
  predictLogProbaAsync(rows: ReadonlyArray<Row>): Promise<number[][]>;
  predictLogProbaAsync(matrix: Float64Array): Promise<Float64Array>;
  predictLogProbaAsync(input: Rows): Promise<number[][] | Float64Array>;
  async predictLogProbaAsync(input: Rows): Promise<number[][] | Float64Array> {
    return this.runAsync('predictLogProba', input, (part, out) => this.shape(part, out as Float64Array, false)) as Promise<
      number[][] | Float64Array
    >;
  }

  // --- predict_joint_log_proba -----------------------------------------------

  /**
   * scikit-learn's `predict_joint_log_proba` (naive Bayes): each class's
   * joint log likelihood, log P(x, class), before it is normalized into
   * `predictLogProba`; shaped as `predictProba`. A model ending in naive
   * Bayes offers it inside a pipeline too, which scikit-learn's `Pipeline`
   * doesn't pass on.
   */
  predictJointLogProba(rows: ReadonlyArray<Row>): number[][];
  predictJointLogProba(matrix: Float64Array): Float64Array;
  predictJointLogProba(input: Rows): number[][] | Float64Array;
  predictJointLogProba(input: Rows): number[][] | Float64Array {
    return this.shape(input, this.call('predictJointLogProba', input), false) as number[][] | Float64Array;
  }

  /** `predictJointLogProba` for one row: one joint log likelihood per class. */
  predictJointLogProbaOne(row: Row): number[] {
    return this.predictJointLogProba([row])[0] as number[];
  }

  /** `predictJointLogProba` off the JS thread; see "Async calls" above. */
  predictJointLogProbaAsync(rows: ReadonlyArray<Row>): Promise<number[][]>;
  predictJointLogProbaAsync(matrix: Float64Array): Promise<Float64Array>;
  predictJointLogProbaAsync(input: Rows): Promise<number[][] | Float64Array>;
  async predictJointLogProbaAsync(input: Rows): Promise<number[][] | Float64Array> {
    return this.runAsync('predictJointLogProba', input, (part, out) =>
      this.shape(part, out as Float64Array, false),
    ) as Promise<number[][] | Float64Array>;
  }

  // --- decision_function -----------------------------------------------------

  /**
   * scikit-learn's `decision_function`. Row objects give one score per row for
   * a binary classifier and an array per row (a score per class) otherwise,
   * as scikit-learn shapes it; a `Float64Array` gives a flat `Float64Array`.
   */
  decisionFunction(rows: ReadonlyArray<Row>): DecisionValues;
  decisionFunction(matrix: Float64Array): Float64Array;
  decisionFunction(input: Rows): DecisionValues | Float64Array;
  decisionFunction(input: Rows): DecisionValues | Float64Array {
    return this.shape(input, this.call('decisionFunction', input), true);
  }

  /**
   * `decisionFunction` for one row: a score for a binary classifier (and an
   * outlier detector), an array of a score per class otherwise.
   */
  decisionFunctionOne(row: Row): number | number[] {
    return (this.decisionFunction([row]) as Array<number | number[]>)[0] as number | number[];
  }

  /** `decisionFunction` off the JS thread; see "Async calls" above. */
  decisionFunctionAsync(rows: ReadonlyArray<Row>): Promise<DecisionValues>;
  decisionFunctionAsync(matrix: Float64Array): Promise<Float64Array>;
  decisionFunctionAsync(input: Rows): Promise<DecisionValues | Float64Array>;
  async decisionFunctionAsync(input: Rows): Promise<DecisionValues | Float64Array> {
    return this.runAsync('decisionFunction', input, (part, out) => this.shape(part, out as Float64Array, true));
  }

  // --- transform -------------------------------------------------------------

  /**
   * scikit-learn's `transform`, for a pipeline of transformers, or a
   * clusterer's distance to each centre (as in scikit-learn, a pipeline that
   * ends in another estimator has none). Row objects
   * give one array per row, aligned with `featureNamesOut`; a column of
   * category strings gives strings, `null` where missing. A `Float64Array`
   * gives a flat `Float64Array`.
   */
  transform(rows: ReadonlyArray<Row>): TransformValue[][];
  transform(matrix: Float64Array): Float64Array;
  transform(input: Rows): TransformValue[][] | Float64Array;
  transform(input: Rows): TransformValue[][] | Float64Array {
    return this.transformed(input, this.call('transform', input));
  }

  /** `transform` for one row. */
  transformOne(row: Row): TransformValue[] {
    return this.transform([row])[0] as TransformValue[];
  }

  /** `transform` off the JS thread; see "Async calls" above. */
  transformAsync(rows: ReadonlyArray<Row>): Promise<TransformValue[][]>;
  transformAsync(matrix: Float64Array): Promise<Float64Array>;
  transformAsync(input: Rows): Promise<TransformValue[][] | Float64Array>;
  async transformAsync(input: Rows): Promise<TransformValue[][] | Float64Array> {
    return this.runAsync('transform', input, (part, out) => this.transformed(part, out));
  }

  // --- decision_path ---------------------------------------------------------

  /**
   * scikit-learn's `decision_path`, for a model whose final step is a
   * decision tree, a random forest or extra trees (after any preprocessing):
   * per row, one array per tree of the node ids the row visits, from the
   * root (0) to its leaf, in scikit-learn's node numbering. A single tree
   * gives one array per row too. Paths differ in length, so a
   * `Float64Array` input also gives arrays.
   */
  decisionPath(input: Rows): number[][][] {
    return pathsOf(this.call('decisionPath', input), this.rowCount(input));
  }

  /** `decisionPath` for one row: one array of node ids per tree. */
  decisionPathOne(row: Row): number[][] {
    return this.decisionPath([row])[0] as number[][];
  }

  /** `decisionPath` off the JS thread; see "Async calls" above. */
  async decisionPathAsync(input: Rows): Promise<number[][][]> {
    return this.runAsync('decisionPath', input, (part, out) => pathsOf(out as Float64Array, this.rowCount(part)));
  }

  // --- kneighbors ------------------------------------------------------------

  /**
   * scikit-learn's `kneighbors`, for `KNeighborsClassifier`,
   * `KNeighborsRegressor`, `LocalOutlierFactor` and `NearestNeighbors` (after
   * any preprocessing): per row, the `n_neighbors` nearest stored points,
   * nearest first, as their distances and their indices in the data the
   * model was fitted on. Points at the same distance come in index order.
   */
  kneighbors(input: Rows): KNeighbors {
    return neighborsOf(this.call('kneighbors', input), this.rowCount(input));
  }

  /** `kneighbors` for one row. */
  kneighborsOne(row: Row): KNeighborsRow {
    const { distances, indices } = this.kneighbors([row]);
    return { distances: distances[0] as number[], indices: indices[0] as number[] };
  }

  /** `kneighbors` off the JS thread; see "Async calls" above. */
  async kneighborsAsync(input: Rows): Promise<KNeighbors> {
    // Per row [distances, indices], so that chunks join as rows do.
    const rows = await this.runAsync('kneighbors', input, (part, out) => {
      const n = neighborsOf(out as Float64Array, this.rowCount(part));
      return n.distances.map((d, r) => [d, n.indices[r] as number[]]);
    });
    return { distances: rows.map((r) => r[0] as number[]), indices: rows.map((r) => r[1] as number[]) };
  }

  // --- radius_neighbors ------------------------------------------------------

  /**
   * scikit-learn's `radius_neighbors`, for `RadiusNeighborsClassifier`,
   * `RadiusNeighborsRegressor` and `NearestNeighbors` (after any
   * preprocessing steps): per row, every stored (training) point within the
   * model's radius, nearest first, as `radius_neighbors(X,
   * sort_results=True)` gives them. A row's lists may be empty.
   */
  radiusNeighbors(input: Rows): RadiusNeighbors {
    return radiusNeighborsOf(this.call('radiusNeighbors', input));
  }

  /** `radiusNeighbors` for one row. */
  radiusNeighborsOne(row: Row): RadiusNeighborsRow {
    const { distances, indices } = this.radiusNeighbors([row]);
    return { distances: distances[0] as number[], indices: indices[0] as number[] };
  }

  /** `radiusNeighbors` off the JS thread; see "Async calls" above. */
  async radiusNeighborsAsync(input: Rows): Promise<RadiusNeighbors> {
    // Per row [distances, indices], so that chunks join as rows do.
    const rows = await this.runAsync('radiusNeighbors', input, (_, out) => {
      const n = radiusNeighborsOf(out as Float64Array);
      return n.distances.map((d, r) => [d, n.indices[r] as number[]]);
    });
    return { distances: rows.map((r) => r[0] as number[]), indices: rows.map((r) => r[1] as number[]) };
  }

  // --- staged_predict, staged_predict_proba, staged_decision_function -------

  /**
   * scikit-learn's `staged_predict`, for gradient boosting
   * (`GradientBoosting*`, `HistGradientBoosting*`, after any preprocessing):
   * per row, `predict`'s answer after each boosting stage, first to last;
   * the last is `predict`'s. Always arrays, a `Float64Array` input too.
   */
  stagedPredict<P = Prediction>(input: Rows): P[][] {
    return this.staged(input, this.call('stagedPredict', input), 'predict') as P[][];
  }

  /** `stagedPredict` for one row: an answer per stage. */
  stagedPredictOne<P = Prediction>(row: Row): P[] {
    return this.stagedPredict<P>([row])[0] as P[];
  }

  /** `stagedPredict` off the JS thread; see "Async calls" above. */
  async stagedPredictAsync<P = Prediction>(input: Rows): Promise<P[][]> {
    return this.runAsync('stagedPredict', input, (part, out) =>
      this.staged(part, out as Float64Array, 'predict'),
    ) as Promise<P[][]>;
  }

  /**
   * scikit-learn's `staged_predict_proba` (gradient boosting classifiers):
   * per row, `predictProba`'s probabilities after each stage.
   */
  stagedPredictProba(input: Rows): number[][][] {
    return this.staged(input, this.call('stagedPredictProba', input), 'proba') as number[][][];
  }

  /** `stagedPredictProba` for one row: the probabilities per stage. */
  stagedPredictProbaOne(row: Row): number[][] {
    return this.stagedPredictProba([row])[0] as number[][];
  }

  /** `stagedPredictProba` off the JS thread; see "Async calls" above. */
  async stagedPredictProbaAsync(input: Rows): Promise<number[][][]> {
    return this.runAsync('stagedPredictProba', input, (part, out) =>
      this.staged(part, out as Float64Array, 'proba'),
    ) as Promise<number[][][]>;
  }

  /**
   * scikit-learn's `staged_decision_function` (gradient boosting
   * classifiers): per row, `decisionFunction`'s scores after each stage, a
   * number per stage for two classes and an array (a score per class)
   * otherwise.
   */
  stagedDecisionFunction(input: Rows): DecisionValues[] {
    return this.staged(input, this.call('stagedDecisionFunction', input), 'decision') as DecisionValues[];
  }

  /** `stagedDecisionFunction` for one row: the scores per stage. */
  stagedDecisionFunctionOne(row: Row): DecisionValues {
    return this.stagedDecisionFunction([row])[0] as DecisionValues;
  }

  /** `stagedDecisionFunction` off the JS thread; see "Async calls" above. */
  async stagedDecisionFunctionAsync(input: Rows): Promise<DecisionValues[]> {
    return this.runAsync('stagedDecisionFunction', input, (part, out) =>
      this.staged(part, out as Float64Array, 'decision'),
    ) as Promise<DecisionValues[]>;
  }

  // --- inverse_transform -----------------------------------------------------

  /**
   * scikit-learn's `inverse_transform`, for a pipeline of transformers that
   * all have one (`methods` lists it): rows of `transform` output back to
   * the features. Rows (arrays of `featureNamesOut.length` numbers) give row
   * objects keyed by feature name, a category feature's value as its
   * string (`null` where missing), which `predict` and `transform` take. A
   * `Float64Array` gives a flat `Float64Array`, for a model with no category
   * features.
   */
  inverseTransform(rows: ReadonlyArray<ReadonlyArray<number | null>>): Row[];
  inverseTransform(matrix: Float64Array): Float64Array;
  inverseTransform(input: InverseRows): Row[] | Float64Array;
  inverseTransform(input: InverseRows): Row[] | Float64Array {
    const native = this.live();
    const names = native.featureNames;
    const types = native.featureTypes;
    return inverseRows(input, native.inverseTransform(inverseInput(native, input, names, types)), names, types);
  }

  /** `inverseTransform` for one row of `transform` output. */
  inverseTransformOne(row: ReadonlyArray<number | null>): Row {
    return this.inverseTransform([row])[0] as Row;
  }

  /** `inverseTransform` off the JS thread; see "Async calls" above. */
  inverseTransformAsync(rows: ReadonlyArray<ReadonlyArray<number | null>>): Promise<Row[]>;
  inverseTransformAsync(matrix: Float64Array): Promise<Float64Array>;
  inverseTransformAsync(input: InverseRows): Promise<Row[] | Float64Array>;
  async inverseTransformAsync(input: InverseRows): Promise<Row[] | Float64Array> {
    return this.track(async (native) => {
      const names = native.featureNames;
      const types = native.featureTypes;
      const X = inverseInput(native, input, names, types);
      const out = await (native.inverseTransformAsync ? native.inverseTransformAsync(X) : native.inverseTransform(X));
      return inverseRows(input, out, names, types);
    });
  }

  // --- score_samples ---------------------------------------------------------

  /**
   * scikit-learn's `score_samples` (`IsolationForest`): one anomaly score per
   * row, lower for more abnormal rows. A `Float64Array` input gives a
   * `Float64Array`.
   */
  scoreSamples(rows: ReadonlyArray<Row>): number[];
  scoreSamples(matrix: Float64Array): Float64Array;
  scoreSamples(input: Rows): number[] | Float64Array;
  scoreSamples(input: Rows): number[] | Float64Array {
    const out = this.call('scoreSamples', input);
    return input instanceof Float64Array ? out : toArray(out);
  }

  /** `scoreSamples` for one row. */
  scoreSamplesOne(row: Row): number {
    return this.scoreSamples([row])[0] as number;
  }

  /** `scoreSamples` off the JS thread; see "Async calls" above. */
  scoreSamplesAsync(rows: ReadonlyArray<Row>): Promise<number[]>;
  scoreSamplesAsync(matrix: Float64Array): Promise<Float64Array>;
  scoreSamplesAsync(input: Rows): Promise<number[] | Float64Array>;
  async scoreSamplesAsync(input: Rows): Promise<number[] | Float64Array> {
    return this.runAsync('scoreSamples', input, (part, out) =>
      part instanceof Float64Array ? (out as Float64Array) : toArray(out as Float64Array),
    );
  }

  // --- mahalanobis -----------------------------------------------------------

  /**
   * scikit-learn's `mahalanobis` (the covariance estimators, such as
   * `EmpiricalCovariance` and `LedoitWolf`, and `EllipticEnvelope`): each
   * row's squared Mahalanobis distance from the fitted location. A
   * `Float64Array` input gives a `Float64Array`.
   */
  mahalanobis(rows: ReadonlyArray<Row>): number[];
  mahalanobis(matrix: Float64Array): Float64Array;
  mahalanobis(input: Rows): number[] | Float64Array;
  mahalanobis(input: Rows): number[] | Float64Array {
    const out = this.call('mahalanobis', input);
    return input instanceof Float64Array ? out : toArray(out);
  }

  /** `mahalanobis` for one row. */
  mahalanobisOne(row: Row): number {
    return this.mahalanobis([row])[0] as number;
  }

  /** `mahalanobis` off the JS thread; see "Async calls" above. */
  mahalanobisAsync(rows: ReadonlyArray<Row>): Promise<number[]>;
  mahalanobisAsync(matrix: Float64Array): Promise<Float64Array>;
  mahalanobisAsync(input: Rows): Promise<number[] | Float64Array>;
  async mahalanobisAsync(input: Rows): Promise<number[] | Float64Array> {
    return this.runAsync('mahalanobis', input, (part, out) =>
      part instanceof Float64Array ? (out as Float64Array) : toArray(out as Float64Array),
    );
  }

  // --- score -----------------------------------------------------------------

  /**
   * scikit-learn's `score(X, y, sample_weight)` (0.20): accuracy for a
   * classifier, R² for a regressor, D² for a generalized linear model,
   * -inertia for k-means, the mean log-likelihood for a Gaussian mixture,
   * the total log-density for `KernelDensity`, the log-likelihood for a
   * covariance estimator. `y` holds a label or value per row, as `predict`
   * gives them (an array per row for several outputs); leave it out where
   * scikit-learn's score takes none (a clusterer, a density model). `methods`
   * lists `score` where the model has one.
   */
  score(input: Rows, y?: ScoreTargets, options?: ScoreOptions): number {
    const native = this.live();
    return native.score(input, scoreTargets(native, y), scoreWeights(options));
  }

  /** `score` off the JS thread; see "Async calls" above. */
  async scoreAsync(input: Rows, y?: ScoreTargets, options?: ScoreOptions): Promise<number> {
    return this.track((native) => {
      const targets = scoreTargets(native, y);
      const weights = scoreWeights(options);
      return native.scoreAsync
        ? native.scoreAsync(input, targets, weights)
        : Promise.resolve(native.score(input, targets, weights));
    });
  }

  // --- apply -----------------------------------------------------------------

  /**
   * scikit-learn's `apply` (decision trees, forests, gradient boosting, and a
   * model whose last step is a `RandomTreesEmbedding`): the
   * leaf each row reaches in each tree, in scikit-learn's node numbering. Row
   * objects give one array per row; gradient boosting's stages × trees per
   * row are flattened row-major. A `Float64Array` gives a flat
   * `Float64Array`.
   */
  apply(rows: ReadonlyArray<Row>): number[][];
  apply(matrix: Float64Array): Float64Array;
  apply(input: Rows): number[][] | Float64Array;
  apply(input: Rows): number[][] | Float64Array {
    return this.shape(input, this.call('apply', input), false) as number[][] | Float64Array;
  }

  /** `apply` for one row: the leaf it reaches in each tree. */
  applyOne(row: Row): number[] {
    return this.apply([row])[0] as number[];
  }

  /** `apply` off the JS thread; see "Async calls" above. */
  applyAsync(rows: ReadonlyArray<Row>): Promise<number[][]>;
  applyAsync(matrix: Float64Array): Promise<Float64Array>;
  applyAsync(input: Rows): Promise<number[][] | Float64Array>;
  async applyAsync(input: Rows): Promise<number[][] | Float64Array> {
    return this.runAsync('apply', input, (part, out) => this.shape(part, out as Float64Array, false)) as Promise<
      number[][] | Float64Array
    >;
  }

  // --- self-test -------------------------------------------------------------

  /**
   * Runs the parity sample embedded in the model file (`export(...,
   * sample=X)`) and compares every output with scikit-learn's. Throws if the
   * file has no sample (`hasSample`).
   */
  selfTest(): SelfTestResult {
    return this.live().selfTest();
  }

  /** `selfTest` on a background thread. */
  async selfTestAsync(): Promise<SelfTestResult> {
    return this.track((native) => (native.selfTestAsync ? native.selfTestAsync() : Promise.resolve(native.selfTest())));
  }

  /**
   * Frees the model's native memory. Using the model afterwards throws; an
   * async call already running finishes normally, and the memory is freed
   * when the last one ends.
   */
  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    if (this.inFlight === 0) this.native.dispose();
  }

  // Runs an async call on the live native model, counted in inFlight so that
  // dispose() waits for it.
  private async track<T>(run: (native: NativeLearnkitModel) => Promise<T>): Promise<T> {
    const native = this.live();
    this.inFlight++;
    try {
      return await run(native);
    } finally {
      this.inFlight--;
      if (this.disposed && this.inFlight === 0 && !native.isDisposed) native.dispose();
    }
  }

  /**
   * Runs a native async method and shapes its output with `finish`. Row
   * objects can only be read on the JS thread, so a large array of them goes
   * in chunks sized from how long the previous chunk took to read, yielding
   * to the event loop before a chunk that would take reading past
   * READ_BUDGET_MS; each chunk computes while the next is read, and is
   * shaped when it arrives. The chunks' results are joined in order, and an error names its
   * row by its index in the whole array.
   */
  private runAsync<T extends ArrayLike<unknown>>(
    method: AsyncMethod,
    input: Rows,
    finish: (part: Rows, out: Float64Array | NativeTransformOutput) => T,
  ): Promise<T> {
    return this.track((native) => this.runChunks(native, method, input, finish));
  }

  private async runChunks<T extends ArrayLike<unknown>>(
    native: NativeLearnkitModel,
    method: AsyncMethod,
    input: Rows,
    finish: (part: Rows, out: Float64Array | NativeTransformOutput) => T,
  ): Promise<T> {
    const call = (part: Rows): Promise<T> => {
      const fn = native[`${method}Async`];
      const out = fn ? fn.call(native, part) : Promise.resolve(native[method](part));
      return out.then((o: Float64Array | NativeTransformOutput) => finish(part, o));
    };
    // The native call refuses anything else, as the sync methods do; a
    // single row object would otherwise make no chunks and resolve to [].
    if (input instanceof Float64Array || !Array.isArray(input) || input.length <= FIRST_CHUNK) return call(input);

    const settled: Promise<{ value?: T; error?: unknown }>[] = [];
    let size = FIRST_CHUNK;
    let msPerRow = 0; // the slowest seen
    let readingSince = now();
    for (let first = 0; first < input.length; first += size) {
      if (first > 0) {
        size = Math.min(MAX_CHUNK, Math.max(MIN_CHUNK, Math.round(CHUNK_TARGET_MS / Math.max(msPerRow, 1e-6))));
        if (now() - readingSince + size * msPerRow > READ_BUDGET_MS) {
          await nextTurn();
          readingSince = now();
        }
      }
      const started = now();
      // Through a function: Hermes doesn't give a loop's `let` a binding per
      // iteration, so a closure here would see a later chunk's offset.
      settled.push(settle(call(input.slice(first, first + size)), first));
      const rows = Math.min(size, input.length - first);
      msPerRow = Math.max(msPerRow, (now() - started) / rows);
    }
    const parts: T[] = [];
    for (const p of settled) {
      const { value, error } = await p;
      if (error !== undefined) throw error;
      parts.push(value as T);
    }
    // Row objects give arrays: concat joins them one level deep.
    return ([] as unknown[]).concat(...(parts as unknown as unknown[][])) as unknown as T;
  }

  private live(): NativeLearnkitModel {
    if (this.isDisposed) throw new LearnkitError('disposed', 'model has been disposed');
    return this.native;
  }

  // The native methods a call has used, each read once: reading one from the
  // native model makes a new function every time, and live() asks it whether
  // it is disposed, which is a call of its own. Together they were about a
  // third of a small model's call.
  private readonly methods_: { [K in NativeMethod]?: NativeLearnkitModel[K] } = {};

  // Runs a native method on `input`. A model disposed through this object
  // throws here; one disposed natively throws the same error from the call.
  private call<K extends NativeMethod>(name: K, input: Rows): ReturnType<NativeLearnkitModel[K]> {
    if (this.disposed) throw new LearnkitError('disposed', 'model has been disposed');
    const method = (this.methods_[name] ??= this.native[name]) as (this: NativeLearnkitModel, input: Rows) => unknown;
    return method.call(this.native, input) as ReturnType<NativeLearnkitModel[K]>;
  }

  // Rows of transform output; columns of category strings come back as
  // strings (null where missing).
  private transformed(input: Rows, out: Float64Array | NativeTransformOutput): TransformValue[][] | Float64Array {
    return transformRows(input, out, out instanceof Float64Array ? [] : this.stringColumns());
  }

  private cachedStringColumns: boolean[] | undefined;

  // Which transform output columns hold strings (categories or text).
  // These read the native model directly: they run after live() or within
  // an async call, which keeps it alive past dispose().
  private stringColumns(): boolean[] {
    if (this.cachedStringColumns === undefined) {
      this.cachedStringColumns = (this.native.featureTypesOut ?? []).map((t) => t !== 'number');
    }
    return this.cachedStringColumns;
  }

  private featureCount = 0;

  private rowCount(input: Rows): number {
    if (!(input instanceof Float64Array)) return input.length;
    if (this.featureCount === 0) this.featureCount = this.native.numFeatures;
    return input.length / this.featureCount;
  }

  // A classifier's native predict gives class indices.
  private labels(out: Float64Array): Prediction[] {
    if (this.cachedClasses === undefined) {
      this.cachedClasses = this.native.classes ?? [];
      this.cachedOutputClasses = this.native.outputClasses;
    }
    return labelsOf(out, this.cachedClasses, this.targetCount, this.cachedOutputClasses);
  }

  // A staged method's output, an array per row with an entry per stage.
  private staged(input: Rows, out: Float64Array, kind: 'predict' | 'proba' | 'decision'): unknown[][] {
    if (this.cachedClasses === undefined) this.cachedClasses = this.native.classes ?? [];
    const classes = this.cachedClasses;
    const rows = this.rowCount(input);
    if (kind === 'predict') return stagedOf(out, rows, 1, classes.length > 0 ? classes : null, true);
    if (kind === 'proba') return stagedOf(out, rows, classes.length, null, false);
    return stagedOf(out, rows, classes.length > 2 ? classes.length : 1, null, true);
  }

  private shape(input: Rows, out: Float64Array, flatSingle: boolean): number[][] | number[] | Float64Array {
    return shapeRows(input, out, flatSingle);
  }
}
