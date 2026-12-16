import type {
  ClassLabel,
  DecisionValues,
  FeatureType,
  NativeLearnkitModel,
  NativeTransformOutput,
  Prediction,
  Row,
  Rows,
  SelfTestResult,
  SklearnMethod,
  Task,
  TransformValue,
} from './types';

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
export class LearnkitModel {
  private readonly native: NativeLearnkitModel;
  private cachedClasses: ClassLabel[] | undefined;

  /** @internal Use `loadModel` or `loadModelAsync`. */
  constructor(native: NativeLearnkitModel) {
    this.native = native;
  }

  /** What the model predicts. */
  get task(): Task {
    return this.live().task;
  }

  /** `classes_` of a classifier, in the order of `predictProba` columns. */
  get classes(): ClassLabel[] | undefined {
    return this.live().classes;
  }

  /** Input column names (`feature_names_in_`), in order. */
  get featureNames(): string[] {
    return this.live().featureNames;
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
   * Names of the `transform` output columns (scikit-learn's
   * `get_feature_names_out()`), for a pipeline of transformers only.
   */
  get featureNamesOut(): string[] | undefined {
    return this.live().featureNamesOut;
  }

  /**
   * Type of each `transform` output column, aligned with `featureNamesOut`:
   * `'category'` for a column of category strings.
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

  get isDisposed(): boolean {
    return this.native.isDisposed;
  }

  // --- predict ---------------------------------------------------------------

  /**
   * scikit-learn's `predict`: a class label per row for a classifier, a value
   * per row for a regressor.
   */
  predict(input: Rows): Prediction[] {
    return this.labels(this.live().predict(input));
  }

  /** `predict` for one row. */
  predictOne(row: Row): Prediction {
    return this.predict([row])[0] as Prediction;
  }

  /** `predict` on a background thread. The input is copied first. */
  async predictAsync(input: Rows): Promise<Prediction[]> {
    const native = this.live();
    return this.labels(native.predictAsync ? await native.predictAsync(input) : native.predict(input));
  }

  // --- predict_proba ---------------------------------------------------------

  /**
   * scikit-learn's `predict_proba`: one probability per class, in the order of
   * `classes`. Row objects give one array per row; a `Float64Array` gives a
   * flat `Float64Array` of `classes.length` values per row.
   */
  predictProba(rows: ReadonlyArray<Row>): number[][];
  predictProba(matrix: Float64Array): Float64Array;
  predictProba(input: Rows): number[][] | Float64Array;
  predictProba(input: Rows): number[][] | Float64Array {
    return this.shape(input, this.live().predictProba(input), false) as number[][] | Float64Array;
  }

  /** `predictProba` for one row: one probability per class. */
  predictProbaOne(row: Row): number[] {
    return this.predictProba([row])[0] as number[];
  }

  /** `predictProba` on a background thread. The input is copied first. */
  predictProbaAsync(rows: ReadonlyArray<Row>): Promise<number[][]>;
  predictProbaAsync(matrix: Float64Array): Promise<Float64Array>;
  predictProbaAsync(input: Rows): Promise<number[][] | Float64Array>;
  async predictProbaAsync(input: Rows): Promise<number[][] | Float64Array> {
    const native = this.live();
    const out = native.predictProbaAsync ? await native.predictProbaAsync(input) : native.predictProba(input);
    return this.shape(input, out, false) as number[][] | Float64Array;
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
    return this.shape(input, this.live().decisionFunction(input), true);
  }

  /** `decisionFunction` on a background thread. The input is copied first. */
  decisionFunctionAsync(rows: ReadonlyArray<Row>): Promise<DecisionValues>;
  decisionFunctionAsync(matrix: Float64Array): Promise<Float64Array>;
  decisionFunctionAsync(input: Rows): Promise<DecisionValues | Float64Array>;
  async decisionFunctionAsync(input: Rows): Promise<DecisionValues | Float64Array> {
    const native = this.live();
    const out = native.decisionFunctionAsync
      ? await native.decisionFunctionAsync(input)
      : native.decisionFunction(input);
    return this.shape(input, out, true);
  }

  // --- transform -------------------------------------------------------------

  /**
   * scikit-learn's `transform`, for a pipeline of transformers (as in
   * scikit-learn, a pipeline that ends in an estimator has none). Row objects
   * give one array per row, aligned with `featureNamesOut`; a column of
   * category strings gives strings, `null` where missing. A `Float64Array`
   * gives a flat `Float64Array`.
   */
  transform(rows: ReadonlyArray<Row>): TransformValue[][];
  transform(matrix: Float64Array): Float64Array;
  transform(input: Rows): TransformValue[][] | Float64Array;
  transform(input: Rows): TransformValue[][] | Float64Array {
    return this.transformed(input, this.live().transform(input));
  }

  /** `transform` for one row. */
  transformOne(row: Row): TransformValue[] {
    return this.transform([row])[0] as TransformValue[];
  }

  /** `transform` on a background thread. The input is copied first. */
  transformAsync(rows: ReadonlyArray<Row>): Promise<TransformValue[][]>;
  transformAsync(matrix: Float64Array): Promise<Float64Array>;
  transformAsync(input: Rows): Promise<TransformValue[][] | Float64Array>;
  async transformAsync(input: Rows): Promise<TransformValue[][] | Float64Array> {
    const native = this.live();
    return this.transformed(input, native.transformAsync ? await native.transformAsync(input) : native.transform(input));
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
    const out = this.live().scoreSamples(input);
    return input instanceof Float64Array ? out : Array.from(out);
  }

  /** `scoreSamples` on a background thread. The input is copied first. */
  scoreSamplesAsync(rows: ReadonlyArray<Row>): Promise<number[]>;
  scoreSamplesAsync(matrix: Float64Array): Promise<Float64Array>;
  scoreSamplesAsync(input: Rows): Promise<number[] | Float64Array>;
  async scoreSamplesAsync(input: Rows): Promise<number[] | Float64Array> {
    const native = this.live();
    const out = native.scoreSamplesAsync ? await native.scoreSamplesAsync(input) : native.scoreSamples(input);
    return input instanceof Float64Array ? out : Array.from(out);
  }

  // --- apply -----------------------------------------------------------------

  /**
   * scikit-learn's `apply` (decision trees, forests, gradient boosting): the
   * leaf each row reaches in each tree, in scikit-learn's node numbering. Row
   * objects give one array per row; gradient boosting's stages × trees per
   * row are flattened row-major. A `Float64Array` gives a flat
   * `Float64Array`.
   */
  apply(rows: ReadonlyArray<Row>): number[][];
  apply(matrix: Float64Array): Float64Array;
  apply(input: Rows): number[][] | Float64Array;
  apply(input: Rows): number[][] | Float64Array {
    return this.shape(input, this.live().apply(input), false) as number[][] | Float64Array;
  }

  /** `apply` on a background thread. The input is copied first. */
  applyAsync(rows: ReadonlyArray<Row>): Promise<number[][]>;
  applyAsync(matrix: Float64Array): Promise<Float64Array>;
  applyAsync(input: Rows): Promise<number[][] | Float64Array>;
  async applyAsync(input: Rows): Promise<number[][] | Float64Array> {
    const native = this.live();
    const out = native.applyAsync ? await native.applyAsync(input) : native.apply(input);
    return this.shape(input, out, false) as number[][] | Float64Array;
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
    const native = this.live();
    return native.selfTestAsync ? native.selfTestAsync() : native.selfTest();
  }

  /** Frees the model's native memory. Using the model afterwards throws. */
  dispose(): void {
    this.native.dispose();
  }

  private live(): NativeLearnkitModel {
    if (this.native.isDisposed) throw new Error('[react-native-learnkit] model has been disposed');
    return this.native;
  }

  // Rows of transform output; columns of category strings come back as
  // strings (null where missing).
  private transformed(input: Rows, out: Float64Array | NativeTransformOutput): TransformValue[][] | Float64Array {
    if (out instanceof Float64Array) return this.shape(input, out, false) as number[][] | Float64Array;
    const kinds = this.stringColumns();
    const { values, strings } = out;
    const rows = (input as ReadonlyArray<Row>).length;
    const width = kinds.length;
    const result: TransformValue[][] = new Array(rows);
    for (let r = 0; r < rows; r++) {
      const row: TransformValue[] = new Array(width);
      for (let j = 0; j < width; j++) {
        const v = values[r * width + j] as number;
        row[j] = kinds[j] ? (Number.isNaN(v) ? null : (strings[v] as string)) : v;
      }
      result[r] = row;
    }
    return result;
  }

  private cachedStringColumns: boolean[] | undefined;

  // Which transform output columns hold category strings.
  private stringColumns(): boolean[] {
    if (this.cachedStringColumns === undefined) {
      this.cachedStringColumns = (this.live().featureTypesOut ?? []).map((t) => t === 'category');
    }
    return this.cachedStringColumns;
  }

  // A classifier's native predict gives class indices.
  private labels(out: Float64Array): Prediction[] {
    if (this.cachedClasses === undefined) this.cachedClasses = this.native.classes ?? [];
    const classes = this.cachedClasses;
    if (classes.length === 0) return Array.from(out);
    return Array.from(out, (i) => classes[i] as ClassLabel);
  }

  // Row objects get one array per row (or one number per row when
  // `flatSingle` and each row has a single value); a Float64Array input gets
  // the native result as it is.
  private shape(input: Rows, out: Float64Array, flatSingle: boolean): number[][] | number[] | Float64Array {
    if (input instanceof Float64Array) return out;
    const rows = input.length;
    if (rows === 0) return [];
    const width = out.length / rows;
    if (flatSingle && width === 1) return Array.from(out);
    const result: number[][] = new Array(rows);
    for (let r = 0; r < rows; r++) result[r] = Array.from(out.subarray(r * width, (r + 1) * width));
    return result;
  }
}
