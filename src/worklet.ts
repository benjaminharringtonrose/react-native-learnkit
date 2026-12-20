import type { LearnkitErrorCode } from './errors';
import type {
  ClassLabel,
  DecisionValues,
  FeatureType,
  InverseRows,
  KNeighbors,
  NativeTransformOutput,
  Prediction,
  PredictOptions,
  PredictionWithCov,
  PredictionWithStd,
  Row,
  Rows,
  ScoreOptions,
  ScoreTargets,
  TransformValue,
  WorkletModel,
} from './types';

// Every function here is a worklet: react-native-worklets copies it into a
// worklet's runtime (a Reanimated gesture callback, a VisionCamera frame
// processor) along with the functions it calls, so all of them carry the
// directive and none may use anything outside this file at run time.
// LearnkitModel shapes its outputs with the same functions, so a worklet
// gets the same values as the JS thread.

/**
 * An error as the native side makes them: an `Error` with the library's
 * prefix and a `code` (`LearnkitErrorCode`). The `LearnkitError` class isn't
 * in a worklet runtime; `instanceof LearnkitError` accepts these.
 */
export function lkError(code: LearnkitErrorCode, message: string): Error {
  'worklet';
  const error = new Error('[react-native-learnkit] ' + message) as Error & { code: LearnkitErrorCode };
  error.code = code;
  return error;
}

/**
 * @internal `out[start..end)` as a JavaScript array. A loop, not
 * `Array.from`: Hermes runs `Array.from` on a typed array through the
 * iterator protocol, which took 36-94 ms of the JS thread for 100,000 values
 * on a Pixel 7.
 */
export function toArray(out: Float64Array, start: number = 0, end: number = out.length): number[] {
  'worklet';
  const result: number[] = new Array(end - start);
  for (let i = start; i < end; i++) result[i - start] = out[i] as number;
  return result;
}

/**
 * @internal Class labels for a classifier's class indices; values for a
 * regressor. With `outputClasses` (a classifier with several outputs), an
 * array of labels per row, one from each output's classes.
 */
export function labelsOf(
  out: Float64Array,
  classes: ReadonlyArray<ClassLabel>,
  targets = 1,
  outputClasses?: ReadonlyArray<ReadonlyArray<ClassLabel>>,
): Prediction[] {
  'worklet';
  if (targets > 1) {
    // Several outputs: one array of `targets` values (or labels) per row.
    const rows = out.length / targets;
    const values: Prediction[][] = new Array(rows);
    for (let r = 0; r < rows; r++) {
      if (outputClasses) {
        const row: ClassLabel[] = new Array(targets);
        for (let k = 0; k < targets; k++) {
          row[k] = (outputClasses[k] as ReadonlyArray<ClassLabel>)[out[r * targets + k] as number] as ClassLabel;
        }
        values[r] = row;
      } else {
        values[r] = toArray(out, r * targets, (r + 1) * targets);
      }
    }
    return values as unknown as Prediction[];
  }
  if (classes.length === 0) return toArray(out);
  const labels: Prediction[] = new Array(out.length);
  for (let i = 0; i < out.length; i++) labels[i] = classes[out[i] as number] as ClassLabel;
  return labels;
}

/**
 * @internal Row objects get one array per row (or one number per row when
 * `flatSingle` and each row has a single value); a Float64Array input gets
 * the native result as it is.
 */
export function shapeRows(input: Rows, out: Float64Array, flatSingle: boolean): number[][] | number[] | Float64Array {
  'worklet';
  if (input instanceof Float64Array) return out;
  const rows = input.length;
  if (rows === 0) return [];
  const width = out.length / rows;
  if (flatSingle && width === 1) return toArray(out);
  const result: number[][] = new Array(rows);
  for (let r = 0; r < rows; r++) result[r] = toArray(out, r * width, (r + 1) * width);
  return result;
}

/**
 * @internal Rows of transform output. `stringColumns[j]` says whether output
 * column j holds category strings, which come back as strings (null where
 * missing).
 */
export function transformRows(
  input: Rows,
  out: Float64Array | NativeTransformOutput,
  stringColumns: ReadonlyArray<boolean>,
): TransformValue[][] | Float64Array {
  'worklet';
  if (out instanceof Float64Array) return shapeRows(input, out, false) as number[][] | Float64Array;
  const { values, strings } = out;
  const rows = (input as ReadonlyArray<Row>).length;
  const width = stringColumns.length;
  const result: TransformValue[][] = new Array(rows);
  for (let r = 0; r < rows; r++) {
    const row: TransformValue[] = new Array(width);
    for (let j = 0; j < width; j++) {
      const v = values[r * width + j] as number;
      row[j] = stringColumns[j] ? (Number.isNaN(v) ? null : (strings[v] as string)) : v;
    }
    result[r] = row;
  }
  return result;
}

/**
 * @internal inverse_transform's input as the native method reads it: rows
 * of transform output values, in one Float64Array (null is NaN). A
 * Float64Array input can't hold the strings of category features, so that
 * is refused, as the input side refuses it.
 */
export function inverseInput(
  model: WorkletModel,
  input: InverseRows,
  names: ReadonlyArray<string>,
  types: ReadonlyArray<FeatureType>,
): Float64Array {
  'worklet';
  const methods = model.methods;
  if (methods.indexOf('inverse_transform') < 0) {
    throw lkError(
      'no_method',
      `this model has no inverse_transform (it supports: ${methods.join(', ')})`,
    );
  }
  const width = (model.featureNamesOut ?? []).length;
  if (input instanceof Float64Array) {
    for (let j = 0; j < types.length; j++) {
      if (types[j] !== 'number') {
        throw lkError(
      'bad_input',
          `this model has category features ('${names[j]}'), which a Float64Array ` +
            "can't hold; pass an array of rows",
        );
      }
    }
    return input;
  }
  if (!Array.isArray(input)) {
    throw lkError('bad_input', 'inverseTransform takes an array of rows or a Float64Array');
  }
  const rows = input.length;
  const X = new Float64Array(rows * width);
  for (let r = 0; r < rows; r++) {
    const row = input[r];
    if (!Array.isArray(row) || row.length !== width) {
      throw lkError(
      'bad_input',
        `row ${r} must be an array of ${width} numbers (transform's output columns)`,
      );
    }
    for (let j = 0; j < width; j++) {
      const v: unknown = row[j];
      if (v === null) {
        X[r * width + j] = NaN;
      } else if (typeof v === 'number') {
        X[r * width + j] = v;
      } else {
        throw lkError('bad_input', `row ${r}, column ${j} must be a number or null`);
      }
    }
  }
  return X;
}

/**
 * @internal Rows of inverse_transform output: objects keyed by feature name,
 * a category feature's value as its string (null where missing). A
 * Float64Array input gets the native result as it is.
 */
export function inverseRows(
  input: InverseRows,
  out: Float64Array | NativeTransformOutput,
  names: ReadonlyArray<string>,
  types: ReadonlyArray<FeatureType>,
): Row[] | Float64Array {
  'worklet';
  if (input instanceof Float64Array && out instanceof Float64Array) return out;
  const values = out instanceof Float64Array ? out : out.values;
  const strings = out instanceof Float64Array ? [] : out.strings;
  const width = names.length;
  const rows = width === 0 ? 0 : values.length / width;
  const result: Row[] = new Array(rows);
  for (let r = 0; r < rows; r++) {
    const row: Record<string, number | string | null> = {};
    for (let j = 0; j < width; j++) {
      const v = values[r * width + j] as number;
      row[names[j] as string] = types[j] === 'number' ? v : Number.isNaN(v) ? null : (strings[v] as string);
    }
    result[r] = row;
  }
  return result;
}

/**
 * @internal decision_path's native output as each row's paths: one array
 * per tree, the node ids from the root to the leaf. Every path starts at
 * node 0 and no other node is 0, so the -1-padded slots split at the 0s.
 */
export function pathsOf(out: Float64Array, rows: number): number[][][] {
  'worklet';
  const result: number[][][] = new Array(rows);
  const width = rows === 0 ? 0 : out.length / rows;
  for (let r = 0; r < rows; r++) {
    const trees: number[][] = [];
    let path: number[] = [];
    for (let i = r * width; i < (r + 1) * width; i++) {
      const v = out[i] as number;
      if (v === 0) {
        path = [0];
        trees.push(path);
      } else if (v > 0) {
        path.push(v);
      }
    }
    result[r] = trees;
  }
  return result;
}

/**
 * @internal radius_neighbors' native output (per row, at its own length:
 * the count, the count distances, then the count indices) as scikit-learn's
 * pair of arrays.
 */
export function radiusNeighborsOf(out: Float64Array): KNeighbors {
  'worklet';
  const distances: number[][] = [];
  const indices: number[][] = [];
  let at = 0;
  while (at < out.length) {
    const n = out[at] as number;
    const d: number[] = new Array(n);
    const i: number[] = new Array(n);
    for (let j = 0; j < n; j++) {
      d[j] = out[at + 1 + j] as number;
      i[j] = out[at + 1 + n + j] as number;
    }
    distances.push(d);
    indices.push(i);
    at += 1 + 2 * n;
  }
  return { distances, indices };
}

/**
 * @internal A staged method's native output (per row, `perStage` values
 * for each stage) as one array per row with an entry per stage: a class
 * label (`classes` given), a number (`flatSingle` with one value per
 * stage), or an array of the stage's values.
 */
export function stagedOf(
  out: Float64Array,
  rows: number,
  perStage: number,
  classes: ReadonlyArray<ClassLabel> | null,
  flatSingle: boolean,
): unknown[][] {
  'worklet';
  const width = rows === 0 ? 0 : out.length / rows;
  const stages = perStage === 0 ? 0 : width / perStage;
  const result: unknown[][] = new Array(rows);
  for (let r = 0; r < rows; r++) {
    const row: unknown[] = new Array(stages);
    for (let s = 0; s < stages; s++) {
      const at = r * width + s * perStage;
      if (classes) {
        row[s] = classes[out[at] as number];
      } else if (flatSingle && perStage === 1) {
        row[s] = out[at];
      } else {
        row[s] = toArray(out, at, at + perStage);
      }
    }
    result[r] = row;
  }
  return result;
}

/**
 * @internal kneighbors' native output (per row, the k distances, then the
 * k indices) as scikit-learn's pair of arrays.
 */
export function neighborsOf(out: Float64Array, rows: number): KNeighbors {
  'worklet';
  const width = rows === 0 ? 0 : out.length / rows;
  const k = width / 2;
  const distances: number[][] = new Array(rows);
  const indices: number[][] = new Array(rows);
  for (let r = 0; r < rows; r++) {
    const d: number[] = new Array(k);
    const i: number[] = new Array(k);
    for (let j = 0; j < k; j++) {
      d[j] = out[r * width + j] as number;
      i[j] = out[r * width + k + j] as number;
    }
    distances[r] = d;
    indices[r] = i;
  }
  return { distances, indices };
}

// Defined before the worklets that call them: the worklets Babel plugin
// turns each worklet into a const that captures the worklets it calls when
// it is defined, so a later one isn't initialized yet (a ReferenceError on
// the web, where the module runs as plugged).
/** @internal scikit-learn refuses both at once, and so does `predict`. */
export function checkPredictOptions(options: PredictOptions | undefined): void {
  'worklet';
  if (options && options.returnStd && options.returnCov) {
    throw lkError('bad_input', 'predict: at most one of returnStd and returnCov can be requested');
  }
}

/**
 * @internal `predictCov`'s rows x rows x targets values as scikit-learn's
 * array: `cov[i][j]`, or `cov[i][j][t]` for several targets.
 */
export function covarianceOf(out: Float64Array, rows: number, targets: number): number[][] | number[][][] {
  'worklet';
  const cov: (number[] | number[][])[] = new Array(rows);
  for (let i = 0; i < rows; i++) {
    if (targets === 1) {
      cov[i] = toArray(out, i * rows, (i + 1) * rows);
    } else {
      const row: number[][] = new Array(rows);
      for (let j = 0; j < rows; j++) row[j] = toArray(out, (i * rows + j) * targets, (i * rows + j + 1) * targets);
      cov[i] = row;
    }
  }
  return cov as number[][] | number[][][];
}

/**
 * `predict` inside a worklet: a class label per row for a classifier, a
 * value per row for a regressor. `model` is `LearnkitModel.worklet`.
 */
export function workletPredict<P = Prediction>(model: WorkletModel, input: Rows): P[];
export function workletPredict<P = number>(
  model: WorkletModel,
  input: Rows,
  options: { returnStd: true },
): PredictionWithStd<P>;
export function workletPredict<P = number, C = number[][]>(
  model: WorkletModel,
  input: Rows,
  options: { returnCov: true },
): PredictionWithCov<P, C>;
export function workletPredict<P = Prediction>(
  model: WorkletModel,
  input: Rows,
  options?: PredictOptions,
): P[] | PredictionWithStd<P> | PredictionWithCov<P, unknown>;
export function workletPredict<P = Prediction>(
  model: WorkletModel,
  input: Rows,
  options?: PredictOptions,
): P[] | PredictionWithStd<P> | PredictionWithCov<P, unknown> {
  'worklet';
  checkPredictOptions(options);
  const targets = model.targets ?? 1;
  const mean = labelsOf(model.predict(input), model.classes ?? [], targets, model.outputClasses) as unknown as P[];
  if (options && options.returnStd) {
    return { mean: mean, std: labelsOf(model.predictStd(input), [], targets) as unknown as P[] };
  }
  if (options && options.returnCov) return { mean: mean, cov: covarianceOf(model.predictCov(input), mean.length, targets) };
  return mean;
}

/**
 * @internal `score`'s targets as the native method reads them: `targets`
 * numbers per row, a classifier's labels as class indices (-1 for one it
 * doesn't know). undefined for none.
 */
export function scoreTargets(model: WorkletModel, y: ScoreTargets | undefined | null): Float64Array | undefined {
  'worklet';
  if (y === undefined || y === null) return undefined;
  if (y instanceof Float64Array) return y;
  if (!Array.isArray(y)) {
    throw lkError('bad_input', 'score takes y as an array (a label or value per row) or a Float64Array');
  }
  const targets = model.targets ?? 1;
  const classifier = model.task === 'classification';
  const out = new Float64Array(y.length * targets);
  for (let r = 0; r < y.length; r++) {
    // An array per row (`targets` values), or for one output a value per
    // row (an array of one too, as a one-output MultiOutputClassifier's
    // predict gives it).
    const row = y[r];
    const isArray = Array.isArray(row);
    if (isArray ? (row as ReadonlyArray<ClassLabel>).length !== targets : targets > 1) {
      throw lkError('bad_input', `y[${r}] must be an array of ${targets} values, one per output`);
    }
    for (let k = 0; k < targets; k++) {
      const v = isArray ? (row as ReadonlyArray<ClassLabel>)[k] : (row as ClassLabel);
      if (classifier) {
        const classes = (model.outputClasses ? model.outputClasses[k] : model.classes) ?? [];
        out[r * targets + k] = classes.indexOf(v as ClassLabel);
      } else if (typeof v === 'number') {
        out[r * targets + k] = v;
      } else {
        throw lkError('bad_input', `y[${r}] must hold numbers`);
      }
    }
  }
  return out;
}

/** @internal `score`'s sample weights as the native method reads them. */
export function scoreWeights(options: ScoreOptions | undefined): Float64Array | undefined {
  'worklet';
  const w = options ? options.sampleWeight : undefined;
  if (w === undefined || w === null) return undefined;
  if (w instanceof Float64Array) return w;
  if (!Array.isArray(w)) {
    throw lkError('bad_input', 'sampleWeight must be an array of numbers or a Float64Array');
  }
  const out = new Float64Array(w.length);
  for (let i = 0; i < w.length; i++) {
    if (typeof w[i] !== 'number') throw lkError('bad_input', `sampleWeight[${i}] must be a number`);
    out[i] = w[i] as number;
  }
  return out;
}

/**
 * `score` inside a worklet: scikit-learn's `score(X, y, sample_weight)`.
 * `model` is `LearnkitModel.worklet`.
 */
export function workletScore(model: WorkletModel, input: Rows, y?: ScoreTargets, options?: ScoreOptions): number {
  'worklet';
  return model.score(input, scoreTargets(model, y), scoreWeights(options));
}

/**
 * `mahalanobis` inside a worklet: the squared Mahalanobis distance of each
 * row (the covariance estimators, `EllipticEnvelope`).
 */
export function workletMahalanobis(model: WorkletModel, rows: ReadonlyArray<Row>): number[];
export function workletMahalanobis(model: WorkletModel, matrix: Float64Array): Float64Array;
export function workletMahalanobis(model: WorkletModel, input: Rows): number[] | Float64Array;
export function workletMahalanobis(model: WorkletModel, input: Rows): number[] | Float64Array {
  'worklet';
  const out = model.mahalanobis(input);
  return input instanceof Float64Array ? out : toArray(out);
}

/**
 * `predictProba` inside a worklet: one array per row object (one
 * probability per class, in the order of `classes`), or a flat
 * `Float64Array` for a `Float64Array` input.
 */
export function workletPredictProba(model: WorkletModel, rows: ReadonlyArray<Row>): number[][];
export function workletPredictProba(model: WorkletModel, matrix: Float64Array): Float64Array;
export function workletPredictProba(model: WorkletModel, input: Rows): number[][] | Float64Array;
export function workletPredictProba(model: WorkletModel, input: Rows): number[][] | Float64Array {
  'worklet';
  return shapeRows(input, model.predictProba(input), false) as number[][] | Float64Array;
}

/** `predictLogProba` inside a worklet, shaped as `LearnkitModel.predictLogProba`. */
export function workletPredictLogProba(model: WorkletModel, rows: ReadonlyArray<Row>): number[][];
export function workletPredictLogProba(model: WorkletModel, matrix: Float64Array): Float64Array;
export function workletPredictLogProba(model: WorkletModel, input: Rows): number[][] | Float64Array;
export function workletPredictLogProba(model: WorkletModel, input: Rows): number[][] | Float64Array {
  'worklet';
  return shapeRows(input, model.predictLogProba(input), false) as number[][] | Float64Array;
}

/** `predictJointLogProba` inside a worklet, shaped as `LearnkitModel.predictJointLogProba`. */
export function workletPredictJointLogProba(model: WorkletModel, rows: ReadonlyArray<Row>): number[][];
export function workletPredictJointLogProba(model: WorkletModel, matrix: Float64Array): Float64Array;
export function workletPredictJointLogProba(model: WorkletModel, input: Rows): number[][] | Float64Array;
export function workletPredictJointLogProba(model: WorkletModel, input: Rows): number[][] | Float64Array {
  'worklet';
  return shapeRows(input, model.predictJointLogProba(input), false) as number[][] | Float64Array;
}

/** `decisionFunction` inside a worklet, shaped as `LearnkitModel.decisionFunction`. */
export function workletDecisionFunction(model: WorkletModel, rows: ReadonlyArray<Row>): DecisionValues;
export function workletDecisionFunction(model: WorkletModel, matrix: Float64Array): Float64Array;
export function workletDecisionFunction(model: WorkletModel, input: Rows): DecisionValues | Float64Array;
export function workletDecisionFunction(model: WorkletModel, input: Rows): DecisionValues | Float64Array {
  'worklet';
  return shapeRows(input, model.decisionFunction(input), true);
}

/** `transform` inside a worklet, shaped as `LearnkitModel.transform`. */
export function workletTransform(model: WorkletModel, rows: ReadonlyArray<Row>): TransformValue[][];
export function workletTransform(model: WorkletModel, matrix: Float64Array): Float64Array;
export function workletTransform(model: WorkletModel, input: Rows): TransformValue[][] | Float64Array;
export function workletTransform(model: WorkletModel, input: Rows): TransformValue[][] | Float64Array {
  'worklet';
  const out = model.transform(input);
  if (out instanceof Float64Array) return transformRows(input, out, []);
  const types = model.featureTypesOut ?? [];
  const stringColumns: boolean[] = new Array(types.length);
  for (let j = 0; j < types.length; j++) stringColumns[j] = types[j] !== 'number';
  return transformRows(input, out, stringColumns);
}

/** `inverseTransform` inside a worklet, shaped as `LearnkitModel.inverseTransform`. */
export function workletInverseTransform(
  model: WorkletModel,
  rows: ReadonlyArray<ReadonlyArray<number | null>>,
): Row[];
export function workletInverseTransform(model: WorkletModel, matrix: Float64Array): Float64Array;
export function workletInverseTransform(model: WorkletModel, input: InverseRows): Row[] | Float64Array;
export function workletInverseTransform(model: WorkletModel, input: InverseRows): Row[] | Float64Array {
  'worklet';
  const names = model.featureNames;
  const types = model.featureTypes;
  return inverseRows(input, model.inverseTransform(inverseInput(model, input, names, types)), names, types);
}

/** `decisionPath` inside a worklet, shaped as `LearnkitModel.decisionPath`. */
export function workletDecisionPath(model: WorkletModel, input: Rows): number[][][] {
  'worklet';
  const rows = input instanceof Float64Array ? input.length / model.numFeatures : input.length;
  return pathsOf(model.decisionPath(input), rows);
}

/** `radiusNeighbors` inside a worklet, shaped as `LearnkitModel.radiusNeighbors`. */
export function workletRadiusNeighbors(model: WorkletModel, input: Rows): KNeighbors {
  'worklet';
  return radiusNeighborsOf(model.radiusNeighbors(input));
}

/** `stagedPredict` inside a worklet, shaped as `LearnkitModel.stagedPredict`. */
export function workletStagedPredict<P = Prediction>(model: WorkletModel, input: Rows): P[][] {
  'worklet';
  const rows = input instanceof Float64Array ? input.length / model.numFeatures : input.length;
  // Read once: the model builds the array on each read.
  const labels = model.classes;
  const classes = labels && labels.length > 0 ? labels : null;
  return stagedOf(model.stagedPredict(input), rows, 1, classes, true) as P[][];
}

/** `stagedPredictProba` inside a worklet, shaped as `LearnkitModel.stagedPredictProba`. */
export function workletStagedPredictProba(model: WorkletModel, input: Rows): number[][][] {
  'worklet';
  const rows = input instanceof Float64Array ? input.length / model.numFeatures : input.length;
  const n = (model.classes ?? []).length;
  return stagedOf(model.stagedPredictProba(input), rows, n, null, false) as number[][][];
}

/** `stagedDecisionFunction` inside a worklet, shaped as `LearnkitModel.stagedDecisionFunction`. */
export function workletStagedDecisionFunction(model: WorkletModel, input: Rows): DecisionValues[] {
  'worklet';
  const rows = input instanceof Float64Array ? input.length / model.numFeatures : input.length;
  const n = (model.classes ?? []).length;
  return stagedOf(model.stagedDecisionFunction(input), rows, n > 2 ? n : 1, null, true) as DecisionValues[];
}

/** `kneighbors` inside a worklet, shaped as `LearnkitModel.kneighbors`. */
export function workletKneighbors(model: WorkletModel, input: Rows): KNeighbors {
  'worklet';
  const rows = input instanceof Float64Array ? input.length / model.numFeatures : input.length;
  return neighborsOf(model.kneighbors(input), rows);
}

/**
 * @deprecated Renamed `workletKneighbors`, after the method (`kneighbors`),
 * as every other worklet function is named. Removed in 1.0.
 */
export function workletKNeighbors(model: WorkletModel, input: Rows): KNeighbors {
  'worklet';
  return workletKneighbors(model, input);
}

/** `scoreSamples` inside a worklet: one score per row. */
export function workletScoreSamples(model: WorkletModel, rows: ReadonlyArray<Row>): number[];
export function workletScoreSamples(model: WorkletModel, matrix: Float64Array): Float64Array;
export function workletScoreSamples(model: WorkletModel, input: Rows): number[] | Float64Array;
export function workletScoreSamples(model: WorkletModel, input: Rows): number[] | Float64Array {
  'worklet';
  const out = model.scoreSamples(input);
  return input instanceof Float64Array ? out : toArray(out);
}

/** `apply` inside a worklet: the leaf each row reaches in each tree. */
export function workletApply(model: WorkletModel, rows: ReadonlyArray<Row>): number[][];
export function workletApply(model: WorkletModel, matrix: Float64Array): Float64Array;
export function workletApply(model: WorkletModel, input: Rows): number[][] | Float64Array;
export function workletApply(model: WorkletModel, input: Rows): number[][] | Float64Array {
  'worklet';
  return shapeRows(input, model.apply(input), false) as number[][] | Float64Array;
}
