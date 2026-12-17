import type {
  ClassLabel,
  DecisionValues,
  NativeTransformOutput,
  Prediction,
  Row,
  Rows,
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

/** @internal Class labels for a classifier's class indices; values for a regressor. */
export function labelsOf(out: Float64Array, classes: ReadonlyArray<ClassLabel>, targets = 1): Prediction[] {
  'worklet';
  if (targets > 1) {
    // Multi-output regression: one array of `targets` values per row.
    const rows = out.length / targets;
    const values: number[][] = new Array(rows);
    for (let r = 0; r < rows; r++) values[r] = toArray(out, r * targets, (r + 1) * targets);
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
 * `predict` inside a worklet: a class label per row for a classifier, a
 * value per row for a regressor. `model` is `LearnkitModel.worklet`.
 */
export function workletPredict<P = Prediction>(model: WorkletModel, input: Rows): P[] {
  'worklet';
  return labelsOf(model.predict(input), model.classes ?? [], model.targets ?? 1) as unknown as P[];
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
