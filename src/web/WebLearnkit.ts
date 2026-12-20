/// <reference lib="dom" />
// The web's NativeLearnkit: the C++ core built as WebAssembly
// (scripts/build-wasm.sh, wasm/LearnkitWasm.cpp) behind the same objects
// the JSI bindings install on iOS and Android, so LearnkitModel, the hooks
// and the output shaping run unchanged. Input is read here with the checks
// and messages of readInput() in cpp/LearnkitJsi.cpp; keep the two in step.
//
// A model is loaded on the page for sync calls and in the Web Worker
// (worker.ts) for async ones, each when first needed: an app that only uses
// loadModelAsync (or the hooks) and the *Async methods never parses or
// computes on the page. The model's bytes are kept for that.
import { LearnkitError, type LearnkitErrorCode } from '../errors';
import { coreInstantiate, coreLoad, coreRun, coreScore, coreSelfTest } from './core';
import createLearnkitWasm, { type LearnkitWasm } from './learnkit-wasm';
import binary from './learnkit-wasm-binary';
import { startWorker, type WorkerClient } from './worker';
import type {
  FeatureType,
  ModelInfo,
  NativeLearnkit,
  NativeLearnkitModel,
  NativeTransformOutput,
  Rows,
  SelfTestResult,
} from '../types';


let wasm: LearnkitWasm | undefined;
let compiled: WebAssembly.Module | undefined;
let loading: Promise<void> | undefined;

/** Compiles and instantiates the WebAssembly module, once. */
export function webReady(): Promise<void> {
  if (!loading) {
    loading = (async () => {
      // One character per byte (scripts/wasm-sources.mjs).
      const bytes = new Uint8Array(binary.length);
      for (let i = 0; i < binary.length; i++) bytes[i] = binary.charCodeAt(i);
      compiled = await WebAssembly.compile(bytes);
      wasm = await coreInstantiate(createLearnkitWasm, compiled);
    })();
  }
  return loading;
}

// The worker, started by the first async call: undefined where none can be
// made or it has failed (the calls then run on the page).
let worker: Promise<WorkerClient | undefined> | null = null;
function workerClient(): Promise<WorkerClient | undefined> {
  if (worker === null) {
    worker = compiled
      ? startWorker(compiled, () => {
          worker = Promise.resolve(undefined);
        })
      : Promise.resolve(undefined);
  }
  return worker;
}

// Most errors made here are about an argument, as in LearnkitJsi.cpp.
function fail(message: string, code: LearnkitErrorCode = 'bad_input'): never {
  throw new LearnkitError(code, message);
}

// A core error (thrown without the prefix) with the prefix, and its code.
function prefixed(e: unknown): Error {
  const message = e instanceof Error ? e.message : String(e);
  const code = (e as { code?: LearnkitErrorCode } | null)?.code ?? 'internal';
  return new LearnkitError(code, message);
}

function module(): LearnkitWasm {
  if (!wasm) {
    void webReady();
    fail(
      'the WebAssembly runtime is still loading: await ready() before a sync call, or use loadModelAsync or useModel',
      'not_ready',
    );
  }
  return wasm;
}

const encoder = new TextEncoder();

function bytesOf(source: string | ArrayBuffer): Uint8Array {
  if (typeof source === 'string') return encoder.encode(source);
  if (source instanceof ArrayBuffer) return new Uint8Array(source);
  return fail('model source must be a string or an ArrayBuffer');
}

// '' stands for no hash in the module's interface, so an empty string is
// refused here, not taken as none: a server that sent no hash mustn't turn
// the check off.
function sha256Arg(sha256: unknown, name: string): string {
  if (sha256 === undefined || sha256 === null) return '';
  if (typeof sha256 !== 'string') fail(`${name}() takes the expected SHA-256 as a string`);
  if (sha256 === '') fail("the expected SHA-256 must be 64 hex digits, not ''");
  return sha256;
}

function rangeArg(range: unknown, name: string): [number, number] | undefined {
  if (range === undefined || range === null) return undefined;
  const what = `${name}() takes iterationRange as [begin, end]`;
  if (!Array.isArray(range) || range.length !== 2) fail(what);
  const [begin, end] = range as unknown[];
  if (typeof begin !== 'number' || typeof end !== 'number') fail(what);
  return [begin, end];
}

// The methods, numbered as lk_width and lk_run number them.
const METHODS = [
  'predict',
  'predictProba',
  'decisionFunction',
  'transform',
  'scoreSamples',
  'apply',
  'predictLogProba',
  'inverseTransform',
  'decisionPath',
  'kneighbors',
  'radiusNeighbors',
  'stagedPredict',
  'stagedPredictProba',
  'stagedDecisionFunction',
  'predictJointLogProba',
  'predictStd',
  'predictCov',
  'mahalanobis',
] as const;
type MethodName = (typeof METHODS)[number];

interface Info {
  schemaVersion: number;
  exporterVersion: string;
  sklearnVersion: string;
  task: NativeLearnkitModel['task'];
  hasSample: boolean;
  metadata?: unknown;
  targets: number;
  methods: NativeLearnkitModel['methods'];
  featureNames: string[];
  featureTypes: FeatureType[];
  featureCategories: Record<string, string[]>;
  optionalFeatures: string[];
  featureNamesOut?: string[];
  featureTypesOut?: FeatureType[];
  steps: string[];
  classes?: NativeLearnkitModel['classes'];
  outputClasses?: NativeLearnkitModel['outputClasses'];
  outputNames?: NativeLearnkitModel['outputNames'];
}

// Rows as the core takes them: a matrix in feature order, with each category
// or text cell an index into `strings`.
interface Input {
  X: Float64Array;
  rows: number;
  strings: string[];
}

function kindOf(v: unknown): string {
  if (typeof v === 'string') return 'a string';
  if (typeof v === 'number') return 'a number';
  if (typeof v === 'boolean') return 'a boolean';
  return 'an object';
}

// A hashed feature's value as JSON, as writeHashed() in cpp/LearnkitJsi.cpp
// writes it (hashedJson() in cpp/Model.h): NaN is null, infinities 1e999 and
// -1e999, every other number one that reads back exactly.
const MAX_HASHED_DEPTH = 8;

function hashedJson(v: unknown, depth: number, r: number, name: string): string {
  if (depth > MAX_HASHED_DEPTH) fail(`row ${r}: '${name}' is nested too deeply`);
  if (v === null) return 'null';
  if (typeof v === 'boolean') return v ? 'true' : 'false';
  if (typeof v === 'number') {
    if (Number.isNaN(v)) return 'null';
    if (!Number.isFinite(v)) return v > 0 ? '1e999' : '-1e999';
    return String(v);
  }
  if (typeof v === 'string') return JSON.stringify(v);
  if (typeof v === 'function') fail(`row ${r}: '${name}' holds a function`);
  if (Array.isArray(v)) return `[${v.map((x) => hashedJson(x, depth + 1, r, name)).join(',')}]`;
  if (typeof v === 'object') {
    const parts: string[] = [];
    for (const key in v as Record<string, unknown>) {
      parts.push(`${JSON.stringify(key)}:${hashedJson((v as Record<string, unknown>)[key], depth + 1, r, name)}`);
    }
    return `{${parts.join(',')}}`;
  }
  return fail(`row ${r}: '${name}' holds undefined, which isn't a feature's value`);
}

function readInput(info: Info, input: unknown, method: MethodName): Input {
  if (method === 'inverseTransform') {
    // Transform's output columns, as numbers.
    const width = (info.featureNamesOut ?? []).length;
    const what = `inverse_transform takes a Float64Array of rows * ${width} values (transform's output columns)`;
    if (!(input instanceof Float64Array)) fail(what);
    if (input.length % width !== 0) {
      fail(`Float64Array length ${input.length} is not a multiple of the model's ${width} transform output columns`);
    }
    return { X: input, rows: input.length / width, strings: [] };
  }
  const nf = info.featureNames.length;
  if (Array.isArray(input)) {
    const rows = input.length;
    const X = new Float64Array(rows * nf);
    const strings: string[] = [];
    const index = new Map<string, number>();
    const optional = new Set(info.optionalFeatures);
    const intern = (text: string): number => {
      let i = index.get(text);
      if (i === undefined) {
        i = strings.length;
        strings.push(text);
        index.set(text, i);
      }
      return i;
    };
    for (let r = 0; r < rows; r++) {
      const row: unknown = input[r];
      if (row === null || typeof row !== 'object' || Array.isArray(row)) {
        fail(`row ${r} must be an object keyed by feature name`);
      }
      for (let j = 0; j < nf; j++) {
        const name = info.featureNames[j] as string;
        const type = info.featureTypes[j];
        const number = type === 'number';
        const v = (row as Record<string, unknown>)[name];
        let cell = NaN;
        if (v === null) {
          // missing
        } else if (number && typeof v === 'number') {
          cell = v;
        } else if (number && typeof v === 'boolean') {
          cell = v ? 1 : 0; // as numpy reads a boolean (0.22)
        } else if (type === 'hashed' && (typeof v === 'object' || typeof v === 'function')) {
          cell = intern(hashedJson(v, 0, r, name));
        } else if (!number && type !== 'hashed' && typeof v === 'string') {
          cell = intern(v);
        } else if (v === undefined && optional.has(name)) {
          cell = number ? 0 : -1; // left out: 0, or a string the model doesn't know (absentValue in Model.h)
        } else if (v === undefined) {
          fail(`row ${r} has no '${name}' (use null for a missing value)`);
        } else {
          const want = number ? 'a number' : type === 'hashed' ? 'an object or an array' : 'a string';
          fail(`row ${r}: '${name}' must be ${want} or null (got ${kindOf(v)})`);
        }
        X[r * nf + j] = cell;
      }
    }
    return { X, rows, strings };
  }
  if (input instanceof Float64Array) {
    for (let j = 0; j < nf; j++) {
      const type = info.featureTypes[j];
      if (type !== 'number') {
        fail(
          `this model has ${type} features ('${info.featureNames[j]}'), ` +
            "which a Float64Array can't hold; pass an array of row objects",
        );
      }
    }
    if (input.length % nf !== 0) {
      fail(`Float64Array length ${input.length} is not a multiple of the model's ${nf} features`);
    }
    return { X: input, rows: input.length / nf, strings: [] };
  }
  if (input instanceof Float32Array) {
    fail('use a Float64Array: scikit-learn computes in the precision of its input, so float32 rows would not match it');
  }
  return fail('input must be an array of row objects or a Float64Array');
}

// The methods' scikit-learn names, for the message when a model lacks one
// (as the core words it).
const SKLEARN_NAMES = [
  'predict',
  'predict_proba',
  'decision_function',
  'transform',
  'score_samples',
  'apply',
  'predict_log_proba',
  'inverse_transform',
  'decision_path',
  'kneighbors',
  'radius_neighbors',
  'staged_predict',
  'staged_predict_proba',
  'staged_decision_function',
  'predict_joint_log_proba',
  'predict_std',
  'predict_cov',
  'mahalanobis',
];

// What a model holds in the module, on the page and in the worker. A model
// that is collected frees both, as the JSI host object frees its model.
interface Handles {
  main: number; // 0 until a sync call needs it
  key: number; // the model's number in the worker; 0 until an async call
}

// (FinalizationRegistry is ES2021; the package's lib is ES2020.)
interface Registry {
  register(target: object, held: Handles, token: object): void;
  unregister(token: object): void;
}
const Finalizers = (globalThis as { FinalizationRegistry?: new (free: (held: Handles) => void) => Registry })
  .FinalizationRegistry;
const registry = Finalizers ? new Finalizers(freeHandles) : undefined;

function freeHandles(h: Handles): void {
  if (h.main) wasm?._lk_free(h.main);
  if (h.key && worker) void worker.then((client) => client?.send({ type: 'free', key: h.key }));
  h.main = 0;
  h.key = 0;
}

let nextKey = 1;

class WebModel {
  private readonly handles: Handles;
  private disposed = false;
  private workerLoad: Promise<void> | undefined;

  constructor(
    private readonly bytes: Uint8Array,
    private readonly sha256: string,
    private readonly range: [number, number] | null,
    private readonly info: Info,
    handles: Handles,
  ) {
    this.handles = handles;
    registry?.register(this, handles, this);
  }

  get isDisposed(): boolean {
    return this.disposed;
  }
  get schemaVersion(): number {
    return this.info.schemaVersion;
  }
  get exporterVersion(): string {
    return this.info.exporterVersion;
  }
  get sklearnVersion(): string {
    return this.info.sklearnVersion;
  }
  get task(): Info['task'] {
    return this.info.task;
  }
  get hasSample(): boolean {
    return this.info.hasSample;
  }
  get metadata(): NativeLearnkitModel['metadata'] {
    // A new copy on each read, as the JSI property gives.
    return this.info.metadata === undefined
      ? undefined
      : (JSON.parse(JSON.stringify(this.info.metadata)) as NativeLearnkitModel['metadata']);
  }
  get targets(): number {
    return this.info.targets;
  }
  get methods(): Info['methods'] {
    return [...this.info.methods];
  }
  get numFeatures(): number {
    return this.info.featureNames.length;
  }
  get featureNames(): string[] {
    return [...this.info.featureNames];
  }
  get featureTypes(): FeatureType[] {
    return [...this.info.featureTypes];
  }
  get featureCategories(): Record<string, string[]> {
    const out: Record<string, string[]> = {};
    for (const [k, v] of Object.entries(this.info.featureCategories)) out[k] = [...v];
    return out;
  }
  get optionalFeatures(): string[] {
    return [...this.info.optionalFeatures];
  }
  get featureNamesOut(): string[] | undefined {
    return this.info.featureNamesOut && [...this.info.featureNamesOut];
  }
  get featureTypesOut(): FeatureType[] | undefined {
    return this.info.featureTypesOut && [...this.info.featureTypesOut];
  }
  get steps(): string[] {
    return [...this.info.steps];
  }
  get classes(): Info['classes'] {
    return this.info.classes && [...this.info.classes];
  }
  get outputClasses(): Info['outputClasses'] {
    return this.info.outputClasses && this.info.outputClasses.map((c) => [...c]);
  }
  get outputNames(): Info['outputNames'] {
    return this.info.outputNames && [...this.info.outputNames];
  }

  predict(input: Rows): Float64Array {
    return this.run('predict', input) as Float64Array;
  }
  predictProba(input: Rows): Float64Array {
    return this.run('predictProba', input) as Float64Array;
  }
  decisionFunction(input: Rows): Float64Array {
    return this.run('decisionFunction', input) as Float64Array;
  }
  transform(input: Rows): Float64Array | NativeTransformOutput {
    return this.run('transform', input);
  }
  scoreSamples(input: Rows): Float64Array {
    return this.run('scoreSamples', input) as Float64Array;
  }
  apply(input: Rows): Float64Array {
    return this.run('apply', input) as Float64Array;
  }
  predictLogProba(input: Rows): Float64Array {
    return this.run('predictLogProba', input) as Float64Array;
  }
  inverseTransform(input: Float64Array): Float64Array | NativeTransformOutput {
    return this.run('inverseTransform', input);
  }
  decisionPath(input: Rows): Float64Array {
    return this.run('decisionPath', input) as Float64Array;
  }
  kneighbors(input: Rows): Float64Array {
    return this.run('kneighbors', input) as Float64Array;
  }
  radiusNeighbors(input: Rows): Float64Array {
    return this.run('radiusNeighbors', input) as Float64Array;
  }
  stagedPredict(input: Rows): Float64Array {
    return this.run('stagedPredict', input) as Float64Array;
  }
  stagedPredictProba(input: Rows): Float64Array {
    return this.run('stagedPredictProba', input) as Float64Array;
  }
  stagedDecisionFunction(input: Rows): Float64Array {
    return this.run('stagedDecisionFunction', input) as Float64Array;
  }
  predictJointLogProba(input: Rows): Float64Array {
    return this.run('predictJointLogProba', input) as Float64Array;
  }
  predictStd(input: Rows): Float64Array {
    return this.run('predictStd', input) as Float64Array;
  }
  predictCov(input: Rows): Float64Array {
    return this.run('predictCov', input) as Float64Array;
  }
  mahalanobis(input: Rows): Float64Array {
    return this.run('mahalanobis', input) as Float64Array;
  }
  predictAsync(input: Rows): Promise<Float64Array> {
    return this.runAsync('predict', input) as Promise<Float64Array>;
  }
  predictProbaAsync(input: Rows): Promise<Float64Array> {
    return this.runAsync('predictProba', input) as Promise<Float64Array>;
  }
  decisionFunctionAsync(input: Rows): Promise<Float64Array> {
    return this.runAsync('decisionFunction', input) as Promise<Float64Array>;
  }
  transformAsync(input: Rows): Promise<Float64Array | NativeTransformOutput> {
    return this.runAsync('transform', input);
  }
  scoreSamplesAsync(input: Rows): Promise<Float64Array> {
    return this.runAsync('scoreSamples', input) as Promise<Float64Array>;
  }
  applyAsync(input: Rows): Promise<Float64Array> {
    return this.runAsync('apply', input) as Promise<Float64Array>;
  }
  predictLogProbaAsync(input: Rows): Promise<Float64Array> {
    return this.runAsync('predictLogProba', input) as Promise<Float64Array>;
  }
  inverseTransformAsync(input: Float64Array): Promise<Float64Array | NativeTransformOutput> {
    return this.runAsync('inverseTransform', input);
  }
  decisionPathAsync(input: Rows): Promise<Float64Array> {
    return this.runAsync('decisionPath', input) as Promise<Float64Array>;
  }
  kneighborsAsync(input: Rows): Promise<Float64Array> {
    return this.runAsync('kneighbors', input) as Promise<Float64Array>;
  }
  radiusNeighborsAsync(input: Rows): Promise<Float64Array> {
    return this.runAsync('radiusNeighbors', input) as Promise<Float64Array>;
  }
  stagedPredictAsync(input: Rows): Promise<Float64Array> {
    return this.runAsync('stagedPredict', input) as Promise<Float64Array>;
  }
  stagedPredictProbaAsync(input: Rows): Promise<Float64Array> {
    return this.runAsync('stagedPredictProba', input) as Promise<Float64Array>;
  }
  stagedDecisionFunctionAsync(input: Rows): Promise<Float64Array> {
    return this.runAsync('stagedDecisionFunction', input) as Promise<Float64Array>;
  }
  predictJointLogProbaAsync(input: Rows): Promise<Float64Array> {
    return this.runAsync('predictJointLogProba', input) as Promise<Float64Array>;
  }
  predictStdAsync(input: Rows): Promise<Float64Array> {
    return this.runAsync('predictStd', input) as Promise<Float64Array>;
  }
  predictCovAsync(input: Rows): Promise<Float64Array> {
    return this.runAsync('predictCov', input) as Promise<Float64Array>;
  }
  mahalanobisAsync(input: Rows): Promise<Float64Array> {
    return this.runAsync('mahalanobis', input) as Promise<Float64Array>;
  }

  score(input: Rows, y?: Float64Array, sampleWeight?: Float64Array): number {
    const call = this.prepareScore(input, y, sampleWeight);
    const handle = this.mainHandle();
    try {
      return coreScore(module(), handle, call.X, call.rows, call.strings, call.y, call.weights);
    } catch (e) {
      throw prefixed(e);
    }
  }

  async scoreAsync(input: Rows, y?: Float64Array, sampleWeight?: Float64Array): Promise<number> {
    const call = this.prepareScore(input, y, sampleWeight);
    const client = await workerClient();
    if (!client) return this.score(input, y, sampleWeight);
    await this.loadInWorker(client);
    this.live();
    // Copies: the caller's arrays stay theirs.
    const X = call.X === input ? call.X.slice() : call.X;
    try {
      const reply = await client.send({
        type: 'score',
        key: this.handles.key,
        X,
        rows: call.rows,
        strings: call.strings,
        y: call.y && call.y.slice(),
        weights: call.weights && call.weights.slice(),
      });
      return reply.score as number;
    } catch (e) {
      throw prefixed(e);
    }
  }

  // score's checks, as readScoreCall() in cpp/LearnkitJsi.cpp makes them.
  private prepareScore(
    input: Rows,
    y: Float64Array | undefined,
    sampleWeight: Float64Array | undefined,
  ): Input & { y: Float64Array | null; weights: Float64Array | null } {
    this.live();
    if (!this.info.methods.includes('score')) {
      fail(`this model has no score (it supports: ${this.info.methods.join(', ')})`, 'no_method');
    }
    if (input === undefined) fail('score requires an input');
    const call = readInput(this.info, input, 'predict');
    const takes = module()._lk_score_takes(this.mainHandle());
    const numbers = (v: unknown, what: string, expected: number): Float64Array | null => {
      if (v === undefined || v === null) return null;
      if (!(v instanceof Float64Array)) fail(`score takes ${what} as a Float64Array`);
      if (v.length !== expected) {
        fail(`${what} has ${v.length} values; the ${call.rows} rows need ${expected}`);
      }
      return v;
    };
    return {
      ...call,
      y: takes & 1 ? numbers(y, 'y', call.rows * this.info.targets) : null,
      weights: numbers(sampleWeight, 'sampleWeight', call.rows),
    };
  }

  selfTest(): SelfTestResult {
    const handle = this.mainHandle();
    try {
      return selfTestResult(coreSelfTest(module(), handle));
    } catch (e) {
      throw prefixed(e);
    }
  }

  async selfTestAsync(): Promise<SelfTestResult> {
    this.live();
    const client = await workerClient();
    if (!client) return this.selfTest();
    await this.loadInWorker(client);
    try {
      return selfTestResult((await client.send({ type: 'selfTest', key: this.handles.key })).result as string);
    } catch (e) {
      throw prefixed(e);
    }
  }

  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    registry?.unregister(this);
    freeHandles(this.handles);
  }

  private live(): void {
    if (this.disposed) fail('model has been disposed', 'disposed');
  }

  // The model on the page, loaded on first use (one loaded by
  // loadModelAsync may only be in the worker so far).
  private mainHandle(): number {
    this.live();
    if (!this.handles.main) {
      try {
        this.handles.main = coreLoad(module(), this.bytes, this.sha256, this.range).handle;
      } catch (e) {
        throw prefixed(e);
      }
    }
    return this.handles.main;
  }

  private loadInWorker(client: WorkerClient): Promise<void> {
    if (!this.workerLoad) {
      const key = this.handles.key || nextKey++;
      this.workerLoad = client
        .send({ type: 'load', key, bytes: this.bytes, sha256: this.sha256, range: this.range })
        .then(() => {
          this.handles.key = key;
        });
    }
    return this.workerLoad;
  }

  // The checks every call makes first: the model, the method, the input.
  private prepare(method: MethodName, input: Rows): Input {
    this.live();
    if (!this.info.methods.includes(SKLEARN_NAMES[METHODS.indexOf(method)] as Info['methods'][number])) {
      fail(
        `this model has no ${SKLEARN_NAMES[METHODS.indexOf(method)]} (it supports: ${this.info.methods.join(', ')})`,
        'no_method',
      );
    }
    if (input === undefined) fail(`${method} requires an input`);
    return readInput(this.info, input, method);
  }

  private run(method: MethodName, input: Rows): Float64Array | NativeTransformOutput {
    const { X, rows, strings } = this.prepare(method, input);
    const handle = this.mainHandle();
    let result: { out: Float64Array; strings: string };
    try {
      result = coreRun(module(), handle, METHODS.indexOf(method), X, rows, strings);
    } catch (e) {
      throw prefixed(e);
    }
    return this.output(method, result.out, result.strings);
  }

  private async runAsync(method: MethodName, input: Rows): Promise<Float64Array | NativeTransformOutput> {
    const { X, rows, strings } = this.prepare(method, input);
    const client = await workerClient();
    if (!client) return this.run(method, input);
    // The worker gets its own copy: the caller's array stays theirs.
    const copy = X === input ? X.slice() : X;
    await this.loadInWorker(client);
    this.live();
    try {
      const reply = await client.send(
        { type: 'run', key: this.handles.key, method: METHODS.indexOf(method), X: copy, rows, strings },
        [copy.buffer],
      );
      return this.output(method, reply.out as Float64Array, reply.strings as string);
    } catch (e) {
      throw prefixed(e);
    }
  }

  private output(method: MethodName, out: Float64Array, strings: string): Float64Array | NativeTransformOutput {
    const types =
      method === 'transform'
        ? this.info.featureTypesOut
        : method === 'inverseTransform'
          ? this.info.featureTypes
          : undefined;
    if ((types ?? []).some((t) => t !== 'number')) {
      return { values: out, strings: JSON.parse(strings) as string[] };
    }
    return out;
  }
}

// JSON has no NaN: the core writes it as null.
function selfTestResult(json: string): SelfTestResult {
  const r = JSON.parse(json) as SelfTestResult;
  for (const f of r.failures) {
    if (f.expected === null) (f as { expected: unknown }).expected = NaN;
    if (f.actual === null) (f as { actual: unknown }).actual = NaN;
  }
  return r;
}

interface LoadArgs {
  bytes: Uint8Array;
  sha256: string;
  range: [number, number] | null;
}

function loadArgs(source: string | ArrayBuffer, sha256: unknown, iterationRange: unknown, name: string): LoadArgs {
  // A copy: the model keeps its bytes, and the caller may reuse the buffer.
  const bytes = typeof source === 'string' ? bytesOf(source) : bytesOf(source).slice();
  return { bytes, sha256: sha256Arg(sha256, name), range: rangeArg(iterationRange, name) ?? null };
}

function loadOnPage(a: LoadArgs): NativeLearnkitModel {
  let loaded: { handle: number; info: string };
  try {
    loaded = coreLoad(module(), a.bytes, a.sha256, a.range);
  } catch (e) {
    throw prefixed(e);
  }
  const info = JSON.parse(loaded.info) as Info;
  return new WebModel(a.bytes, a.sha256, a.range, info, { main: loaded.handle, key: 0 }) as unknown as NativeLearnkitModel;
}

function noFiles(name: string): never {
  fail(
    `${name}() reads a file, and the web has none: fetch the model and pass its text or bytes to loadModel or loadModelAsync`,
    'no_method',
  );
}

/** The NativeLearnkit the web entry offers. Its sync calls need webReady() first. */
export const webLearnkit: NativeLearnkit = {
  get version() {
    return module().UTF8ToString(module()._lk_version());
  },
  get schemaVersion() {
    return module()._lk_schema_version();
  },
  get supportedSteps() {
    const m = module();
    return JSON.parse(m.UTF8ToString(m._lk_supported_steps())) as string[];
  },
  loadModel(source, sha256, iterationRange) {
    return loadOnPage(loadArgs(source, sha256, iterationRange, 'loadModel'));
  },
  async loadModelAsync(source, sha256, iterationRange) {
    const a = loadArgs(source, sha256, iterationRange, 'loadModelAsync');
    await webReady();
    const client = await workerClient();
    if (!client) return loadOnPage(a);
    // Parsed in the worker; the page loads it only if a sync call needs it.
    const key = nextKey++;
    let info: string;
    try {
      info = (await client.send({ type: 'load', key, bytes: a.bytes, sha256: a.sha256, range: a.range })).info as string;
    } catch (e) {
      throw prefixed(e);
    }
    const model = new WebModel(a.bytes, a.sha256, a.range, JSON.parse(info) as Info, { main: 0, key });
    (model as unknown as { workerLoad: Promise<void> }).workerLoad = Promise.resolve();
    return model as unknown as NativeLearnkitModel;
  },
  loadModelFromFile() {
    return noFiles('loadModelFromFile');
  },
  async loadModelFromFileAsync() {
    return noFiles('loadModelFromFileAsync');
  },
  inspectModelFile(): ModelInfo {
    return noFiles('inspectModelFile');
  },
  async inspectModelFileAsync(): Promise<ModelInfo> {
    return noFiles('inspectModelFileAsync');
  },
};
