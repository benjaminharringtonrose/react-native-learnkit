// The web's NativeLearnkit: the C++ core built as WebAssembly
// (scripts/build-wasm.sh, cpp/wasm/LearnkitWasm.cpp) behind the same objects
// the JSI bindings install on iOS and Android, so LearnkitModel, the hooks
// and the output shaping run unchanged. Input is read here with the checks
// and messages of readInput() in cpp/LearnkitJsi.cpp; keep the two in step.
import createLearnkitWasm, { type LearnkitWasm } from './learnkit-wasm';
import type {
  FeatureType,
  ModelInfo,
  NativeLearnkit,
  NativeLearnkitModel,
  NativeTransformOutput,
  Rows,
  SelfTestResult,
} from '../types';

const PREFIX = '[react-native-learnkit] ';

let wasm: LearnkitWasm | undefined;
let loading: Promise<LearnkitWasm> | undefined;

/** Instantiates the WebAssembly module, once. */
export function webReady(): Promise<void> {
  if (!loading) {
    loading = createLearnkitWasm().then((m) => {
      wasm = m;
      return m;
    });
  }
  return loading.then(() => undefined);
}

function fail(message: string): never {
  throw new Error(PREFIX + message);
}

function module(): LearnkitWasm {
  if (!wasm) {
    void webReady();
    fail(
      'the WebAssembly runtime is still loading: await ready() before a sync call, or use loadModelAsync or useModel',
    );
  }
  return wasm;
}

// The core's last error, prefixed.
function coreError(m: LearnkitWasm): never {
  fail(m.UTF8ToString(m._lk_error()));
}

// Copies bytes into the module's memory; the caller frees the pointer.
function put(m: LearnkitWasm, bytes: Uint8Array): number {
  const p = m._malloc(Math.max(bytes.length, 1));
  m.HEAPU8.set(bytes, p);
  return p;
}

const encoder = new TextEncoder();

function bytesOf(source: string | ArrayBuffer): Uint8Array {
  if (typeof source === 'string') return encoder.encode(source);
  if (source instanceof ArrayBuffer) return new Uint8Array(source);
  return fail('model source must be a string or an ArrayBuffer');
}

function sha256Arg(sha256: unknown, name: string): string {
  if (sha256 === undefined || sha256 === null) return '';
  if (typeof sha256 !== 'string') fail(`${name}() takes the expected SHA-256 as a string`);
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
const METHODS = ['predict', 'predictProba', 'decisionFunction', 'transform', 'scoreSamples', 'apply'] as const;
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
  featureNamesOut?: string[];
  featureTypesOut?: FeatureType[];
  steps: string[];
  classes?: NativeLearnkitModel['classes'];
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

function readInput(info: Info, input: unknown): Input {
  const nf = info.featureNames.length;
  if (Array.isArray(input)) {
    const rows = input.length;
    const X = new Float64Array(rows * nf);
    const strings: string[] = [];
    const index = new Map<string, number>();
    for (let r = 0; r < rows; r++) {
      const row: unknown = input[r];
      if (row === null || typeof row !== 'object' || Array.isArray(row)) {
        fail(`row ${r} must be an object keyed by feature name`);
      }
      for (let j = 0; j < nf; j++) {
        const name = info.featureNames[j] as string;
        const number = info.featureTypes[j] === 'number';
        const v = (row as Record<string, unknown>)[name];
        let cell = NaN;
        if (v === null) {
          // missing
        } else if (number && typeof v === 'number') {
          cell = v;
        } else if (!number && typeof v === 'string') {
          let i = index.get(v);
          if (i === undefined) {
            i = strings.length;
            strings.push(v);
            index.set(v, i);
          }
          cell = i;
        } else if (v === undefined) {
          fail(`row ${r} has no '${name}' (use null for a missing value)`);
        } else {
          fail(`row ${r}: '${name}' must be ${number ? 'a number' : 'a string'} or null (got ${kindOf(v)})`);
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
          `this model has ${type === 'text' ? 'text' : 'category'} features ('${info.featureNames[j]}'), ` +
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

// A finished model's memory is freed when its object is collected, as the JSI
// host object's is.
// (FinalizationRegistry is ES2021; the package's lib is ES2020.)
interface Registry {
  register(target: object, handle: number, token: object): void;
  unregister(token: object): void;
}
const Finalizers = (globalThis as { FinalizationRegistry?: new (free: (handle: number) => void) => Registry })
  .FinalizationRegistry;
const registry = Finalizers ? new Finalizers((handle) => wasm?._lk_free(handle)) : undefined;

class WebModel {
  private handle: number;
  private readonly info: Info;

  constructor(handle: number, info: Info) {
    this.handle = handle;
    this.info = info;
    registry?.register(this, handle, this);
  }

  get isDisposed(): boolean {
    return this.handle === 0;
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

  selfTest(): SelfTestResult {
    const m = module();
    const p = m._lk_self_test(this.live());
    if (!p) coreError(m);
    const r = JSON.parse(m.UTF8ToString(p)) as SelfTestResult;
    // JSON has no NaN: the core writes it as null.
    for (const f of r.failures) {
      if (f.expected === null) (f as { expected: unknown }).expected = NaN;
      if (f.actual === null) (f as { actual: unknown }).actual = NaN;
    }
    return r;
  }

  dispose(): void {
    if (this.handle === 0) return;
    wasm?._lk_free(this.handle);
    registry?.unregister(this);
    this.handle = 0;
  }

  private live(): number {
    if (this.handle === 0) fail('model has been disposed');
    return this.handle;
  }

  private run(method: MethodName, input: Rows): Float64Array | NativeTransformOutput {
    const m = module();
    const handle = this.live();
    const code = METHODS.indexOf(method);
    const width = m._lk_width(handle, code);
    if (width < 0) coreError(m);
    if (input === undefined) fail(`${method} requires an input`);
    const { X, rows, strings } = readInput(this.info, input);
    const out = new Float64Array(rows * width);

    const encoded = strings.map((s) => encoder.encode(s));
    const textBytes = new Uint8Array(encoded.reduce((n, b) => n + b.length, 0));
    let at = 0;
    for (const b of encoded) {
      textBytes.set(b, at);
      at += b.length;
    }
    const pX = m._malloc(Math.max(X.length, 1) * 8);
    const pOut = m._malloc(Math.max(out.length, 1) * 8);
    const pText = put(m, textBytes);
    const pLengths = m._malloc(Math.max(encoded.length, 1) * 4);
    try {
      m.HEAPF64.set(X, pX / 8);
      m.HEAPU32.set(
        encoded.map((b) => b.length),
        pLengths / 4,
      );
      if (!m._lk_run(handle, code, pX, rows, pText, pLengths, encoded.length, pOut)) coreError(m);
      out.set(m.HEAPF64.subarray(pOut / 8, pOut / 8 + out.length));
    } finally {
      m._free(pX);
      m._free(pOut);
      m._free(pText);
      m._free(pLengths);
    }
    if (method === 'transform' && (this.info.featureTypesOut ?? []).some((t) => t !== 'number')) {
      return { values: out, strings: JSON.parse(m.UTF8ToString(m._lk_result_strings())) as string[] };
    }
    return out;
  }
}

function load(source: string | ArrayBuffer, sha256: unknown, iterationRange: unknown, name: string) {
  const bytes = bytesOf(source);
  const hash = sha256Arg(sha256, name);
  const range = rangeArg(iterationRange, name);
  const m = module();
  const pData = put(m, bytes);
  const pHash = put(m, encoder.encode(hash + '\0'));
  let handle = 0;
  try {
    handle = m._lk_load(pData, bytes.length, pHash, range ? 1 : 0, range ? range[0] : 0, range ? range[1] : 0);
  } finally {
    m._free(pData);
    m._free(pHash);
  }
  if (!handle) coreError(m);
  const info = JSON.parse(m.UTF8ToString(m._lk_info(handle))) as Info;
  return new WebModel(handle, info) as unknown as NativeLearnkitModel;
}

function noFiles(name: string): never {
  fail(
    `${name}() reads a file, and the web has none: fetch the model and pass its text or bytes to loadModel or loadModelAsync`,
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
    return load(source, sha256, iterationRange, 'loadModel');
  },
  async loadModelAsync(source, sha256, iterationRange) {
    await webReady();
    return load(source, sha256, iterationRange, 'loadModelAsync');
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
