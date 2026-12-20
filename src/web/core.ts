/// <reference lib="dom" />
// Calls into the WebAssembly module, used both on the page and in the Web
// Worker. worker.ts puts their source text into the worker (as worklets
// copy functions), so each must stand alone: no imports, no outer names, and
// nothing a compiler would turn into a call to a helper (no async/await,
// classes, spread, destructuring or for...of). Errors are thrown as the core
// gives them, without the "[react-native-learnkit] " prefix, with its code.
import type { LearnkitWasm } from './learnkit-wasm';

/** Loads a model; returns its handle and its properties as JSON text. */
export function coreLoad(
  lk: LearnkitWasm,
  bytes: Uint8Array,
  sha256: string,
  range: [number, number] | null,
): { handle: number; info: string } {
  var hash = new TextEncoder().encode(sha256 + '\0');
  var pData = lk._malloc(bytes.length > 0 ? bytes.length : 1);
  var pHash = lk._malloc(hash.length);
  var handle = 0;
  try {
    lk.HEAPU8.set(bytes, pData);
    lk.HEAPU8.set(hash, pHash);
    handle = lk._lk_load(pData, bytes.length, pHash, range ? 1 : 0, range ? range[0] : 0, range ? range[1] : 0);
  } finally {
    lk._free(pData);
    lk._free(pHash);
  }
  if (!handle) {
    var e = new Error(lk.UTF8ToString(lk._lk_error())) as Error & { code: string };
    e.code = lk.UTF8ToString(lk._lk_error_code());
    throw e;
  }
  return { handle: handle, info: lk.UTF8ToString(lk._lk_info(handle)) };
}

/**
 * Runs method number `method` over `rows` rows of X (category and text cells
 * index `strings`). Returns the output and, for a transform, the JSON text
 * of the strings its category columns index.
 */
export function coreRun(
  lk: LearnkitWasm,
  handle: number,
  method: number,
  X: Float64Array,
  rows: number,
  strings: string[],
): { out: Float64Array; strings: string } {
  var width = lk._lk_width(handle, method);
  if (width < 0) {
    var e = new Error(lk.UTF8ToString(lk._lk_error())) as Error & { code: string };
    e.code = lk.UTF8ToString(lk._lk_error_code());
    throw e;
  }
  var encoder = new TextEncoder();
  var encoded: Uint8Array[] = [];
  var total = 0;
  for (var i = 0; i < strings.length; i++) {
    encoded.push(encoder.encode(strings[i] as string));
    total += (encoded[i] as Uint8Array).length;
  }
  // A packed method (radius_neighbors' rows of their own lengths,
  // predict_cov's pairs of rows) gives what the module keeps for lk_packed().
  var ragged = lk._lk_ragged(method) === 1;
  var out = new Float64Array(ragged ? 0 : rows * width);
  var pX = lk._malloc((X.length > 0 ? X.length : 1) * 8);
  var pOut = lk._malloc((out.length > 0 ? out.length : 1) * 8);
  var pText = lk._malloc(total > 0 ? total : 1);
  var pLengths = lk._malloc((encoded.length > 0 ? encoded.length : 1) * 4);
  try {
    lk.HEAPF64.set(X, pX / 8);
    var at = 0;
    for (var j = 0; j < encoded.length; j++) {
      var b = encoded[j] as Uint8Array;
      lk.HEAPU8.set(b, pText + at);
      lk.HEAPU32[pLengths / 4 + j] = b.length;
      at += b.length;
    }
    if (!lk._lk_run(handle, method, pX, rows, pText, pLengths, encoded.length, pOut)) {
      var e = new Error(lk.UTF8ToString(lk._lk_error())) as Error & { code: string };
      e.code = lk.UTF8ToString(lk._lk_error_code());
      throw e;
    }
    if (ragged) {
      var packed = lk._lk_packed() / 8;
      out = lk.HEAPF64.slice(packed, packed + lk._lk_packed_size());
    } else {
      out.set(lk.HEAPF64.subarray(pOut / 8, pOut / 8 + out.length));
    }
  } finally {
    lk._free(pX);
    lk._free(pOut);
    lk._free(pText);
    lk._free(pLengths);
  }
  return { out: out, strings: lk.UTF8ToString(lk._lk_result_strings()) };
}

/**
 * score (0.20) over `rows` rows of X (strings as coreRun takes them), with y
 * (a classifier's class indices) and the sample weights, either null.
 */
export function coreScore(
  lk: LearnkitWasm,
  handle: number,
  X: Float64Array,
  rows: number,
  strings: string[],
  y: Float64Array | null,
  weights: Float64Array | null,
): number {
  var encoder = new TextEncoder();
  var encoded: Uint8Array[] = [];
  var total = 0;
  for (var i = 0; i < strings.length; i++) {
    encoded.push(encoder.encode(strings[i] as string));
    total += (encoded[i] as Uint8Array).length;
  }
  var pX = lk._malloc((X.length > 0 ? X.length : 1) * 8);
  var pText = lk._malloc(total > 0 ? total : 1);
  var pLengths = lk._malloc((encoded.length > 0 ? encoded.length : 1) * 4);
  var pY = y ? lk._malloc((y.length > 0 ? y.length : 1) * 8) : 0;
  var pW = weights ? lk._malloc((weights.length > 0 ? weights.length : 1) * 8) : 0;
  var pOut = lk._malloc(8);
  try {
    lk.HEAPF64.set(X, pX / 8);
    if (y) lk.HEAPF64.set(y, pY / 8);
    if (weights) lk.HEAPF64.set(weights, pW / 8);
    var at = 0;
    for (var j = 0; j < encoded.length; j++) {
      var b = encoded[j] as Uint8Array;
      lk.HEAPU8.set(b, pText + at);
      lk.HEAPU32[pLengths / 4 + j] = b.length;
      at += b.length;
    }
    if (!lk._lk_score(handle, pX, rows, pText, pLengths, encoded.length, pY, pW, pOut)) {
      var e = new Error(lk.UTF8ToString(lk._lk_error())) as Error & { code: string };
      e.code = lk.UTF8ToString(lk._lk_error_code());
      throw e;
    }
    return lk.HEAPF64[pOut / 8] as number;
  } finally {
    lk._free(pX);
    lk._free(pText);
    lk._free(pLengths);
    if (pY) lk._free(pY);
    if (pW) lk._free(pW);
    lk._free(pOut);
  }
}

/** The self-test's result as JSON text. */
export function coreSelfTest(lk: LearnkitWasm, handle: number): string {
  var p = lk._lk_self_test(handle);
  if (!p) {
    var e = new Error(lk.UTF8ToString(lk._lk_error())) as Error & { code: string };
    e.code = lk.UTF8ToString(lk._lk_error_code());
    throw e;
  }
  return lk.UTF8ToString(p);
}

/**
 * Instantiates the module from a compiled WebAssembly.Module, through the
 * glue's instantiateWasm hook. `create` is the glue's createLearnkitWasm.
 */
export function coreInstantiate(
  create: (options: object) => Promise<LearnkitWasm>,
  compiled: WebAssembly.Module,
): Promise<LearnkitWasm> {
  // The glue waits for done() and has no way to hear of a failure, so one
  // rejects this promise itself (ready() would never settle otherwise).
  return new Promise(function (resolve, reject) {
    create({
      instantiateWasm: function (
        imports: WebAssembly.Imports,
        done: (instance: WebAssembly.Instance, module: WebAssembly.Module) => void,
      ) {
        WebAssembly.instantiate(compiled, imports).then(function (instance) {
          done(instance, compiled);
        }, reject);
        return {};
      },
    }).then(resolve, reject);
  });
}
