// Types for learnkit-wasm.js, which scripts/build-wasm.sh generates from the
// C++ core (wasm/LearnkitWasm.cpp has the functions).

/** The instantiated module: the core's C functions and its memory. */
export interface LearnkitWasm {
  _malloc(bytes: number): number;
  _free(pointer: number): void;
  _lk_error(): number;
  _lk_error_code(): number;
  _lk_version(): number;
  _lk_schema_version(): number;
  _lk_supported_steps(): number;
  _lk_load(data: number, size: number, sha256: number, ranged: number, begin: number, end: number): number;
  _lk_free(handle: number): void;
  _lk_info(handle: number): number;
  _lk_width(handle: number, method: number): number;
  _lk_run(
    handle: number,
    method: number,
    X: number,
    rows: number,
    text: number,
    lengths: number,
    count: number,
    out: number,
  ): number;
  _lk_result_strings(): number;
  _lk_ragged(method: number): number;
  _lk_packed(): number;
  _lk_packed_size(): number;
  _lk_score(
    handle: number,
    X: number,
    rows: number,
    text: number,
    lengths: number,
    count: number,
    y: number,
    weights: number,
    out: number,
  ): number;
  _lk_score_takes(handle: number): number;
  _lk_self_test(handle: number): number;
  _lk_inspect(data: number, size: number): number;
  UTF8ToString(pointer: number): string;
  HEAPU8: Uint8Array;
  HEAPU32: Uint32Array;
  HEAPF64: Float64Array;
}

declare function createLearnkitWasm(options?: object): Promise<LearnkitWasm>;
export default createLearnkitWasm;
