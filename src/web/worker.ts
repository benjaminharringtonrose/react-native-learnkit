/// <reference lib="dom" />
// The Web Worker the web entry's *Async calls compute in, so a large batch
// doesn't hold up the page. It is made from a Blob: Emscripten's glue (as
// text, learnkit-wasm-glue.js), the core calls from core.ts (their source
// text) and workerMain below. The page compiles the WebAssembly module once
// and posts it here, so it is downloaded once.
//
// One worker serves every model, a call at a time. Where a worker can't be
// made (no Worker, or a Content-Security-Policy without blob: in
// worker-src), startWorker() gives undefined and the *Async calls run on the
// page. A browser may report a refused worker only later, as an error event,
// so the worker says when it has started, and startWorker() resolves then:
// with undefined if an error comes first. A worker that fails after that is
// dropped too (onDead), and later calls run on the page.
import { LearnkitError, type LearnkitErrorCode } from '../errors';
import { coreInstantiate, coreLoad, coreRun, coreScore, coreSelfTest } from './core';
import glue from './learnkit-wasm-glue';

// What the page sends: a message per call, answered by `id`.
type Request =
  | { id: number; type: 'load'; key: number; bytes: Uint8Array; sha256: string; range: [number, number] | null }
  | { id: number; type: 'run'; key: number; method: number; X: Float64Array; rows: number; strings: string[] }
  | { id: number; type: 'selfTest'; key: number }
  | {
      id: number;
      type: 'score';
      key: number;
      X: Float64Array;
      rows: number;
      strings: string[];
      y: Float64Array | null;
      weights: Float64Array | null;
    }
  | { id: number; type: 'free'; key: number };

type Reply = {
  id: number;
  error?: string;
  /** The error's code (LearnkitErrorCode). */
  code?: string;
  info?: string;
  out?: Float64Array;
  strings?: string;
  result?: string;
  score?: number;
};

// Runs in the worker, from its source text: it may use only its parameters
// and the worker's globals (see core.ts).
function workerMain(
  create: unknown,
  instantiate: typeof coreInstantiate,
  load: typeof coreLoad,
  run: typeof coreRun,
  selfTest: typeof coreSelfTest,
  score: typeof coreScore,
) {
  var scope = self as unknown as {
    onmessage: ((e: { data: unknown }) => void) | null;
    postMessage(message: unknown, transfer?: unknown[]): void;
  };
  var lk: Parameters<typeof coreRun>[0];
  var ready: Promise<void> | undefined;
  var handles: Record<number, number> = {};
  scope.postMessage({ id: 0 }); // started
  scope.onmessage = function (e) {
    var m = e.data as { type: string; module?: WebAssembly.Module };
    if (m.type === 'init') {
      ready = instantiate(create as Parameters<typeof coreInstantiate>[0], m.module as WebAssembly.Module).then(
        function (x) {
          lk = x;
        },
      );
      return;
    }
    var r = e.data as Request;
    (ready as Promise<void>).then(
      function () {
        answer(r);
      },
      function (err: Error) {
        scope.postMessage({ id: r.id, error: 'the WebAssembly module failed to start: ' + err.message, code: 'internal' });
      },
    );
  };
  function answer(r: Request) {
    try {
      if (r.type === 'load') {
        var loaded = load(lk, r.bytes, r.sha256, r.range);
        handles[r.key] = loaded.handle;
        scope.postMessage({ id: r.id, info: loaded.info });
      } else if (r.type === 'run') {
        var result = run(lk, handles[r.key] as number, r.method, r.X, r.rows, r.strings);
        scope.postMessage({ id: r.id, out: result.out, strings: result.strings }, [result.out.buffer]);
      } else if (r.type === 'score') {
        scope.postMessage({ id: r.id, score: score(lk, handles[r.key] as number, r.X, r.rows, r.strings, r.y, r.weights) });
      } else if (r.type === 'selfTest') {
        scope.postMessage({ id: r.id, result: selfTest(lk, handles[r.key] as number) });
      } else if (r.type === 'free') {
        if (handles[r.key]) lk._lk_free(handles[r.key] as number);
        delete handles[r.key];
      }
    } catch (err) {
      scope.postMessage({ id: r.id, error: (err as Error).message, code: (err as { code?: string }).code || 'internal' });
    }
  }
}

/** A started worker: send() resolves with the reply, or rejects with its error. */
// A request without its id (send() numbers it), kept a union per type.
type Unnumbered<T> = T extends { id: number } ? Omit<T, 'id'> : never;

export interface WorkerClient {
  send(request: Unnumbered<Request>, transfer?: Transferable[]): Promise<Reply>;
}

export function startWorker(compiled: WebAssembly.Module, onDead: () => void): Promise<WorkerClient | undefined> {
  const W = (globalThis as { Worker?: new (url: string) => Worker }).Worker;
  const Blobs = (globalThis as { Blob?: typeof Blob }).Blob;
  const URLs = (globalThis as { URL?: typeof URL }).URL;
  if (!W || !Blobs || !URLs || typeof URLs.createObjectURL !== 'function') return Promise.resolve(undefined);
  const source =
    glue +
    '\n;(' +
    String(workerMain) +
    ')(createLearnkitWasm, ' +
    [coreInstantiate, coreLoad, coreRun, coreSelfTest, coreScore].map(String).join(', ') +
    ');\n';
  let worker: Worker;
  try {
    worker = new W(URLs.createObjectURL(new Blobs([source], { type: 'text/javascript' })));
  } catch {
    return Promise.resolve(undefined); // e.g. a Content-Security-Policy that refuses blob: workers
  }
  let next = 1;
  let dead = false;
  const pending = new Map<number, { resolve: (r: Reply) => void; reject: (e: Error) => void }>();
  const client: WorkerClient = {
    send(request, transfer = []) {
      const id = next++;
      return new Promise<Reply>((resolve, reject) => {
        if (dead) return reject(new LearnkitError('internal', 'the Web Worker failed'));
        pending.set(id, { resolve, reject });
        worker.postMessage({ ...request, id }, transfer);
        if (request.type === 'free') {
          pending.delete(id);
          resolve({ id });
        }
      });
    },
  };
  return new Promise((started) => {
    let up = false;
    worker.onmessage = (e: MessageEvent<Reply>) => {
      if (e.data.id === 0) {
        up = true;
        started(client);
        return;
      }
      const p = pending.get(e.data.id);
      if (!p) return;
      pending.delete(e.data.id);
      if (e.data.error !== undefined) p.reject(new LearnkitError((e.data.code || 'internal') as LearnkitErrorCode, e.data.error));
      else p.resolve(e.data);
    };
    worker.onerror = (e: ErrorEvent) => {
      dead = true;
      worker.terminate();
      onDead();
      if (!up) return started(undefined);
      const error = new LearnkitError('internal', 'the Web Worker failed: ' + (e.message || 'unknown error'));
      for (const p of pending.values()) p.reject(error);
      pending.clear();
    };
    worker.postMessage({ type: 'init', module: compiled });
  });
}
