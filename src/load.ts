import { LearnkitModel } from './LearnkitModel';
import type { LoadOptions, ModelInfo, ModelSource, NativeLearnkit } from './types';

declare global {
  // eslint-disable-next-line no-var
  var __learnkit: NativeLearnkit | undefined;
}

let cached: NativeLearnkit | undefined;

/** The JSI bindings, installed through the TurboModule on first use. */
export function learnkit(): NativeLearnkit {
  if (cached) return cached;
  if (!globalThis.__learnkit) {
    // Required lazily so this module can be imported where the native module
    // is unavailable (tests, web) without throwing at import time.
    // eslint-disable-next-line @typescript-eslint/no-var-requires
    const NativeLearnkitModule = require('./NativeLearnkit').default as { install(): boolean };
    if (!NativeLearnkitModule.install() || !globalThis.__learnkit) {
      throw new Error('[react-native-learnkit] failed to install the JSI bindings');
    }
  }
  cached = globalThis.__learnkit as NativeLearnkit;
  return cached;
}

// An imported .lk.json arrives as an object (Metro parses JSON imports); the
// native loader reads text, so it is serialized once here.
function toNativeSource(source: ModelSource, options?: LoadOptions): string | ArrayBuffer {
  if (typeof source === 'string' || source instanceof ArrayBuffer) return source;
  // The view's own bytes, not the whole buffer it may share.
  if (source instanceof Uint8Array) {
    return source.buffer.slice(source.byteOffset, source.byteOffset + source.byteLength) as ArrayBuffer;
  }
  if (source !== null && typeof source === 'object') {
    if (options?.sha256 !== undefined) {
      throw new Error(
        "[react-native-learnkit] sha256 checks a file's bytes: pass the file's text or an ArrayBuffer, or use loadModelFromFile, not an imported object",
      );
    }
    return JSON.stringify(source);
  }
  throw new Error('[react-native-learnkit] model source must be an imported .lk.json file, a string, an ArrayBuffer or a Uint8Array');
}

/**
 * Loads a model exported with learnkit-export, or an XGBoost or LightGBM
 * model file as the library saves it, on the JS thread.
 *
 * ```ts
 * import churnFile from './models/churn.lk.json';
 * const model = loadModel(churnFile);
 * ```
 *
 * Prefer `loadModelAsync` (or `useModel`) for files larger than a few
 * hundred kilobytes.
 */
export function loadModel(source: ModelSource, options?: LoadOptions): LearnkitModel {
  return new LearnkitModel(learnkit().loadModel(toNativeSource(source, options), options?.sha256, options?.iterationRange));
}

/** Like `loadModel`, but parses on a background thread. */
export async function loadModelAsync(source: ModelSource, options?: LoadOptions): Promise<LearnkitModel> {
  const native = learnkit();
  const text = toNativeSource(source, options);
  if (!native.loadModelAsync) {
    return new LearnkitModel(native.loadModel(text, options?.sha256, options?.iterationRange));
  }
  return new LearnkitModel(await native.loadModelAsync(text, options?.sha256, options?.iterationRange));
}

function checkPath(path: unknown, fn: string): string {
  if (typeof path !== 'string') throw new Error(`[react-native-learnkit] ${fn}() requires a file path`);
  return path;
}

/**
 * Loads the model file at `path` (a path, or a `file://` URI such as
 * expo-file-system returns). The file is read and parsed in native code, so
 * its text never passes through JavaScript: the way to load a large model
 * or one the app downloaded.
 *
 * ```ts
 * import { Paths, File } from 'expo-file-system';
 * const file = new File(Paths.document, 'churn.lk.json');
 * const model = loadModelFromFile(file.uri);
 * ```
 *
 * Android `content://` URIs and web URLs name no file: copy or download the
 * model to a file first. Prefer `loadModelFromFileAsync` for large files.
 *
 * For a downloaded model, pass the SHA-256 your server publishes for it
 * (`{ sha256 }`): a changed, corrupted or half-written file is refused.
 */
export function loadModelFromFile(path: string, options?: LoadOptions): LearnkitModel {
  return new LearnkitModel(learnkit().loadModelFromFile(checkPath(path, 'loadModelFromFile'), options?.sha256, options?.iterationRange));
}

/** Like `loadModelFromFile`, but reads and parses on a background thread. */
export async function loadModelFromFileAsync(path: string, options?: LoadOptions): Promise<LearnkitModel> {
  const native = learnkit();
  const p = checkPath(path, 'loadModelFromFileAsync');
  if (!native.loadModelFromFileAsync) {
    return new LearnkitModel(native.loadModelFromFile(p, options?.sha256, options?.iterationRange));
  }
  return new LearnkitModel(await native.loadModelFromFileAsync(p, options?.sha256, options?.iterationRange));
}

/**
 * What the model file at `path` is, and whether this version of the runtime
 * can run it, without loading it: its versions, task, methods, steps (with
 * any this runtime lacks), feature count, metadata and size. It skips the
 * large arrays rather than parsing them, so it is much cheaper than loading,
 * for example to check a downloaded update before switching to it.
 *
 * ```ts
 * const info = await inspectModelFileAsync(file.uri);
 * if (!info.supported) report(info.problems); // e.g. "this runtime can't run KNeighborsClassifier; upgrade react-native-learnkit"
 * ```
 *
 * Throws only when the file can't be read; what is wrong with its content
 * goes in `problems`.
 */
export function inspectModelFile(path: string): ModelInfo {
  return learnkit().inspectModelFile(checkPath(path, 'inspectModelFile'));
}

/** Like `inspectModelFile`, but reads on a background thread. */
export async function inspectModelFileAsync(path: string): Promise<ModelInfo> {
  const native = learnkit();
  const p = checkPath(path, 'inspectModelFileAsync');
  if (!native.inspectModelFileAsync) return native.inspectModelFile(p);
  return native.inspectModelFileAsync(p);
}
