import { LearnkitModel } from './LearnkitModel';
import type { ModelSource, NativeLearnkit } from './types';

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
function toNativeSource(source: ModelSource): string | ArrayBuffer {
  if (typeof source === 'string' || source instanceof ArrayBuffer) return source;
  if (source !== null && typeof source === 'object') return JSON.stringify(source);
  throw new Error('[react-native-learnkit] model source must be an imported .lk.json file, a string or an ArrayBuffer');
}

/**
 * Loads a model exported with learnkit-export, on the JS thread.
 *
 * ```ts
 * import churnFile from './models/churn.lk.json';
 * const model = loadModel(churnFile);
 * ```
 *
 * Prefer `loadModelAsync` (or `useModel`) for files larger than a few
 * hundred kilobytes.
 */
export function loadModel(source: ModelSource): LearnkitModel {
  return new LearnkitModel(learnkit().loadModel(toNativeSource(source)));
}

/** Like `loadModel`, but parses on a background thread. */
export async function loadModelAsync(source: ModelSource): Promise<LearnkitModel> {
  const native = learnkit();
  const text = toNativeSource(source);
  if (!native.loadModelAsync) return new LearnkitModel(native.loadModel(text));
  return new LearnkitModel(await native.loadModelAsync(text));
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
 */
export function loadModelFromFile(path: string): LearnkitModel {
  return new LearnkitModel(learnkit().loadModelFromFile(checkPath(path, 'loadModelFromFile')));
}

/** Like `loadModelFromFile`, but reads and parses on a background thread. */
export async function loadModelFromFileAsync(path: string): Promise<LearnkitModel> {
  const native = learnkit();
  const p = checkPath(path, 'loadModelFromFileAsync');
  if (!native.loadModelFromFileAsync) return new LearnkitModel(native.loadModelFromFile(p));
  return new LearnkitModel(await native.loadModelFromFileAsync(p));
}
