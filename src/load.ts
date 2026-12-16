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
