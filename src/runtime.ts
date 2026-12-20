// How the TypeScript reaches the runtime on iOS and Android: the JSI
// bindings, installed through the TurboModule. runtime.web.ts is the web's.
import { LearnkitError } from './errors';
import type { NativeLearnkit } from './types';

declare global {
  // eslint-disable-next-line no-var
  var __learnkit: NativeLearnkit | undefined;
}

export function nativeRuntime(): NativeLearnkit {
  if (!globalThis.__learnkit) {
    // Required lazily so this module can be imported where the native module
    // is unavailable (tests) without throwing at import time.
    // eslint-disable-next-line @typescript-eslint/no-var-requires
    const NativeLearnkitModule = require('./NativeLearnkit').default as { install(): boolean };
    if (!NativeLearnkitModule.install() || !globalThis.__learnkit) {
      throw new LearnkitError('not_installed', 'failed to install the JSI bindings');
    }
  }
  return globalThis.__learnkit as NativeLearnkit;
}

/** The runtime is there from the start on iOS and Android. */
export function runtimeReady(): Promise<void> {
  return Promise.resolve();
}
