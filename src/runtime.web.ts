// The web's runtime: the C++ core built as WebAssembly (see web/WebLearnkit).
// Bundlers for react-native-web pick this file over runtime.ts.
import type { NativeLearnkit } from './types';
import { webLearnkit, webReady } from './web/WebLearnkit';

// Start instantiating at import, so the module is usually ready by the time
// the app loads a model.
void webReady().catch(() => undefined);

export function nativeRuntime(): NativeLearnkit {
  return webLearnkit;
}

export function runtimeReady(): Promise<void> {
  return webReady();
}
