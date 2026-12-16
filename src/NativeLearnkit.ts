import type { TurboModule } from 'react-native';
import { TurboModuleRegistry } from 'react-native';

/**
 * Codegen spec for the pure C++ TurboModule (cpp/NativeLearnkitModule.cpp).
 *
 * The module has one job: install the JSI bindings (`globalThis.__learnkit`).
 * All model work then goes through JSI directly, without the bridge or
 * TurboModule argument conversion.
 */
export interface Spec extends TurboModule {
  install(): boolean;
}

export default TurboModuleRegistry.getEnforcing<Spec>('Learnkit');
