import type { ClassLabel, FeatureType, NativeLearnkitModel, SklearnMethod, Task } from './types';

/**
 * A loaded scikit-learn model or pipeline.
 *
 * Native memory is freed when the object is garbage-collected; call
 * `dispose()` to free it earlier.
 */
export class LearnkitModel {
  private readonly native: NativeLearnkitModel;

  /** @internal Use `loadModel` or `loadModelAsync`. */
  constructor(native: NativeLearnkitModel) {
    this.native = native;
  }

  /** What the model predicts. */
  get task(): Task {
    return this.live().task;
  }

  /** `classes_` of a classifier, in the order of `predictProba` columns. */
  get classes(): ClassLabel[] | undefined {
    return this.live().classes;
  }

  /** Input column names (`feature_names_in_`), in order. */
  get featureNames(): string[] {
    return this.live().featureNames;
  }

  /** Type of each input column, aligned with `featureNames`. */
  get featureTypes(): FeatureType[] {
    return this.live().featureTypes;
  }

  /** scikit-learn class name of each pipeline step, in order. */
  get steps(): string[] {
    return this.live().steps;
  }

  /** scikit-learn methods this model supports. */
  get methods(): SklearnMethod[] {
    return this.live().methods;
  }

  /** scikit-learn version the model was exported from. */
  get sklearnVersion(): string {
    return this.live().sklearnVersion;
  }

  /** learnkit-export version that wrote the file. */
  get exporterVersion(): string {
    return this.live().exporterVersion;
  }

  /** Whether the file embeds a parity sample for `selfTest()` (from M1). */
  get hasSample(): boolean {
    return this.live().hasSample;
  }

  get isDisposed(): boolean {
    return this.native.isDisposed;
  }

  /** Frees the model's native memory. Using the model afterwards throws. */
  dispose(): void {
    this.native.dispose();
  }

  private live(): NativeLearnkitModel {
    if (this.native.isDisposed) throw new Error('[react-native-learnkit] model has been disposed');
    return this.native;
  }
}
