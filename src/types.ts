/** What a model predicts, from `output.task` in the model file. */
export type Task = 'classification' | 'regression' | 'anomaly_detection' | 'transform';

/** How an input column is read: a number, or a category (string or number). */
export type FeatureType = 'number' | 'category';

/** A class label as scikit-learn stores it in `classes_`. */
export type ClassLabel = string | number;

/** scikit-learn method names a model file can declare. */
export type SklearnMethod =
  | 'predict'
  | 'predict_proba'
  | 'decision_function'
  | 'transform'
  | 'score_samples'
  | 'apply';

/**
 * The top of a `.lk.json` file, as Metro gives it to you when you import the
 * file: `import churn from './models/churn.lk.json'`. The full format is in
 * docs/model-format.md.
 */
export interface LearnkitModelFile {
  readonly format: 'learnkit';
  readonly schema_version: number;
  readonly [key: string]: unknown;
}

/**
 * A model to load: the imported JSON object, the file's text, or its bytes
 * (for example read from an asset or the file system).
 */
export type ModelSource = LearnkitModelFile | string | ArrayBuffer;

/** The raw model object created by the native module. */
export interface NativeLearnkitModel {
  readonly schemaVersion: number;
  readonly exporterVersion: string;
  readonly sklearnVersion: string;
  readonly task: Task;
  /** Classification only. */
  readonly classes: ClassLabel[] | undefined;
  readonly featureNames: string[];
  readonly featureTypes: FeatureType[];
  /** scikit-learn class name of each pipeline step, in order. */
  readonly steps: string[];
  readonly methods: SklearnMethod[];
  readonly hasSample: boolean;
  readonly isDisposed: boolean;
  dispose(): void;
}

/** The raw object installed by the native module at `globalThis.__learnkit`. */
export interface NativeLearnkit {
  readonly version: string;
  /** Highest model file `schema_version` this runtime reads. */
  readonly schemaVersion: number;
  /** scikit-learn classes this runtime can run. */
  readonly supportedSteps: string[];
  loadModel(source: string | ArrayBuffer): NativeLearnkitModel;
  /** Absent only outside React Native (no JS-thread dispatcher). */
  loadModelAsync?(source: string | ArrayBuffer): Promise<NativeLearnkitModel>;
}
