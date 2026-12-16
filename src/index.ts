import { learnkit } from './load';

export { LearnkitModel } from './LearnkitModel';
export { loadModel, loadModelAsync } from './load';
export { useModel } from './useModel';
export type { UseModelResult } from './useModel';
export type {
  ClassLabel,
  FeatureType,
  LearnkitModelFile,
  ModelSource,
  SklearnMethod,
  Task,
} from './types';

/** Version of the native runtime. */
export function nativeVersion(): string {
  return learnkit().version;
}

/** scikit-learn classes this version of the runtime can run. */
export function supportedSteps(): string[] {
  return learnkit().supportedSteps;
}
