import { learnkit } from './load';

export { LearnkitError } from './errors';
export type { LearnkitErrorCode } from './errors';
export { LearnkitModel } from './LearnkitModel';
export {
  inspectModelFile,
  inspectModelFileAsync,
  loadModel,
  loadModelAsync,
  loadModelFromFile,
  loadModelFromFileAsync,
  ready,
} from './load';
export { useModel, useModelFromFile } from './useModel';
export {
  workletApply,
  workletDecisionFunction,
  workletDecisionPath,
  workletInverseTransform,
  workletKneighbors,
  workletKNeighbors,
  workletMahalanobis,
  workletScore,
  workletPredict,
  workletPredictProba,
  workletPredictJointLogProba,
  workletPredictLogProba,
  workletRadiusNeighbors,
  workletScoreSamples,
  workletStagedDecisionFunction,
  workletStagedPredict,
  workletStagedPredictProba,
  workletTransform,
} from './worklet';
export type { UseModelFromFileOptions, UseModelOptions, UseModelResult } from './useModel';
export type {
  ClassLabel,
  DecisionValues,
  FeatureType,
  HashedValue,
  FeatureValue,
  InverseRows,
  KNeighbors,
  KNeighborsRow,
  LearnkitModelFile,
  LoadOptions,
  ModelInfo,
  ModelMetadata,
  ModelSource,
  Prediction,
  PredictOptions,
  ScoreOptions,
  ScoreTargets,
  PredictionWithCov,
  PredictionWithStd,
  RadiusNeighbors,
  RadiusNeighborsRow,
  Row,
  Rows,
  SelfTestFailure,
  SelfTestResult,
  SklearnMethod,
  Task,
  TransformValue,
  WorkletModel,
} from './types';

/** Version of the native runtime. */
export function nativeVersion(): string {
  return learnkit().version;
}

/** scikit-learn classes this version of the runtime can run. */
export function supportedSteps(): string[] {
  return learnkit().supportedSteps;
}
