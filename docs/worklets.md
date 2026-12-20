---
title: Worklets
group: Guides
---

# Worklets

A model can score rows inside a worklet: a Reanimated gesture callback on the UI thread, a VisionCamera frame processor on the camera's thread, or a worklet runtime of your own. The call runs on that thread, synchronously, without a round trip through the JS thread. That keeps a gesture classifier in step with the finger and a frame processor within its frame budget.

It works with [react-native-worklets](https://docs.swmansion.com/react-native-worklets/), which Reanimated 4 and VisionCamera 5 (through `react-native-vision-camera-worklets`) use.

## The pattern

A worklet can't capture a `LearnkitModel`, because react-native-worklets copies plain objects into the worklet's runtime without their class methods. It can capture the native model, `model.worklet`, which goes across as it is. Then call it with the `worklet*` functions, which give what the `LearnkitModel` methods give:

```tsx
import { useModel, workletPredict, workletPredictProba } from 'react-native-learnkit';
import { GestureDetector, usePanGesture } from 'react-native-gesture-handler';
import { scheduleOnRN } from 'react-native-worklets';

import swipeModel from './models/swipe.lk.json';

function SwipePad() {
  const { model } = useModel(swipeModel);
  const [direction, setDirection] = useState('');
  const native = model?.worklet ?? null;

  const pan = usePanGesture({
    onDeactivate: (e) => {
      'worklet';
      if (native === null) return;
      const row = { translationX: e.translationX, translationY: e.translationY, velocityX: e.velocityX, velocityY: e.velocityY };
      const label = workletPredict(native, [row])[0];   // on the UI thread
      scheduleOnRN(setDirection, String(label));
    },
  });
  return <GestureDetector gesture={pan}>{/* ... */}</GestureDetector>;
}
```

| Function | Same as |
|---|---|
| `workletPredict(native, rows)` | `model.predict(rows)` |
| `workletPredict(native, rows, { returnStd: true })` | `model.predict(rows, { returnStd: true })` (and `returnCov`) |
| `workletPredictProba(native, rows)` | `model.predictProba(rows)` |
| `workletPredictLogProba(native, rows)` | `model.predictLogProba(rows)` |
| `workletPredictJointLogProba(native, rows)` | `model.predictJointLogProba(rows)` |
| `workletDecisionFunction(native, rows)` | `model.decisionFunction(rows)` |
| `workletTransform(native, rows)` | `model.transform(rows)` |
| `workletInverseTransform(native, rows)` | `model.inverseTransform(rows)` |
| `workletScoreSamples(native, rows)` | `model.scoreSamples(rows)` |
| `workletMahalanobis(native, rows)` | `model.mahalanobis(rows)` |
| `workletScore(native, rows, y?, options?)` | `model.score(rows, y, options)` |
| `workletApply(native, rows)` | `model.apply(rows)` |
| `workletDecisionPath(native, rows)` | `model.decisionPath(rows)` |
| `workletKneighbors(native, rows)` | `model.kneighbors(rows)` (`workletKNeighbors` until 0.23: that name still works, and goes in 1.0) |
| `workletRadiusNeighbors(native, rows)` | `model.radiusNeighbors(rows)` |
| `workletStagedPredict(native, rows)` | `model.stagedPredict(rows)` |
| `workletStagedPredictProba(native, rows)` | `model.stagedPredictProba(rows)` |
| `workletStagedDecisionFunction(native, rows)` | `model.stagedDecisionFunction(rows)` |

`rows` is an array of row objects or a `Float64Array`, as for the `LearnkitModel` methods, and the outputs have the same shapes. For one row, pass `[row]` and take `[0]`. The values are the same bits as on the JS thread: the same C++ computes them, and the same functions shape them.

Each of these functions carries the `'worklet'` directive, so the worklets Babel plugin copies it into the worklet's runtime along with your worklet. No setup beyond react-native-worklets' own (its Babel plugin, which Expo adds for you) is needed.

## A frame processor

Feature extraction and scoring both run on the camera's thread. A `Float64Array` in the model's feature order (`model.featureNames`) skips building row objects:

```tsx
import { useFrameOutput, type Frame } from 'react-native-vision-camera';
import { workletPredictProba } from 'react-native-learnkit';

const native = model?.worklet ?? null;
const onFrame = useCallback((frame: Frame) => {
  'worklet';
  try {
    if (native === null) return;
    const features = extractFeatures(frame);           // your worklet: a Float64Array
    const proba = workletPredictProba(native, features); // one row in, a Float64Array out
    // ...
  } finally {
    frame.dispose();
  }
}, [native]);
const frameOutput = useFrameOutput({ pixelFormat: 'yuv', onFrame });
```

The [Expo example](example-apps.md) has this in full: the mean brightness of a 3×3 grid over the frame's luma plane, scored by a 25-tree random forest that says where the light is.

## What works in a worklet

- **Sync methods only.** The `*Async` methods resolve their promises on the JS thread, so in a worklet they throw `predictAsync is not available in a worklet; call predict instead`. A worklet is already off the JS thread, so call the sync form.
- **Properties** of the native model: `task`, `classes`, `outputClasses`, `outputNames`, `targets`, `featureNames`, `featureTypes`, `featureCategories`, `optionalFeatures`, `featureNamesOut`, `featureTypesOut`, `steps`, `methods` and `isDisposed`.
- **Raw outputs**, if you call the native model's own methods: `native.predict(rows)` gives class indices into `native.classes` and the others give flat row-major `Float64Array`s. The `worklet*` functions turn these into what `LearnkitModel` gives.
- **Many threads at once.** The JS thread and any number of worklets can call one model at the same time; each call is independent.
- **Disposing.** `model.dispose()` on the JS thread frees the model for every runtime. A worklet's call that started first completes, and later calls throw `model has been disposed`. Capture the model only while it's alive, as `model?.worklet ?? null` in a hook does. `model.worklet` itself throws once the model is disposed.

## Cost

Scoring is as fast in a worklet as on the JS thread: microseconds for a row of a linear model or a small forest (see [Async and threads](async-and-threads.md#how-long-things-take)). Row objects cost more than a `Float64Array` in any runtime, since each value is read by name. In a frame processor called 30 or 60 times a second, prefer a `Float64Array`.
