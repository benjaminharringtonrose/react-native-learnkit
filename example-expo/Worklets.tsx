/**
 * Models in worklets: a launch check that runs the worklet* functions on
 * Reanimated's UI runtime and on a worker runtime and compares them with the
 * JS thread, then two demos: a swipe classifier in a gesture callback, and a
 * light-direction classifier in a VisionCamera frame processor.
 */
import { useCallback, useState } from 'react';
import { Pressable, StyleSheet, View } from 'react-native';
import { Text, colors } from './theme';
import { GestureDetector, usePanGesture } from 'react-native-gesture-handler';
import {
  loadModel,
  workletDecisionFunction,
  workletPredict,
  workletPredictProba,
  workletTransform,
  type LearnkitModel,
  type Rows,
  type WorkletModel,
} from 'react-native-learnkit';
import { Camera, useCameraDevice, useCameraPermission, useFrameOutput, type Frame } from 'react-native-vision-camera';
import {
  createWorkletRuntime,
  isUIRuntime,
  isWorkerRuntime,
  runOnRuntimeAsync,
  runOnUIAsync,
  scheduleOnRN,
} from 'react-native-worklets';

import churnFile from '../test/fixtures/column_transformer_logistic.lk.json';
import stringsFile from '../test/fixtures/simple_imputer_strings.lk.json';
import lightFile from './models/light.lk.json';
import swipeFile from './models/swipe.lk.json';

// --- Launch check ------------------------------------------------------------

export type WorkletChecks = { results: { name: string; ok: boolean; detail: string }[] };

type Method = 'predict' | 'predictProba' | 'decisionFunction' | 'transform';

// The JS thread's answer, as text.
function onJsThread(model: LearnkitModel, method: Method, rows: Rows): string {
  const out = (model[method] as (r: Rows) => unknown)(rows);
  return JSON.stringify(out instanceof Float64Array ? Array.from(out) : out);
}

// The same call inside a worklet, with where it ran.
function inWorklet(model: WorkletModel, method: Method, rows: Rows): string {
  'worklet';
  let out: unknown;
  if (method === 'predict') out = workletPredict(model, rows);
  else if (method === 'predictProba') out = workletPredictProba(model, rows);
  else if (method === 'decisionFunction') out = workletDecisionFunction(model, rows);
  else out = workletTransform(model, rows);
  const where = isUIRuntime() ? 'ui' : isWorkerRuntime() ? 'worker' : 'other';
  return JSON.stringify([where, out instanceof Float64Array ? Array.from(out) : out]);
}

function asyncRefused(model: WorkletModel): string {
  'worklet';
  try {
    (model as unknown as { predictAsync(r: Rows): unknown }).predictAsync([]);
    return 'no error';
  } catch (e) {
    return String((e as Error).message);
  }
}

export async function checkWorklets(): Promise<WorkletChecks> {
  const results: WorkletChecks['results'] = [];
  const worker = createWorkletRuntime({ name: 'learnkit-check' });
  const models = {
    swipe: loadModel(swipeFile),
    light: loadModel(lightFile),
    churn: loadModel(churnFile),
    strings: loadModel(stringsFile),
  };
  const sample = (file: { sample?: unknown }) => (file.sample as { inputs: Rows }).inputs;
  const lightRows = sample(lightFile) as ReadonlyArray<Record<string, number>>;
  const lightMatrix = new Float64Array(lightRows.flatMap(r => models.light.featureNames.map(n => r[n] as number)));

  const cases: [string, keyof typeof models, Method, Rows, 'ui' | 'worker'][] = [
    ['swipe labels (UI runtime)', 'swipe', 'predict', sample(swipeFile), 'ui'],
    ['swipe probabilities (worker runtime)', 'swipe', 'predictProba', sample(swipeFile), 'worker'],
    ['forest on a Float64Array (worker runtime)', 'light', 'predictProba', lightMatrix, 'worker'],
    ['forest labels on a Float64Array (UI runtime)', 'light', 'predict', lightMatrix, 'ui'],
    ['category strings in (UI runtime)', 'churn', 'predictProba', sample(churnFile), 'ui'],
    ['decision function (worker runtime)', 'churn', 'decisionFunction', sample(churnFile), 'worker'],
    ['category strings out (UI runtime)', 'strings', 'transform', sample(stringsFile), 'ui'],
  ];
  for (const [name, key, method, rows, where] of cases) {
    try {
      const model = models[key];
      const want = JSON.stringify([where, JSON.parse(onJsThread(model, method, rows))]);
      const got =
        where === 'ui'
          ? await runOnUIAsync(inWorklet, model.worklet, method, rows)
          : await runOnRuntimeAsync(worker, inWorklet, model.worklet, method, rows);
      results.push({ name, ok: got === want, detail: got === want ? 'same values' : `got ${got.slice(0, 120)}` });
    } catch (e: any) {
      results.push({ name, ok: false, detail: String(e?.message ?? e) });
    }
  }
  try {
    const message = await runOnUIAsync(asyncRefused, models.swipe.worklet);
    const ok = message.includes('predictAsync is not available in a worklet');
    results.push({ name: 'async methods refused in a worklet', ok, detail: message });
  } catch (e: any) {
    results.push({ name: 'async methods refused in a worklet', ok: false, detail: String(e?.message ?? e) });
  }
  Object.values(models).forEach(m => m.dispose());

  const passed = results.filter(r => r.ok).length;
  console.log(`[learnkit-expo] worklets: ${passed}/${results.length} passed`);
  for (const r of results) if (!r.ok) console.log(`[learnkit-expo] worklet check failed: ${r.name}: ${r.detail}`);
  return { results };
}

// --- Swipe demo: a gesture callback on the UI thread ---------------------------

export function SwipeDemo({ model }: { model: LearnkitModel | null }) {
  const [last, setLast] = useState('Swipe in the box (a short drag is a tap)');
  const native = model?.worklet ?? null;
  const pan = usePanGesture({
    // Activate on the slightest move, so a short tap is scored too.
    minDistance: 1,
    onDeactivate: e => {
      'worklet';
      if (native === null) return;
      const row = { translationX: e.translationX, translationY: e.translationY, velocityX: e.velocityX, velocityY: e.velocityY };
      const label = workletPredict(native, [row])[0];
      const proba = workletPredictProba(native, [row])[0] as number[];
      const sure = Math.round(Math.max(...proba) * 100);
      scheduleOnRN(setLast, `${String(label)} (${sure}%), scored on the ${isUIRuntime() ? 'UI' : 'JS'} thread`);
    },
  });
  return (
    <View style={styles.card}>
      <Text style={styles.cardTitle}>Gesture callback</Text>
      <GestureDetector gesture={pan}>
        <View style={styles.pad}>
          <Text style={styles.padText}>{model ? last : 'loading…'}</Text>
        </View>
      </GestureDetector>
    </View>
  );
}

// --- Camera demo: a VisionCamera frame processor --------------------------------

// Mean brightness of a 3x3 grid over the frame's luma (Y) plane, in the
// model's feature order: top_left, top_center, ..., bottom_right.
function lightFeatures(frame: Frame): Float64Array | null {
  'worklet';
  if (!frame.isPlanar) return null;
  const plane = frame.getPlanes()[0];
  if (plane === undefined) return null;
  const bytes = new Uint8Array(plane.getPixelBuffer());
  const { width, height, bytesPerRow } = plane;
  const sums = new Float64Array(9);
  const counts = new Float64Array(9);
  for (let y = 0; y < height; y += 4) {
    const row = Math.min(2, Math.floor((y * 3) / height));
    for (let x = 0; x < width; x += 4) {
      const cell = row * 3 + Math.min(2, Math.floor((x * 3) / width));
      sums[cell] = (sums[cell] as number) + (bytes[y * bytesPerRow + x] as number);
      counts[cell] = (counts[cell] as number) + 1;
    }
  }
  for (let i = 0; i < 9; i++) sums[i] = (sums[i] as number) / Math.max(1, counts[i] as number);
  return sums;
}

export function LightDemo({ model }: { model: LearnkitModel | null }) {
  const [on, setOn] = useState(false);
  const [label, setLabel] = useState('');
  const device = useCameraDevice('back');
  const { hasPermission, requestPermission } = useCameraPermission();
  const native = model?.worklet ?? null;

  const onFrame = useCallback(
    (frame: Frame) => {
      'worklet';
      try {
        const features = native === null ? null : lightFeatures(frame);
        if (native !== null && features !== null) {
          const proba = workletPredictProba(native, features);
          let best = 0;
          for (let i = 1; i < proba.length; i++) if ((proba[i] as number) > (proba[best] as number)) best = i;
          const classes = native.classes ?? [];
          scheduleOnRN(setLabel, `${String(classes[best])} (${Math.round((proba[best] as number) * 10) * 10}%)`);
        }
      } finally {
        frame.dispose();
      }
    },
    [native],
  );
  const frameOutput = useFrameOutput({
    pixelFormat: 'yuv',
    targetResolution: { width: 640, height: 480 },
    enablePhysicalBufferRotation: true,
    onFrame,
  });

  let body;
  if (!on) body = null;
  else if (device === undefined) body = <Text>No camera on this device (a simulator has none).</Text>;
  else if (!hasPermission) body = <Text>Waiting for camera permission…</Text>;
  else
    body = (
      <>
        <View style={styles.camera}>
          <Camera style={styles.fill} device={device} isActive outputs={[frameOutput]} />
        </View>
        <Text style={styles.padText}>Light: {label || 'scoring…'}</Text>
      </>
    );
  return (
    <View style={styles.card}>
      <Text style={styles.cardTitle}>Frame processor</Text>
      <Text>Where is the light? Point the camera at a lamp or a window, left, centre or right.</Text>
      <Pressable
        style={styles.button}
        onPress={async () => {
          if (!on && !hasPermission) await requestPermission();
          setOn(!on);
        }}>
        <Text style={styles.buttonText}>{on ? 'Stop camera' : 'Start camera'}</Text>
      </Pressable>
      {body}
    </View>
  );
}

const styles = StyleSheet.create({
  card: { backgroundColor: colors.card, borderWidth: StyleSheet.hairlineWidth, borderColor: colors.border, borderRadius: 12, padding: 14, gap: 8 },
  cardTitle: { fontSize: 17, fontWeight: '700' },
  pad: { height: 180, borderRadius: 10, backgroundColor: colors.raised, alignItems: 'center', justifyContent: 'center' },
  padText: { fontSize: 16, fontWeight: '600', textAlign: 'center' },
  camera: { height: 260, borderRadius: 10, overflow: 'hidden' },
  fill: { flex: 1 },
  button: { backgroundColor: colors.accent, borderRadius: 8, padding: 10, alignItems: 'center' },
  buttonText: { color: colors.onAccent, fontWeight: '700' },
});
