/**
 * react-native-learnkit against onnxruntime-react-native on the same
 * scikit-learn pipeline (the example app's churn model: OneHotEncoder,
 * SimpleImputer + StandardScaler, 100-tree random forest), plus the plan's
 * other v0.1 targets: JS-thread blocking during async calls and the load
 * time of a 10 MB model.
 */
import { InferenceSession, Tensor } from 'onnxruntime-react-native';
import { loadModel, loadModelAsync, type LearnkitModel, type Row } from 'react-native-learnkit';

import bigForestFile from './models/bigForest.lk.json';
import churnFile from './models/churn.lk.json';
import { churnOnnx } from './models/churnOnnx';
import { testRows } from './models/rows';

declare const performance: { now(): number };
const now = () => performance.now();

export type Measure = { name: string; value: string; note?: string };
export type Section = { title: string; measures: Measure[] };

const ms = (v: number) => `${v.toFixed(v < 10 ? 2 : 1)} ms`;
const us = (v: number) => `${v.toFixed(v < 10 ? 2 : 0)} µs`;

/**
 * Runs `work` and records the longest gap between timer callbacks on the JS
 * thread meanwhile: how long the UI could not respond.
 */
async function withStallMonitor<T>(work: () => Promise<T>): Promise<{ value: T; totalMs: number; maxStallMs: number }> {
  let running = true;
  let last = now();
  let maxStall = 0;
  const tick = () => {
    const t = now();
    maxStall = Math.max(maxStall, t - last);
    last = t;
    if (running) setTimeout(tick, 0);
  };
  setTimeout(tick, 0);
  // Let the monitor start before the work.
  await new Promise((r) => setTimeout(r, 20));
  last = now();
  maxStall = 0;
  const start = now();
  const value = await work();
  const totalMs = now() - start;
  running = false;
  maxStall = Math.max(maxStall, now() - last);
  return { value, totalMs, maxStallMs: maxStall };
}

// --- ONNX Runtime input -------------------------------------------------------

const NUMBERS = ['tenure_months', 'monthly_spend', 'support_tickets'] as const;
/**
 * Fetch only the probabilities: the label output is a string tensor (the
 * classes are strings), and onnxruntime-react-native can't move strings.
 */
const FETCH = ['probabilities'];
/** string → code maps for the category inputs (see scripts/build_models.py). */
const CODES = Object.fromEntries(
  Object.entries(churnOnnx.categories).map(([c, values]) => [c, new Map(values.map((v, i) => [v, BigInt(i)]))]),
) as Record<string, Map<string, bigint>>;

/**
 * One tensor per column, as skl2onnx's pipeline expects. Categories become
 * int64 codes, since onnxruntime-react-native can't take string tensors;
 * null → NaN.
 */
function onnxFeeds(rows: ReadonlyArray<Row>): Record<string, Tensor> {
  const n = rows.length;
  const feeds: Record<string, Tensor> = {};
  for (const [c, codes] of Object.entries(CODES)) {
    const x = new BigInt64Array(n);
    for (let i = 0; i < n; i++) x[i] = codes.get((rows[i] as Row)[c] as string) ?? -1n;
    feeds[c] = new Tensor('int64', x, [n, 1]);
  }
  for (const c of NUMBERS) {
    const x = new Float32Array(n);
    for (let i = 0; i < n; i++) x[i] = (rows[i] as Row)[c] == null ? NaN : ((rows[i] as Row)[c] as number);
    feeds[c] = new Tensor('float32', x, [n, 1]);
  }
  return feeds;
}

function base64ToBytes(b64: string): Uint8Array {
  const bin = atob(b64);
  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
  return out;
}

const repeat = <T,>(items: ReadonlyArray<T>, n: number): T[] =>
  Array.from({ length: n }, (_, i) => items[i % items.length] as T);

// --- The benchmark ---------------------------------------------------------------

export async function runBenchmark(onSection: (s: Section) => void): Promise<Section[]> {
  const sections: Section[] = [];
  const add = (s: Section) => {
    sections.push(s);
    onSection(s);
  };
  const rows = testRows.rows as Row[];

  // Loading the churn pipeline.
  let t = now();
  const lk: LearnkitModel = await loadModelAsync(churnFile);
  const lkLoad = now() - t;
  t = now();
  const bytes = base64ToBytes(churnOnnx.base64);
  const decode = now() - t;
  t = now();
  const ort = await InferenceSession.create(bytes);
  const ortLoad = now() - t;
  add({
    title: 'Load the churn pipeline (1 MB)',
    measures: [
      { name: 'learnkit loadModelAsync', value: ms(lkLoad), note: 'imported .lk.json object' },
      { name: 'ONNX Runtime InferenceSession.create', value: ms(ortLoad), note: `plus ${ms(decode)} to decode the bundled bytes` },
    ],
  });

  // Parity with scikit-learn on 1000 held-out rows.
  const churnIndex = (lk.classes ?? []).indexOf('churn');
  const lkProba = lk.predictProba(rows);
  const out = await ort.run(onnxFeeds(rows), FETCH);
  const ortProba = out.probabilities!.data as Float32Array;
  const width = (lk.classes ?? []).length;
  let lkMax = 0;
  let ortMax = 0;
  let ortRows = 0;
  testRows.expectedChurn.forEach((want: number, i: number) => {
    lkMax = Math.max(lkMax, Math.abs((lkProba[i] as number[])[churnIndex] as number - want));
    const d = Math.abs((ortProba[i * width + churnIndex] as number) - want);
    ortMax = Math.max(ortMax, d);
    if (d > 1e-9) ortRows++;
  });
  add({
    title: `Parity with scikit-learn (${rows.length} rows, churn probability)`,
    measures: [
      { name: 'learnkit, largest difference', value: lkMax.toExponential(1) },
      { name: 'ONNX Runtime, largest difference', value: ortMax.toExponential(1), note: `${ortRows} rows differ by more than 1e-9 (float32)` },
    ],
  });

  // One row, the path a UI takes for live scoring.
  const one = rows[0] as Row;
  for (let i = 0; i < 200; i++) lk.predictProbaOne(one);
  const N = 2000;
  t = now();
  for (let i = 0; i < N; i++) lk.predictProbaOne(one);
  const lkOne = ((now() - t) * 1000) / N;
  for (let i = 0; i < 20; i++) await ort.run(onnxFeeds([one]), FETCH);
  const M = 500;
  t = now();
  for (let i = 0; i < M; i++) await ort.run(onnxFeeds([one]), FETCH);
  const ortOne = ((now() - t) * 1000) / M;
  add({
    title: 'One row through the pipeline',
    measures: [
      { name: 'learnkit predictProbaOne (sync)', value: us(lkOne) },
      { name: 'ONNX Runtime session.run (async)', value: us(ortOne), note: 'tensors built per call' },
      { name: 'learnkit is faster by', value: `${(ortOne / lkOne).toFixed(1)}×` },
    ],
  });

  // A batch of 10,000 row objects.
  const batch = repeat(rows, 10_000);
  t = now();
  lk.predictProba(batch);
  const lkBatchSync = now() - t;
  const lkBatchAsync = await withStallMonitor(() => lk.predictProbaAsync(batch));
  const ortBatch = await withStallMonitor(() => ort.run(onnxFeeds(batch), FETCH));
  add({
    title: '10,000 rows',
    measures: [
      { name: 'learnkit predictProba (sync)', value: ms(lkBatchSync) },
      { name: 'learnkit predictProbaAsync', value: ms(lkBatchAsync.totalMs), note: `JS thread blocked at most ${ms(lkBatchAsync.maxStallMs)}` },
      { name: 'ONNX Runtime session.run', value: ms(ortBatch.totalMs), note: `JS thread blocked at most ${ms(ortBatch.maxStallMs)}` },
    ],
  });

  // JS-thread blocking during async calls on 100,000 rows (target: under one
  // 16 ms frame at any batch size). The idle baseline is the longest gap
  // between timer ticks with no work running.
  const idle = await withStallMonitor(() => new Promise((r) => setTimeout(r, 500)));
  const big = repeat(rows, 100_000);
  const objects = await withStallMonitor(() => lk.predictProbaAsync(big));
  const forest = loadModel(bigForestFile);
  const matrix = new Float64Array(100_000 * forest.featureNames.length).map(() => Math.random() * 4 - 2);
  const typed = await withStallMonitor(() => forest.predictAsync(matrix));
  add({
    title: 'JS thread during an async call on 100,000 rows (target: under 16 ms)',
    measures: [
      { name: 'idle baseline (no work)', value: ms(idle.maxStallMs) },
      { name: 'churn pipeline, row objects', value: ms(objects.maxStallMs), note: `of ${ms(objects.totalMs)} in all; read on the JS thread 10,000 rows at a time` },
      { name: '75-tree forest, Float64Array', value: ms(typed.maxStallMs), note: `of ${ms(typed.totalMs)} in all; the array is copied on the JS thread` },
    ],
  });
  forest.dispose();

  // Loading a 10 MB model (target: under 200 ms).
  t = now();
  const text = JSON.stringify(bigForestFile);
  const stringify = now() - t;
  const fromText = await withStallMonitor(() => loadModelAsync(text));
  fromText.value.dispose();
  const fromObject = await withStallMonitor(() => loadModelAsync(bigForestFile));
  fromObject.value.dispose();
  t = now();
  loadModel(text).dispose();
  const syncText = now() - t;
  add({
    title: `Load a ${(text.length / 1e6).toFixed(1)} MB model (target: under 200 ms)`,
    measures: [
      { name: 'loadModelAsync(string)', value: ms(fromText.totalMs), note: `JS thread blocked at most ${ms(fromText.maxStallMs)}` },
      { name: 'loadModelAsync(imported object)', value: ms(fromObject.totalMs), note: `JS thread blocked at most ${ms(fromObject.maxStallMs)}; JSON.stringify alone takes ${ms(stringify)}` },
      { name: 'loadModel(string), sync', value: ms(syncText) },
    ],
  });

  lk.dispose();
  await ort.release();
  console.log(`[learnkit-bench] ${JSON.stringify(sections)}`);
  return sections;
}
