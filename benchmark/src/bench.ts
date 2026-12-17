/**
 * react-native-learnkit against onnxruntime-react-native on the same
 * scikit-learn pipeline (the example app's churn model: OneHotEncoder,
 * SimpleImputer + StandardScaler, 100-tree random forest), plus the plan's
 * other v0.1 targets: JS-thread blocking during async calls and the load
 * time of a 10 MB model; and v0.7's, one message through a TF-IDF text
 * classifier in under 1 ms.
 */
import { File, Paths } from 'expo-file-system';
import type { InferenceSession, Tensor } from 'onnxruntime-react-native';
import { NativeModules, Platform } from 'react-native';
import {
  loadModel,
  loadModelAsync,
  loadModelFromFile,
  loadModelFromFileAsync,
  type LearnkitModel,
  type Row,
} from 'react-native-learnkit';

import bigForestFile from './models/bigForest.lk.json';
import churnFile from './models/churn.lk.json';
import { churnOnnx } from './models/churnOnnx';
import { testRows } from './models/rows';
import textClassifierFile from './models/textClassifier.lk.json';
import { textRows } from './models/textRows';

declare const performance: { now(): number };
const now = () => performance.now();

/**
 * ONNX Runtime is linked on Android only: on iOS its CocoaPod downloads from
 * download.onnxruntime.ai, whose TLS certificate doesn't match the host name,
 * so `pod install` fails (see the README). Without it the ONNX measures are
 * skipped and the learnkit ones still run.
 */
const onnxAvailable = NativeModules.Onnxruntime != null;
// Required only when linked: importing the package calls its native module's
// install() at once, which throws where the module is missing.
type Onnx = typeof import('onnxruntime-react-native');
declare const require: (id: string) => unknown;
const onnx: Onnx | null = onnxAvailable ? (require('onnxruntime-react-native') as Onnx) : null;
const skipped = (name: string): Measure => ({ name, value: 'skipped', note: `ONNX Runtime isn't linked on ${Platform.OS}` });

export type Measure = { name: string; value: string; note?: string };
export type Section = { title: string; measures: Measure[] };

const ms = (v: number) => `${v.toFixed(v < 10 ? 2 : 1)} ms`;
const us = (v: number) => `${v.toFixed(v < 10 ? 2 : 0)} µs`;

/**
 * Runs `work` and records the longest gap between timer callbacks on the JS
 * thread meanwhile: how long the UI could not respond.
 */
async function withStallMonitor<T>(
  work: () => Promise<T>,
): Promise<{ value: T; totalMs: number; maxStallMs: number; gaps: [number, number][]; gc: string }> {
  let running = true;
  let last = now();
  let maxStall = 0;
  let start = 0;
  // Gaps over a frame: [ms after the call started, length].
  const gaps: [number, number][] = [];
  const tick = () => {
    const t = now();
    maxStall = Math.max(maxStall, t - last);
    if (start > 0 && t - last > 16) gaps.push([last - start, t - last]);
    last = t;
    if (running) setTimeout(tick, 0);
  };
  setTimeout(tick, 0);
  // Let the monitor start before the work.
  await new Promise((r) => setTimeout(r, 20));
  last = now();
  maxStall = 0;
  const gcBefore = gcStats();
  start = now();
  const value = await work();
  const end = now();
  const gcAfter = gcStats();
  const gc = gcBefore && gcAfter
    ? `${gcAfter.count - gcBefore.count} GCs, ${(gcAfter.ms - gcBefore.ms).toFixed(0)} ms in GC`
    : 'no GC stats';
  const totalMs = end - start;
  running = false;
  maxStall = Math.max(maxStall, end - last);
  if (end - last > 16) gaps.push([last - start, end - last]);
  return { value, totalMs, maxStallMs: maxStall, gaps, gc };
}

/** Hermes's garbage collections so far and their total time, where it reports them. */
function gcStats(): { count: number; ms: number } | null {
  const stats = (globalThis as { HermesInternal?: { getInstrumentedStats?: () => Record<string, number> } })
    .HermesInternal?.getInstrumentedStats?.();
  if (!stats || typeof stats.js_numGCs !== 'number') return null;
  return { count: stats.js_numGCs, ms: (stats.js_gcTime ?? 0) * 1000 };
}

/** Where the JS thread stalled: when the call returned, then each gap over a frame. */
function stallPhases(returnedMs: number, r: { totalMs: number; gaps: [number, number][]; gc: string }): string {
  const gaps = r.gaps.map(([at, len]) => `${at.toFixed(0)}+${len.toFixed(0)}`).join(', ') || 'none';
  return `call returned at ${returnedMs.toFixed(1)} ms; settled at ${r.totalMs.toFixed(0)} ms; ${r.gc}; gaps over 16 ms (start+length): ${gaps}`;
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
    feeds[c] = new onnx!.Tensor('int64', x, [n, 1]);
  }
  for (const c of NUMBERS) {
    const x = new Float32Array(n);
    for (let i = 0; i < n; i++) x[i] = (rows[i] as Row)[c] == null ? NaN : ((rows[i] as Row)[c] as number);
    feeds[c] = new onnx!.Tensor('float32', x, [n, 1]);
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

// --- Text (v0.7) ------------------------------------------------------------------

/**
 * The v0.7 target: a TF-IDF + logistic regression classifier (words and word
 * pairs, 20,000 terms, 10 classes) scores one message in under 1 ms on a
 * Pixel 7. Checked against scikit-learn on 1,000 held-out messages first.
 */
async function textMeasures(): Promise<Section> {
  let t = now();
  const model = await loadModelAsync(textClassifierFile);
  const load = now() - t;
  const rows = (textRows.messages as string[]).map((message) => ({ message }));

  const proba = model.predictProba(rows) as number[][];
  let largest = 0;
  (textRows.expected as number[][]).forEach((want, i) =>
    want.forEach((w, j) => {
      largest = Math.max(largest, Math.abs(((proba[i] as number[])[j] as number) - w));
    }),
  );

  // Every message once per round, after a warm-up: the mean over real
  // messages of 5 to 80 words.
  for (let i = 0; i < 200; i++) model.predictProbaOne(rows[i % rows.length] as Row);
  const ROUNDS = 5;
  t = now();
  for (let k = 0; k < ROUNDS; k++) for (const row of rows) model.predictProbaOne(row);
  const perMessage = ((now() - t) * 1000) / (ROUNDS * rows.length);
  // The longest message alone.
  const longest = rows.reduce((a, b) => (b.message.length > a.message.length ? b : a));
  const M = 1000;
  t = now();
  for (let i = 0; i < M; i++) model.predictProbaOne(longest);
  const longestUs = ((now() - t) * 1000) / M;

  t = now();
  model.predictProba(rows);
  const batchSync = now() - t;
  const batchAsync = await withStallMonitor(() => model.predictProbaAsync(rows));
  model.dispose();

  return {
    title: 'Text: TF-IDF + logistic regression, 20,000 terms (target: one message under 1 ms)',
    measures: [
      { name: `Parity with scikit-learn (${rows.length} messages), largest difference`, value: largest.toExponential(1) },
      { name: 'Load (loadModelAsync, imported object)', value: ms(load), note: `${(JSON.stringify(textClassifierFile).length / 1e6).toFixed(1)} MB` },
      { name: 'One message (predictProbaOne), mean', value: us(perMessage), note: `${rows.length} messages × ${ROUNDS}` },
      { name: 'The longest message', value: us(longestUs), note: `${longest.message.split(' ').length} words` },
      { name: `${rows.length} messages, predictProba (sync)`, value: ms(batchSync) },
      { name: `${rows.length} messages, predictProbaAsync`, value: ms(batchAsync.totalMs), note: `JS thread blocked at most ${ms(batchAsync.maxStallMs)}` },
    ],
  };
}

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
  let ort: InferenceSession | null = null;
  let ortLoadMeasure = skipped('ONNX Runtime InferenceSession.create');
  if (onnx) {
    t = now();
    const bytes = base64ToBytes(churnOnnx.base64);
    const decode = now() - t;
    t = now();
    ort = await onnx.InferenceSession.create(bytes);
    ortLoadMeasure = {
      name: 'ONNX Runtime InferenceSession.create',
      value: ms(now() - t),
      note: `plus ${ms(decode)} to decode the bundled bytes`,
    };
  }
  add({
    title: 'Load the churn pipeline (1 MB)',
    measures: [{ name: 'learnkit loadModelAsync', value: ms(lkLoad), note: 'imported .lk.json object' }, ortLoadMeasure],
  });

  // Parity with scikit-learn on 1000 held-out rows.
  const churnIndex = (lk.classes ?? []).indexOf('churn');
  const lkProba = lk.predictProba(rows);
  const ortProba = ort ? ((await ort.run(onnxFeeds(rows), FETCH)).probabilities!.data as Float32Array) : null;
  const width = (lk.classes ?? []).length;
  let lkMax = 0;
  let ortMax = 0;
  let ortRows = 0;
  testRows.expectedChurn.forEach((want: number, i: number) => {
    lkMax = Math.max(lkMax, Math.abs((lkProba[i] as number[])[churnIndex] as number - want));
    if (!ortProba) return;
    const d = Math.abs((ortProba[i * width + churnIndex] as number) - want);
    ortMax = Math.max(ortMax, d);
    if (d > 1e-9) ortRows++;
  });
  add({
    title: `Parity with scikit-learn (${rows.length} rows, churn probability)`,
    measures: [
      { name: 'learnkit, largest difference', value: lkMax.toExponential(1) },
      ortProba
        ? { name: 'ONNX Runtime, largest difference', value: ortMax.toExponential(1), note: `${ortRows} rows differ by more than 1e-9 (float32)` }
        : skipped('ONNX Runtime, largest difference'),
    ],
  });

  // One row, the path a UI takes for live scoring.
  const one = rows[0] as Row;
  for (let i = 0; i < 200; i++) lk.predictProbaOne(one);
  const N = 2000;
  t = now();
  for (let i = 0; i < N; i++) lk.predictProbaOne(one);
  const lkOne = ((now() - t) * 1000) / N;
  const oneMeasures: Measure[] = [{ name: 'learnkit predictProbaOne (sync)', value: us(lkOne) }];
  if (ort) {
    for (let i = 0; i < 20; i++) await ort.run(onnxFeeds([one]), FETCH);
    const M = 500;
    t = now();
    for (let i = 0; i < M; i++) await ort.run(onnxFeeds([one]), FETCH);
    const ortOne = ((now() - t) * 1000) / M;
    oneMeasures.push(
      { name: 'ONNX Runtime session.run (async)', value: us(ortOne), note: 'tensors built per call' },
      { name: 'learnkit is faster by', value: `${(ortOne / lkOne).toFixed(1)}×` },
    );
  } else {
    oneMeasures.push(skipped('ONNX Runtime session.run (async)'));
  }
  add({ title: 'One row through the pipeline', measures: oneMeasures });

  // A batch of 10,000 row objects.
  const batch = repeat(rows, 10_000);
  t = now();
  lk.predictProba(batch);
  const lkBatchSync = now() - t;
  const lkBatchAsync = await withStallMonitor(() => lk.predictProbaAsync(batch));
  const ortSession = ort;
  const ortBatch = ortSession ? await withStallMonitor(() => ortSession.run(onnxFeeds(batch), FETCH)) : null;
  add({
    title: '10,000 rows',
    measures: [
      { name: 'learnkit predictProba (sync)', value: ms(lkBatchSync) },
      { name: 'learnkit predictProbaAsync', value: ms(lkBatchAsync.totalMs), note: `JS thread blocked at most ${ms(lkBatchAsync.maxStallMs)}` },
      ortBatch
        ? { name: 'ONNX Runtime session.run', value: ms(ortBatch.totalMs), note: `JS thread blocked at most ${ms(ortBatch.maxStallMs)}` }
        : skipped('ONNX Runtime session.run'),
    ],
  });

  // JS-thread blocking during async calls on 100,000 rows (target: under one
  // 16 ms frame at any batch size). The idle baseline is the longest gap
  // between timer ticks with no work running.
  const idle = await withStallMonitor(() => new Promise((r) => setTimeout(r, 500)));
  const big = repeat(rows, 100_000);
  let objectsReturned = 0;
  const objects = await withStallMonitor(() => {
    const t0 = now();
    const p = lk.predictProbaAsync(big);
    objectsReturned = now() - t0;
    return p;
  });
  const forest = loadModel(bigForestFile);
  const matrix = new Float64Array(100_000 * forest.featureNames.length).map(() => Math.random() * 4 - 2);
  let returned = 0;
  const typed = await withStallMonitor(() => {
    const t0 = now();
    const p = forest.predictAsync(matrix);
    returned = now() - t0;
    return p;
  });
  const typedReturned = returned;
  const typedProba = await withStallMonitor(() => {
    const t0 = now();
    // The native model's own predictAsync: a Float64Array back, with no
    // shaping into a JavaScript array afterwards.
    const native = forest.worklet as unknown as { predictAsync(m: Float64Array): Promise<Float64Array> };
    const p = native.predictAsync(matrix);
    returned = now() - t0;
    return p;
  });
  add({
    title: 'JS thread during an async call on 100,000 rows (target: under 16 ms)',
    measures: [
      { name: 'idle baseline (no work)', value: ms(idle.maxStallMs) },
      { name: 'churn pipeline, row objects', value: ms(objects.maxStallMs), note: `of ${ms(objects.totalMs)} in all; read on the JS thread 2,500 rows at a time; ${stallPhases(objectsReturned, objects)}` },
      { name: '75-tree forest, Float64Array', value: ms(typed.maxStallMs), note: `of ${ms(typed.totalMs)} in all; ${stallPhases(typedReturned, typed)}` },
      { name: '75-tree forest, Float64Array, native predictAsync (no shaping)', value: ms(typedProba.maxStallMs), note: `of ${ms(typedProba.totalMs)} in all; ${stallPhases(returned, typedProba)}` },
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
  // The same model from a file: native code reads and parses it, so its text
  // never passes through JS. The file is written first and not timed.
  const file = new File(Paths.cache, 'bigForest.lk.json');
  await file.write(text);
  await loadModelFromFileAsync(file.uri).then((m) => m.dispose()); // warm the file cache, as a model kept on disk is
  const fromFile = await withStallMonitor(() => loadModelFromFileAsync(file.uri));
  fromFile.value.dispose();
  t = now();
  loadModelFromFile(file.uri).dispose();
  const syncFile = now() - t;
  add({
    title: `Load a ${(text.length / 1e6).toFixed(1)} MB model (target: under 200 ms)`,
    measures: [
      { name: 'loadModelAsync(string)', value: ms(fromText.totalMs), note: `JS thread blocked at most ${ms(fromText.maxStallMs)}` },
      { name: 'loadModelAsync(imported object)', value: ms(fromObject.totalMs), note: `JS thread blocked at most ${ms(fromObject.maxStallMs)}; JSON.stringify alone takes ${ms(stringify)}` },
      { name: 'loadModel(string), sync', value: ms(syncText) },
      { name: 'loadModelFromFileAsync(path)', value: ms(fromFile.totalMs), note: `JS thread blocked at most ${ms(fromFile.maxStallMs)}` },
      { name: 'loadModelFromFile(path), sync', value: ms(syncFile) },
    ],
  });

  add(await textMeasures());

  lk.dispose();
  await ort?.release();
  console.log(`[learnkit-bench] ${JSON.stringify(sections)}`);
  // Also kept as a file: a release build on a phone doesn't show console.log.
  // Fetch it with `xcrun devicectl device copy from --domain-type appDataContainer ...`.
  await new File(Paths.document, 'learnkit-bench.json').write(
    JSON.stringify({ platform: Platform.OS, version: Platform.Version, sections }),
  );
  return sections;
}
