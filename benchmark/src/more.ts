/**
 * The measures added before 1.0, none of which the benchmark had: one model
 * per family the library has gained since v0.8, the cost of a call itself,
 * JSON against binary model files, and swapping a model for a new version
 * while the old one keeps answering.
 */
import { Asset } from 'expo-asset';
import { File, Paths } from 'expo-file-system';
import {
  loadModel,
  loadModelAsync,
  loadModelFromFileAsync,
  workletPredictProba,
  type LearnkitModel,
  type Row,
} from 'react-native-learnkit';

import type { Measure, Section } from './bench';
import churnFile from './models/churn.lk.json';
import { familyModels, familyRows } from './models/families';
import { testRows } from './models/rows';

declare const performance: { now(): number };
declare const require: (id: string) => unknown;
const now = () => performance.now();
const ms = (v: number) => `${v.toFixed(v < 10 ? 2 : 1)} ms`;
const us = (v: number) => `${v.toFixed(v < 10 ? 2 : v < 100 ? 1 : 0)} µs`;
const median = (v: number[]) => [...v].sort((a, b) => a - b)[Math.floor(v.length / 2)] as number;

/** Runs `call` in rounds of `n` for about `budgetMs` and gives the best round's µs per call. */
function perCall(call: () => unknown, n: number, budgetMs = 120): number {
  let best = Infinity;
  const until = now() + budgetMs;
  do {
    const t = now();
    for (let i = 0; i < n; i++) call();
    best = Math.min(best, ((now() - t) * 1000) / n);
  } while (now() < until);
  return best;
}

type AnyMethod = (input: unknown) => unknown;
const METHODS: Record<string, [one: string, batch: string]> = {
  predict_proba: ['predictProbaOne', 'predictProba'],
  predict: ['predictOne', 'predict'],
  transform: ['transformOne', 'transform'],
  score_samples: ['scoreSamplesOne', 'scoreSamples'],
};

// --- One model per family ---------------------------------------------------------

/**
 * Each model's main method on the same 16 features: one row object through
 * the wrapper, and 1,000 rows as a Float64Array (per row: the C++ alone,
 * nearly). The difference between the two columns is the cost of the call.
 */
export async function familyMeasures(): Promise<Section> {
  const width = (familyRows[0] as number[]).length;
  const names = Array.from({ length: width }, (_, j) => `f${j}`);
  const rows: Row[] = familyRows.map((r) => Object.fromEntries(names.map((n, j) => [n, r[j] as number])));
  const matrix = Float64Array.from(familyRows.flat());
  const measures: Measure[] = [];
  for (const { name, method, file } of familyModels) {
    let t = now();
    const model = await loadModelAsync(file);
    const load = now() - t;
    const passed = model.selfTest().passed;
    const [oneName, batchName] = METHODS[method] as [string, string];
    const target = model as unknown as Record<string, AnyMethod | undefined>;
    const batch = (target[batchName] as AnyMethod).bind(model);
    const one = target[oneName] ? (target[oneName] as AnyMethod).bind(model) : (row: unknown) => batch([row]);
    // Slow models (a Gaussian process, neighbours) get fewer rows.
    t = now();
    one(rows[0]);
    const first = now() - t;
    const n = first > 2 ? 50 : 1000;
    let i = 0;
    const oneUs = perCall(() => one(rows[i++ % n]), first > 2 ? 5 : 200);
    const sub = matrix.subarray(0, n * width);
    batch(sub);
    const runs: number[] = [];
    for (let k = 0; k < 5; k++) {
      t = now();
      batch(sub);
      runs.push(now() - t);
    }
    const perRow = (Math.min(...runs) * 1000) / n;
    model.dispose();
    measures.push({
      name,
      value: `${us(oneUs)} · ${us(perRow)}`,
      note: `${method}; load ${ms(load)}; selfTest ${passed ? 'passed' : 'FAILED'}`,
    });
    // Let the screen draw between models.
    await new Promise((r) => setTimeout(r, 0));
  }
  return { title: 'One model per family, 16 features: one row object · per row in a 1,000-row Float64Array', measures };
}

// --- What a call costs --------------------------------------------------------------

/** The smallest model there is (16 features, logistic regression), so the time is the call's. */
export async function overheadMeasures(): Promise<Section> {
  const file = (familyModels.find((m) => m.name === 'LogisticRegression') ?? familyModels[0])!.file;
  const model = loadModel(file);
  const width = model.numFeatures;
  const row: Row = Object.fromEntries(model.featureNames.map((n, j) => [n, (familyRows[0] as number[])[j] as number]));
  const typed = Float64Array.from(familyRows[0] as number[]);
  const native = model.worklet as unknown as { predictProba(m: Float64Array | Row[]): Float64Array; predict(m: Float64Array): unknown };
  const thousand = Float64Array.from(familyRows.flat());
  const churn = loadModel(churnFile);
  const churnRow = (testRows.rows as Row[])[0] as Row;
  const measures: Measure[] = [
    { name: 'predictProbaOne(row object)', value: us(perCall(() => model.predictProbaOne(row), 2000)) },
    { name: 'predictOne(row object)', value: us(perCall(() => model.predictOne(row), 2000)) },
    { name: 'predictProba(Float64Array, 1 row)', value: us(perCall(() => model.predictProba(typed), 2000)) },
    { name: 'native predictProba(Float64Array, 1 row), no wrapper', value: us(perCall(() => native.predictProba(typed), 2000)) },
    { name: 'native predictProba([row object]), no wrapper', value: us(perCall(() => native.predictProba([row]), 2000)) },
    { name: 'workletPredictProba(native, Float64Array)', value: us(perCall(() => workletPredictProba(native as never, typed), 2000)) },
    { name: 'per row inside predictProba(Float64Array, 1,000 rows)', value: us(perCall(() => model.predictProba(thousand), 5) / 1000), note: `${width} features` },
    { name: 'a property read (model.numFeatures)', value: us(perCall(() => model.numFeatures, 5000)) },
    { name: 'churn pipeline (2 strings, 3 numbers, 100 trees), predictProbaOne', value: us(perCall(() => churn.predictProbaOne(churnRow), 2000)) },
    { name: 'churn pipeline, predictOne', value: us(perCall(() => churn.predictOne(churnRow), 2000)) },
  ];
  model.dispose();
  churn.dispose();
  return { title: 'What a call costs (logistic regression, 16 features)', measures };
}

// --- JSON against binary files ------------------------------------------------------

async function assetUri(id: unknown): Promise<string> {
  const [asset] = await Asset.loadAsync(id as number);
  return asset!.localUri!;
}

/** The median of 5 loads from a file the system has cached, and the loaded model's first call. */
async function fileLoad(uri: string): Promise<{ load: number; all: number[] }> {
  (await loadModelFromFileAsync(uri)).dispose();
  const all: number[] = [];
  for (let i = 0; i < 5; i++) {
    const t = now();
    const m = await loadModelFromFileAsync(uri);
    all.push(now() - t);
    m.dispose();
  }
  return { load: median(all), all };
}

export async function binaryMeasures(): Promise<Section> {
  const files: [string, unknown][] = [
    ['75-tree forest, JSON (10.5 MB)', require('../assets/models/bigForestJson.lkmodel')],
    ['75-tree forest, packed JSON (9.8 MB)', require('../assets/models/bigForestPacked.lkmodel')],
    ['75-tree forest, binary .lkb (6.4 MB)', require('../assets/models/bigForestBinary.lkb')],
    ['150,000 neighbours, packed JSON (51.5 MB)', require('../assets/models/bigNeighbors.lkmodel')],
    ['150,000 neighbours, binary .lkb (38.6 MB)', require('../assets/models/bigNeighborsBinary.lkb')],
  ];
  const measures: Measure[] = [];
  for (const [name, id] of files) {
    const r = await fileLoad(await assetUri(id));
    measures.push({ name, value: ms(r.load), note: r.all.map((v) => v.toFixed(0)).join(', ') });
  }
  return { title: 'Load from a file: JSON, packed JSON, binary (loadModelFromFileAsync, median of 5)', measures };
}

// --- Swapping a model in --------------------------------------------------------------

/**
 * An app serving predictions gets a new version of its model: it loads the
 * new one while the old one keeps answering, switches, and disposes of the
 * old one. `serve` scores a row on every timer tick with whatever model is
 * current, and records the slowest call and the longest gap between ticks.
 */
async function swap(
  name: string,
  first: () => Promise<LearnkitModel>,
  next: () => Promise<LearnkitModel>,
  row: Row | Float64Array,
): Promise<Measure[]> {
  let current = await first();
  const score = () => (row instanceof Float64Array ? current.predict(row) : current.predictOne(row));
  for (let i = 0; i < 50; i++) score();
  const idleCall = perCall(score, 200, 60);

  let serving = true;
  let slowest = 0;
  let longestGap = 0;
  let calls = 0;
  let last = now();
  const tick = () => {
    if (!serving) return;
    const t = now();
    longestGap = Math.max(longestGap, t - last);
    score();
    slowest = Math.max(slowest, now() - t);
    calls++;
    last = now();
    if (serving) setTimeout(tick, 0);
  };
  setTimeout(tick, 0);
  await new Promise((r) => setTimeout(r, 100));
  const idleGap = longestGap;
  slowest = 0;
  longestGap = 0;
  calls = 0;

  let t = now();
  const fresh = await next();
  const load = now() - t;
  t = now();
  const old = current;
  current = fresh; // the switch: one assignment
  old.dispose();
  const dispose = now() - t;
  t = now();
  score();
  const firstCall = now() - t;
  await new Promise((r) => setTimeout(r, 50));
  serving = false;
  current.dispose();
  return [
    { name: `${name}: the new model ready after`, value: ms(load), note: `${calls} calls answered by the old model meanwhile` },
    { name: `${name}: slowest call while loading`, value: us(slowest * 1000), note: `${us(idleCall)} with nothing loading` },
    { name: `${name}: longest JS-thread gap while loading`, value: ms(longestGap), note: `${ms(idleGap)} before the load` },
    { name: `${name}: switch and dispose of the old model`, value: us(dispose * 1000) },
    { name: `${name}: first call on the new model`, value: us(firstCall * 1000) },
  ];
}

export async function swapMeasures(): Promise<Section> {
  const churnRow = (testRows.rows as Row[])[0] as Row;
  const churnText = JSON.stringify(churnFile);
  const churnOnDisk = new File(Paths.cache, 'churn-v2.lk.json');
  await churnOnDisk.write(churnText);
  const forestJson = await assetUri(require('../assets/models/bigForestJson.lkmodel'));
  const forestBinary = await assetUri(require('../assets/models/bigForestBinary.lkb'));
  const forestRow = new Float64Array(8).map(() => Math.random() * 4 - 2);
  const measures = [
    ...(await swap('1 MB pipeline, downloaded text', () => loadModelAsync(churnFile), () => loadModelAsync(churnText), churnRow)),
    ...(await swap('1 MB pipeline, file', () => loadModelAsync(churnFile), () => loadModelFromFileAsync(churnOnDisk.uri), churnRow)),
    ...(await swap('10 MB forest, JSON file', () => loadModelFromFileAsync(forestJson), () => loadModelFromFileAsync(forestJson), forestRow)),
    ...(await swap('10 MB forest, binary file', () => loadModelFromFileAsync(forestBinary), () => loadModelFromFileAsync(forestBinary), forestRow)),
  ];
  // Many swaps in a row: does memory come back? Time only; a leak shows as a crash or a slowdown.
  const t = now();
  let m = await loadModelFromFileAsync(forestBinary);
  for (let i = 0; i < 20; i++) {
    const fresh = await loadModelFromFileAsync(forestBinary);
    m.dispose();
    m = fresh;
  }
  m.dispose();
  measures.push({ name: '20 swaps of the 10 MB forest (binary), one after another', value: ms(now() - t), note: `${ms((now() - t) / 20)} each` });
  return { title: 'Swapping a model in while the old one keeps answering', measures };
}
