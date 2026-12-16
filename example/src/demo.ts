/**
 * Everything the example app does with react-native-learnkit, kept free of UI
 * code so it reads as a usage guide.
 */
import {
  loadModelAsync,
  nativeVersion,
  type LearnkitModel,
  type ModelSource,
  type Row,
  type SelfTestResult,
  type TransformValue,
} from 'react-native-learnkit';

import churnFile from './models/churn.lk.json';
import churnFeaturesFile from './models/churnFeatures.lk.json';
import transactionsFile from './models/transactions.lk.json';

// Hermes provides the standard high-resolution clock; React Native's type
// definitions just don't declare it.
declare const performance: { now(): number };

/** Milliseconds from a monotonic clock. */
export function now(): number {
  return performance.now();
}

export function runtimeVersion(): string {
  return nativeVersion();
}

/** A subscriber, keyed by the feature names the pipeline was trained on. */
export type Subscriber = {
  plan: string;
  device: string;
  tenure_months: number;
  /** null = unknown; the pipeline's SimpleImputer fills in the median. */
  monthly_spend: number | null;
  support_tickets: number;
};

export type Transaction = {
  amount: number;
  hour: number;
  km_from_home: number;
};

export type Models = {
  /** OneHotEncoder + SimpleImputer + StandardScaler + 100-tree random forest. */
  churn: LearnkitModel;
  /** The same preprocessing on its own, to show `transform`. */
  churnFeatures: LearnkitModel;
  /** IsolationForest. */
  transactions: LearnkitModel;
};

/** Parses the bundled models on background threads. */
export async function loadDemoModels(): Promise<Models> {
  const [churn, churnFeatures, transactions] = await Promise.all([
    loadModelAsync(churnFile),
    loadModelAsync(churnFeaturesFile),
    loadModelAsync(transactionsFile),
  ]);
  return { churn, churnFeatures, transactions };
}

/** Measures a call in microseconds. */
function timed<T>(fn: () => T): { value: T; micros: number } {
  const start = now();
  const value = fn();
  return { value, micros: (now() - start) * 1000 };
}

/** Probability that a subscriber churns, scored on the JS thread. */
export function scoreSubscriber(model: LearnkitModel, s: Subscriber) {
  const { value, micros } = timed(() => model.predictProbaOne(s));
  const churnIndex = (model.classes ?? []).indexOf('churn');
  return { probability: value[churnIndex] as number, micros };
}

/** The columns the random forest sees for a subscriber (`transform`). */
export function featuresOf(
  model: LearnkitModel,
  s: Subscriber,
): { name: string; value: TransformValue }[] {
  const values = model.transformOne(s);
  return (model.featureNamesOut ?? []).map((name, j) => ({
    name,
    value: values[j] as TransformValue,
  }));
}

/**
 * How unusual a payment is: IsolationForest's score_samples (lower is more
 * unusual) and its predict (-1 for an outlier).
 */
export function checkTransaction(model: LearnkitModel, t: Transaction) {
  return {
    score: model.scoreSamples([t])[0] as number,
    outlier: model.predictOne(t) === -1,
  };
}

// --- Parity -----------------------------------------------------------------

export type ParityResult = {
  name: string;
  result?: SelfTestResult;
  error?: string;
};

// Metro's require.context, which React Native's types don't declare.
type RequireContext = { keys(): string[]; (key: string): unknown };
declare const require: {
  context(dir: string, deep: boolean, filter: RegExp): RequireContext;
};

// The repository's parity fixtures (test/fixtures), bundled by Metro.
const fixtures = require.context('../../test/fixtures', false, /\.lk\.json$/);

/** Every bundled model file with a parity sample: the fixtures and the demo models. */
export function parityFiles(): { name: string; source: ModelSource }[] {
  const files = fixtures.keys().map((key: string) => ({
    name: key.replace(/^\.\//, '').replace(/\.lk\.json$/, ''),
    source: fixtures(key) as ModelSource,
  }));
  return [
    { name: 'demo: churn', source: churnFile },
    { name: 'demo: churn features', source: churnFeaturesFile },
    { name: 'demo: transactions', source: transactionsFile },
    ...files,
  ];
}

/**
 * Loads each file and runs selfTest() off the JS thread: scikit-learn's own
 * outputs, embedded in the file, against this device's.
 */
export async function checkParity(
  onProgress?: (done: number, total: number) => void,
): Promise<ParityResult[]> {
  const files = parityFiles();
  const results: ParityResult[] = [];
  for (const f of files) {
    try {
      const model = await loadModelAsync(f.source);
      results.push({ name: f.name, result: await model.selfTestAsync() });
      model.dispose();
    } catch (e: any) {
      results.push({ name: f.name, error: String(e?.message ?? e) });
    }
    onProgress?.(results.length, files.length);
  }
  const passed = results.filter((r) => r.result?.passed).length;
  // One line a CI job (or a person reading the device log) can look for.
  console.log(`[learnkit-example] parity: ${passed}/${results.length} passed`);
  return results;
}

// --- Benchmark --------------------------------------------------------------

export type BenchmarkResult = {
  rows: number;
  batchMs: number;
  microsPerRow: number;
  singleRowMicros: number;
};

const PLANS = ['free', 'pro', 'team', 'enterprise'];
const DEVICES = ['ios', 'android', 'web'];

function randomSubscribers(n: number): Row[] {
  const rows: Row[] = new Array(n);
  for (let i = 0; i < n; i++) {
    rows[i] = {
      plan: PLANS[Math.floor(Math.random() * PLANS.length)] as string,
      device: DEVICES[Math.floor(Math.random() * DEVICES.length)] as string,
      tenure_months: Math.floor(Math.random() * 60),
      monthly_spend: Math.random() < 0.08 ? null : Math.random() * 200,
      support_tickets: Math.floor(Math.random() * 5),
    };
  }
  return rows;
}

/**
 * Scores a batch through the whole pipeline off the JS thread
 * (predictProbaAsync), then times single rows on the JS thread, the path a UI
 * uses for live scoring.
 */
export async function runBenchmark(
  model: LearnkitModel,
  rows = 100_000,
): Promise<BenchmarkResult> {
  const batch = randomSubscribers(rows);
  const start = now();
  const out = await model.predictProbaAsync(batch);
  const batchMs = now() - start;
  if (out.length !== rows) throw new Error('unexpected output size');

  const singles = 2000;
  const one = batch[0] as Row;
  const t0 = now();
  for (let i = 0; i < singles; i++) model.predictProbaOne(one);
  const singleRowMicros = ((now() - t0) * 1000) / singles;

  return {
    rows,
    batchMs,
    microsPerRow: (batchMs * 1000) / rows,
    singleRowMicros,
  };
}
