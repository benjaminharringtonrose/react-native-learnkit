/**
 * react-native-learnkit example: scikit-learn pipelines running on device
 * over JSI.
 */
import React, { useEffect, useMemo, useState } from 'react';
import {
  ActivityIndicator,
  Linking,
  Platform,
  ScrollView,
  Settings,
  StatusBar,
  StyleSheet,
  Text,
  View,
} from 'react-native';
import { SafeAreaProvider, SafeAreaView } from 'react-native-safe-area-context';

import {
  Button,
  Card,
  Chip,
  ProbabilityBar,
  Stat,
  Stepper,
  colors,
  mono,
} from './src/components/ui';
import {
  checkParity,
  checkTransaction,
  featuresOf,
  loadDemoModels,
  now,
  runBenchmark,
  runtimeVersion,
  scoreSubscriber,
  type BenchmarkResult,
  type Models,
  type ParityResult,
  type Subscriber,
  type Transaction,
} from './src/demo';

export default function App() {
  return (
    <SafeAreaProvider>
      <StatusBar barStyle="light-content" />
      <SafeAreaView style={styles.safe} edges={['top', 'left', 'right']}>
        <Demo />
      </SafeAreaView>
    </SafeAreaProvider>
  );
}

// Opens the app on the parity check and runs it: a hook for CI, which can't
// tap. iOS: `xcrun simctl launch <device> <bundle id> -LearnkitParity YES`
// (a launch argument becomes a user default). Android, or any app with the
// link: learnkitexample://parity (`adb shell am start -d ...`).
function useParityLink(): boolean {
  const [parity, setParity] = useState(
    () => Platform.OS === 'ios' && Boolean(Settings.get('LearnkitParity')),
  );
  useEffect(() => {
    const check = (url: string | null | undefined) => {
      if (url?.startsWith('learnkitexample://parity')) setParity(true);
    };
    Linking.getInitialURL().then(check);
    const sub = Linking.addEventListener('url', e => check(e.url));
    return () => sub.remove();
  }, []);
  return parity;
}

function Demo() {
  const parityLink = useParityLink();
  const [models, setModels] = useState<Models | null>(null);
  const [loadMs, setLoadMs] = useState(0);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    const start = now();
    loadDemoModels()
      .then(m => {
        setLoadMs(now() - start);
        setModels(m);
      })
      .catch(e => setError(String(e?.message ?? e)));
  }, []);

  return (
    <ScrollView contentContainerStyle={styles.content}>
      <Text style={styles.title}>
        react-native-<Text style={styles.titleAccent}>learnkit</Text>
      </Text>
      <Text style={styles.subtitle}>scikit-learn pipelines on device, over JSI</Text>

      {error ? (
        <Card title="Failed to load models">
          <Text style={styles.error}>{error}</Text>
        </Card>
      ) : !models ? (
        <ActivityIndicator style={styles.loading} color={colors.accent} />
      ) : (
        <>
          <Text style={styles.meta}>
            runtime {runtimeVersion()} · models exported from scikit-learn{' '}
            {models.churn.sklearnVersion} · parsed in {loadMs.toFixed(1)} ms
          </Text>
          {parityLink ? <ParityCard autoRun /> : null}
          <ChurnCard models={models} />
          <TransactionCard models={models} />
          {parityLink ? null : <ParityCard />}
          <BenchmarkCard models={models} />
        </>
      )}
    </ScrollView>
  );
}

// ---------------------------------------------------------------------------
// Churn: a Pipeline with a ColumnTransformer and a random forest
// ---------------------------------------------------------------------------

const DEFAULT_SUBSCRIBER: Subscriber = {
  plan: 'pro',
  device: 'ios',
  tenure_months: 6,
  monthly_spend: 14,
  support_tickets: 2,
};

function riskBand(p: number) {
  if (p < 0.3) return { label: 'Likely to stay', color: colors.good };
  if (p < 0.6) return { label: 'At risk', color: colors.warn };
  return { label: 'Likely to churn', color: colors.bad };
}

function ChurnCard({ models }: { models: Models }) {
  const [s, setS] = useState<Subscriber>(DEFAULT_SUBSCRIBER);
  const [showFeatures, setShowFeatures] = useState(false);
  // Scoring is synchronous and takes microseconds, so it runs on every render.
  const { probability, micros } = useMemo(
    () => scoreSubscriber(models.churn, s),
    [models, s],
  );
  const band = riskBand(probability);
  const set =
    <K extends keyof Subscriber>(key: K) =>
    (v: Subscriber[K]) =>
      setS(prev => ({ ...prev, [key]: v }));
  // The strings each category feature knows, from the model file.
  const categories = models.churn.featureCategories;

  return (
    <Card title="Churn" subtitle={models.churn.steps.join(' → ')}>
      <ProbabilityBar
        label={`Probability of churn · ${band.label}`}
        value={probability}
        color={band.color}
      />
      <Text style={styles.latency}>
        scored in {micros.toFixed(0)} µs on the JS thread
      </Text>

      <Text style={styles.label}>Plan</Text>
      <View style={styles.row}>
        {(categories.plan ?? []).map(plan => (
          <Chip
            key={plan}
            title={plan}
            active={s.plan === plan}
            onPress={() => set('plan')(plan)}
          />
        ))}
      </View>
      <Text style={styles.label}>Device</Text>
      <View style={styles.row}>
        {(categories.device ?? []).map(device => (
          <Chip
            key={device}
            title={device}
            active={s.device === device}
            onPress={() => set('device')(device)}
          />
        ))}
        <Chip
          title="watch (unseen)"
          active={s.device === 'watch'}
          onPress={() => set('device')('watch')}
        />
      </View>
      <Stepper
        label="Tenure"
        value={s.tenure_months}
        step={1}
        min={0}
        max={72}
        unit=" mo"
        onChange={set('tenure_months')}
      />
      <Stepper
        label="Monthly spend"
        value={s.monthly_spend}
        step={5}
        min={0}
        max={250}
        unit=" $"
        onChange={set('monthly_spend')}
      />
      <Stepper
        label="Support tickets"
        value={s.support_tickets}
        step={1}
        min={0}
        max={10}
        onChange={set('support_tickets')}
      />
      <View style={styles.row}>
        <Chip
          title={s.monthly_spend === null ? 'Spend: unknown' : 'Mark spend unknown'}
          active={s.monthly_spend === null}
          onPress={() =>
            set('monthly_spend')(s.monthly_spend === null ? 14 : null)
          }
        />
        <Chip title="Reset" onPress={() => setS(DEFAULT_SUBSCRIBER)} />
        <Chip
          title={showFeatures ? 'Hide features' : 'Show features'}
          active={showFeatures}
          onPress={() => setShowFeatures(v => !v)}
        />
      </View>
      <Text style={styles.note}>
        Rows are plain objects with strings for categories. Unknown spend is
        null, which the pipeline's SimpleImputer fills; an unseen device is
        ignored by the OneHotEncoder (handle_unknown="ignore"), as in Python.
      </Text>
      {showFeatures ? <Features models={models} subscriber={s} /> : null}
    </Card>
  );
}

// What the random forest sees: the ColumnTransformer's transform.
function Features({ models, subscriber }: { models: Models; subscriber: Subscriber }) {
  const features = featuresOf(models.churnFeatures, subscriber);
  return (
    <View style={styles.features}>
      <Text style={styles.label}>transform() · what the forest sees</Text>
      {features.map(f => (
        <View key={f.name} style={styles.featureRow}>
          <Text style={styles.featureName}>{f.name}</Text>
          <Text style={styles.featureValue}>
            {typeof f.value === 'number' ? f.value.toFixed(3) : String(f.value)}
          </Text>
        </View>
      ))}
    </View>
  );
}

// ---------------------------------------------------------------------------
// Transactions: IsolationForest
// ---------------------------------------------------------------------------

const TRANSACTION_PRESETS: Record<string, Transaction> = {
  coffee: { amount: 4.5, hour: 8.5, km_from_home: 1.2 },
  groceries: { amount: 62, hour: 18, km_from_home: 3.5 },
  'odd one': { amount: 900, hour: 3, km_from_home: 850 },
};

function TransactionCard({ models }: { models: Models }) {
  const [t, setT] = useState<Transaction>(TRANSACTION_PRESETS.groceries as Transaction);
  const { score, outlier } = useMemo(
    () => checkTransaction(models.transactions, t),
    [models, t],
  );
  const set = (key: keyof Transaction) => (v: number) =>
    setT(prev => ({ ...prev, [key]: v }));

  return (
    <Card
      title="Unusual payments"
      subtitle="IsolationForest · scoreSamples and predict"
    >
      <View style={styles.row}>
        {Object.keys(TRANSACTION_PRESETS).map(name => (
          <Chip
            key={name}
            title={name}
            onPress={() => setT(TRANSACTION_PRESETS[name] as Transaction)}
          />
        ))}
      </View>
      <View style={[styles.row, styles.stats]}>
        <Stat label="score_samples" value={score.toFixed(3)} />
        <Stat label="predict" value={outlier ? 'outlier (-1)' : 'normal (1)'} />
      </View>
      <Stepper
        label="Amount"
        value={t.amount}
        step={10}
        min={0}
        max={2000}
        unit=" $"
        onChange={set('amount')}
      />
      <Stepper
        label="Hour"
        value={t.hour}
        step={1}
        min={0}
        max={23}
        onChange={set('hour')}
      />
      <Stepper
        label="Distance from home"
        value={t.km_from_home}
        step={10}
        min={0}
        max={2000}
        unit=" km"
        onChange={set('km_from_home')}
      />
      <Text style={styles.note}>Lower scores are more unusual.</Text>
    </Card>
  );
}

// ---------------------------------------------------------------------------
// Parity with scikit-learn
// ---------------------------------------------------------------------------

function ParityCard({ autoRun = false }: { autoRun?: boolean }) {
  const [results, setResults] = useState<ParityResult[] | null>(null);
  const [progress, setProgress] = useState<string | null>(null);

  const run = async () => {
    setResults(null);
    setProgress('starting');
    const r = await checkParity((done, total) => setProgress(`${done} / ${total}`));
    setProgress(null);
    setResults(r);
  };

  useEffect(() => {
    if (autoRun) run();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [autoRun]);

  const failed = results?.filter(r => !r.result?.passed) ?? [];
  const values = results?.reduce((n, r) => n + (r.result?.values ?? 0), 0) ?? 0;

  return (
    <Card
      title="Parity check"
      subtitle="selfTest() on every model file in the repository: scikit-learn's outputs, embedded in each file, against this device's"
    >
      {results ? (
        <>
          <View style={styles.parityRow}>
            <Text
              style={[
                styles.parityMark,
                { color: failed.length === 0 ? colors.good : colors.bad },
              ]}
            >
              {failed.length === 0 ? '✓' : '✗'}
            </Text>
            <Text style={styles.parityText}>
              {results.length - failed.length} of {results.length} models
              match · {values.toLocaleString()} values compared
            </Text>
          </View>
          {failed.map(r => (
            <Text key={r.name} style={styles.error}>
              {r.name}: {r.error ?? `${r.result?.failureCount} values differ`}
            </Text>
          ))}
        </>
      ) : null}
      <Button
        title={progress ? `Checking… ${progress}` : results ? 'Run again' : 'Run parity check'}
        onPress={run}
        disabled={progress !== null}
      />
    </Card>
  );
}

// ---------------------------------------------------------------------------
// Benchmark
// ---------------------------------------------------------------------------

function BenchmarkCard({ models }: { models: Models }) {
  const [running, setRunning] = useState(false);
  const [result, setResult] = useState<BenchmarkResult | null>(null);
  const [error, setError] = useState<string | null>(null);

  const run = async () => {
    setRunning(true);
    setError(null);
    try {
      setResult(await runBenchmark(models.churn));
    } catch (e: any) {
      setError(String(e?.message ?? e));
    } finally {
      setRunning(false);
    }
  };

  return (
    <Card
      title="Benchmark"
      subtitle="Churn pipeline: 100,000 row objects with predictProbaAsync (off the JS thread), then single rows"
    >
      {result ? (
        <View style={[styles.row, styles.stats]}>
          <Stat label="batch total" value={`${result.batchMs.toFixed(0)} ms`} />
          <Stat
            label="per row (batch)"
            value={`${result.microsPerRow.toFixed(2)} µs`}
          />
          <Stat
            label="single row"
            value={`${result.singleRowMicros.toFixed(1)} µs`}
          />
        </View>
      ) : null}
      {error ? <Text style={styles.error}>{error}</Text> : null}
      <Button
        title={running ? 'Running…' : result ? 'Run again' : 'Run benchmark'}
        onPress={run}
        disabled={running}
      />
      {running ? (
        <Text style={styles.note}>
          The UI stays responsive while the batch runs.
        </Text>
      ) : null}
    </Card>
  );
}

const styles = StyleSheet.create({
  safe: { flex: 1, backgroundColor: colors.background },
  content: { padding: 16, paddingBottom: 48 },
  title: { fontSize: 28, fontWeight: '800', color: colors.text, letterSpacing: -0.5 },
  titleAccent: { color: colors.accent },
  subtitle: { fontSize: 15, color: colors.muted, marginBottom: 6 },
  meta: { fontSize: 12, color: colors.muted, marginBottom: 14 },
  loading: { marginTop: 40 },
  error: { color: colors.bad, marginTop: 4 },
  label: { fontSize: 13, fontWeight: '600', color: colors.text, marginTop: 10 },
  latency: {
    fontSize: 12,
    color: colors.muted,
    marginTop: 2,
    marginBottom: 10,
  },
  note: { fontSize: 12, color: colors.muted, marginTop: 8 },
  row: { flexDirection: 'row', flexWrap: 'wrap', marginTop: 8 },
  stats: { marginBottom: 14 },
  features: { marginTop: 12, borderTopWidth: 1, borderColor: colors.border, paddingTop: 4 },
  featureRow: { flexDirection: 'row', justifyContent: 'space-between', paddingVertical: 2 },
  featureName: { fontSize: 12, color: colors.muted, fontFamily: mono },
  featureValue: { fontSize: 12, color: colors.text, fontFamily: mono },
  parityRow: { flexDirection: 'row', alignItems: 'center', marginVertical: 4 },
  parityMark: { fontSize: 18, fontWeight: '700', width: 26 },
  parityText: { flex: 1, color: colors.text },
});
