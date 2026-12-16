/**
 * react-native-learnkit in an Expo development build: useModel on a
 * ColumnTransformer pipeline, and selfTest() on every parity fixture in the
 * repository, run once on launch.
 */
import { StatusBar } from 'expo-status-bar';
import { useEffect, useState } from 'react';
import { ScrollView, StyleSheet, Text, View } from 'react-native';
import {
  loadModelAsync,
  nativeVersion,
  useModel,
  type ModelSource,
} from 'react-native-learnkit';

import churnFile from '../test/fixtures/column_transformer_logistic.lk.json';

// Metro's require.context, which React Native's types don't declare.
type RequireContext = { keys(): string[]; (key: string): unknown };
declare const require: {
  context(dir: string, deep: boolean, filter: RegExp): RequireContext;
};
const fixtures = require.context('../test/fixtures', false, /\.lk\.json$/);

type Parity = { passed: number; total: number; values: number; failed: string[] };

async function checkParity(): Promise<Parity> {
  const result: Parity = { passed: 0, total: 0, values: 0, failed: [] };
  for (const key of fixtures.keys()) {
    result.total++;
    try {
      const model = await loadModelAsync(fixtures(key) as ModelSource);
      const r = await model.selfTestAsync();
      model.dispose();
      result.values += r.values;
      if (r.passed) result.passed++;
      else result.failed.push(`${key}: ${r.failureCount} values differ`);
    } catch (e: any) {
      result.failed.push(`${key}: ${e?.message ?? e}`);
    }
  }
  console.log(`[learnkit-expo] parity: ${result.passed}/${result.total} passed`);
  return result;
}

export default function App() {
  const { model, error } = useModel(churnFile);
  const [parity, setParity] = useState<Parity | null>(null);

  useEffect(() => {
    checkParity().then(setParity);
  }, []);

  const row = {
    plan: 'pro',
    region: 'eu',
    device: 'ios',
    tier: 2,
    age: 41,
    spend: null,
    visits: 7,
  };
  const proba = model?.predictProbaOne(row);

  return (
    <ScrollView contentContainerStyle={styles.content}>
      <StatusBar style="dark" />
      <Text style={styles.title}>react-native-learnkit · Expo</Text>
      <Text style={styles.meta}>runtime {nativeVersion()}</Text>

      <View style={styles.card}>
        <Text style={styles.cardTitle}>useModel</Text>
        {error ? <Text style={styles.bad}>{error.message}</Text> : null}
        {model && proba ? (
          <>
            <Text>{model.steps.join(' → ')}</Text>
            <Text>
              plans known: {model.featureCategories.plan?.join(', ')}
            </Text>
            <Text>
              {JSON.stringify(row)} →{' '}
              {model.classes
                ?.map((c, i) => `${c} ${((proba[i] as number) * 100).toFixed(1)}%`)
                .join(', ')}
            </Text>
          </>
        ) : (
          <Text>loading…</Text>
        )}
      </View>

      <View style={styles.card}>
        <Text style={styles.cardTitle}>Parity (selfTest on every fixture)</Text>
        {parity ? (
          <>
            <Text style={parity.failed.length ? styles.bad : styles.good}>
              {parity.passed} of {parity.total} models match ·{' '}
              {parity.values.toLocaleString()} values compared
            </Text>
            {parity.failed.map(f => (
              <Text key={f} style={styles.bad}>
                {f}
              </Text>
            ))}
          </>
        ) : (
          <Text>running…</Text>
        )}
      </View>
    </ScrollView>
  );
}

const styles = StyleSheet.create({
  content: { padding: 20, paddingTop: 70, gap: 14 },
  title: { fontSize: 24, fontWeight: '800' },
  meta: { color: '#6B7280' },
  card: { backgroundColor: '#F3F4F6', borderRadius: 12, padding: 14, gap: 6 },
  cardTitle: { fontSize: 17, fontWeight: '700' },
  good: { color: '#16A34A', fontWeight: '600' },
  bad: { color: '#DC2626' },
});
