/**
 * react-native-learnkit benchmark: runs once on launch and shows the results.
 * Build it in Release (`npm run ios`, `npm run android`): a Debug build runs
 * the C++ unoptimized and the JS without bytecode.
 */
import { File, Paths } from 'expo-file-system';
import { StatusBar } from 'expo-status-bar';
import { useEffect, useState } from 'react';
import { ActivityIndicator, Platform, ScrollView, StyleSheet, Text, View } from 'react-native';
import { nativeVersion } from 'react-native-learnkit';

import { runBenchmark, type Section } from './src/bench';

export default function App() {
  const [sections, setSections] = useState<Section[]>([]);
  const [done, setDone] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    // Give the first frame time to render before the work starts.
    const id = setTimeout(() => {
      runBenchmark((s) => setSections((prev) => [...prev, s]))
        .then(() => setDone(true))
        .catch((e) => {
          const text = String(e?.stack ?? e);
          console.log(`[learnkit-bench-error] ${text}`);
          new File(Paths.document, 'learnkit-bench-error.txt').write(text);
          setError(text);
        });
    }, 500);
    return () => clearTimeout(id);
  }, []);

  return (
    <ScrollView contentContainerStyle={styles.content}>
      <StatusBar style="dark" />
      <Text style={styles.title}>learnkit vs ONNX Runtime</Text>
      <Text style={styles.meta}>
        runtime {nativeVersion()} · {Platform.OS} {String(Platform.Version)} · {__DEV__ ? 'DEBUG build: numbers are not meaningful' : 'release build'}
      </Text>
      {sections.map((s) => (
        <View key={s.title} style={styles.card}>
          <Text style={styles.cardTitle}>{s.title}</Text>
          {s.measures.map((m) => (
            <View key={m.name} style={styles.measure}>
              <View style={styles.row}>
                <Text style={styles.name}>{m.name}</Text>
                <Text style={styles.value}>{m.value}</Text>
              </View>
              {m.note ? <Text style={styles.note}>{m.note}</Text> : null}
            </View>
          ))}
        </View>
      ))}
      {error ? <Text style={styles.error}>{error}</Text> : done ? <Text style={styles.meta}>done</Text> : <ActivityIndicator />}
    </ScrollView>
  );
}

const styles = StyleSheet.create({
  content: { padding: 16, paddingTop: 60, gap: 10 },
  title: { fontSize: 22, fontWeight: '800' },
  meta: { color: '#6B7280', fontSize: 12 },
  card: { backgroundColor: '#F3F4F6', borderRadius: 10, padding: 12, gap: 4 },
  cardTitle: { fontSize: 14, fontWeight: '700', marginBottom: 2 },
  measure: { paddingVertical: 2 },
  row: { flexDirection: 'row', justifyContent: 'space-between', gap: 8 },
  name: { fontSize: 13, flexShrink: 1 },
  value: { fontSize: 13, fontWeight: '700', fontVariant: ['tabular-nums'] },
  note: { fontSize: 11, color: '#6B7280' },
  error: { color: '#DC2626', fontSize: 12 },
});
