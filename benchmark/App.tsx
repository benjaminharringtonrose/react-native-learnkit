/**
 * react-native-learnkit benchmark: runs once on launch and shows the results.
 * Build it in Release (`npm run ios`, `npm run android`): a Debug build runs
 * the C++ unoptimized and the JS without bytecode. The Live demo tab
 * (src/Demo.tsx) runs the same pipeline both ways side by side, for recording.
 */
import { File, Paths } from 'expo-file-system';
import { StatusBar } from 'expo-status-bar';
import { useEffect, useState } from 'react';
import { ActivityIndicator, Linking, Platform, Pressable, ScrollView, Settings, StyleSheet, View } from 'react-native';
import { Text, colors } from './src/theme';
import { nativeVersion } from 'react-native-learnkit';

import { runBenchmark, type Section } from './src/bench';
import Demo from './src/Demo';

const TABS = ['Benchmark', 'Live demo'] as const;

export default function App() {
  const [sections, setSections] = useState<Section[]>([]);
  const [done, setDone] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [tab, setTab] = useState<(typeof TABS)[number]>('Benchmark');

  const [autoRace, setAutoRace] = useState(false);

  useEffect(() => {
    let id: ReturnType<typeof setTimeout> | undefined;
    // Opened as learnkitbench://demo (for recording): the demo alone, with no
    // benchmark running behind it; learnkitbench://demo?race=1 also starts the race.
    // On iOS the launch argument `-LearnkitDemo YES` (or `race`) does the same.
    const launchArg = Platform.OS === 'ios' ? String(Settings.get('LearnkitDemo') ?? '') : '';
    Linking.getInitialURL().then((link) => {
      const url = launchArg === 'YES' || launchArg === 'race' ? `demo${launchArg === 'race' ? '?race=1' : ''}` : link;
      if (url?.includes('demo')) {
        setTab('Live demo');
        setAutoRace(url.includes('race=1'));
        setDone(true);
        return;
      }
      // Give the first frame time to render before the work starts.
      id = setTimeout(() => {
      runBenchmark((s) => setSections((prev) => [...prev, s]))
        .then(() => setDone(true))
        .catch((e) => {
          const text = String(e?.stack ?? e);
          console.log(`[learnkit-bench-error] ${text}`);
          new File(Paths.document, 'learnkit-bench-error.txt').write(text);
          setError(text);
        });
      }, 500);
    });
    return () => clearTimeout(id);
  }, []);

  return (
    <View style={styles.screen}>
      <StatusBar style="light" />
      <View style={styles.tabs}>
        {TABS.map((t) => (
          <Pressable key={t} onPress={() => setTab(t)} style={[styles.tab, tab === t && styles.tabOn]}>
            <Text style={[styles.tabText, tab === t && styles.tabTextOn]}>{t}</Text>
          </Pressable>
        ))}
      </View>
      {tab === 'Live demo' ? <Demo benchmarkRunning={!done && !error} autoRace={autoRace} /> : (
    <ScrollView contentContainerStyle={styles.content}>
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
      {error ? <Text style={styles.error}>{error}</Text> : done ? <Text style={styles.meta}>done</Text> : <ActivityIndicator color={colors.accent} />}
    </ScrollView>
      )}
    </View>
  );
}

const styles = StyleSheet.create({
  screen: { flex: 1, paddingTop: 56, backgroundColor: colors.background },
  tabs: { flexDirection: 'row', gap: 8, paddingHorizontal: 16, paddingBottom: 8 },
  tab: { paddingHorizontal: 14, paddingVertical: 7, borderRadius: 16, backgroundColor: colors.card, borderWidth: StyleSheet.hairlineWidth, borderColor: colors.border },
  tabOn: { backgroundColor: colors.accent },
  tabText: { fontSize: 13, fontWeight: '600', color: colors.text },
  tabTextOn: { color: colors.onAccent },
  content: { padding: 16, paddingTop: 4, gap: 10 },
  title: { fontSize: 22, fontWeight: '800' },
  meta: { color: colors.muted, fontSize: 12 },
  card: { backgroundColor: colors.card, borderWidth: StyleSheet.hairlineWidth, borderColor: colors.border, borderRadius: 10, padding: 12, gap: 4 },
  cardTitle: { fontSize: 14, fontWeight: '700', marginBottom: 2 },
  measure: { paddingVertical: 2 },
  row: { flexDirection: 'row', justifyContent: 'space-between', gap: 8 },
  name: { fontSize: 13, flexShrink: 1 },
  value: { fontSize: 13, fontWeight: '700', fontVariant: ['tabular-nums'] },
  note: { fontSize: 11, color: colors.muted },
  error: { color: colors.bad, fontSize: 12 },
});
