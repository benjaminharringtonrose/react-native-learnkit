/**
 * The app on react-native-web (`npx expo start --web`): the same library,
 * running its WebAssembly build. Metro picks this file over App.tsx for the
 * web; the native-only parts (files, worklets, the camera, updates) stay in
 * App.tsx. On load it checks parity on every fixture (in learnkit's Web
 * Worker), what the web does differently (models from bytes, no file paths,
 * sync and async giving the same bits), and the Messages tab's model.
 *
 * The results go to the console and to `window.__learnkitResults`, which
 * scripts/check-web.mjs reads in headless Chrome.
 */
import { StatusBar } from 'expo-status-bar';
import { useEffect, useState } from 'react';
import { Pressable, ScrollView, StyleSheet, View } from 'react-native';
import { Text, colors } from './theme';
import { loadModel, loadModelAsync, loadModelFromFile, nativeVersion, ready, useModel } from 'react-native-learnkit';

import churnFile from '../test/fixtures/column_transformer_logistic.lk.json';
import messagesFile from './models/messages.lk.json';
import { checkMessages, Messages, type MessageChecks } from './Messages';
import { checkParity, type Parity } from './parity';

type Checks = { results: { name: string; ok: boolean; detail: string }[] };

const sampleRow = { plan: 'basic', region: 'us', device: 'web', tier: 1, age: 30, spend: 12.5, visits: 3 };

// What the web does differently from a phone.
async function checkWeb(): Promise<Checks> {
  const results: Checks['results'] = [];
  async function attempt(name: string, body: () => Promise<string>) {
    try {
      results.push({ name, ok: true, detail: await body() });
    } catch (e: any) {
      results.push({ name, ok: false, detail: String(e?.message ?? e) });
    }
  }
  await attempt('ready() resolves', async () => {
    const started = performance.now();
    await ready();
    return `runtime ${nativeVersion()}, ${(performance.now() - started).toFixed(0)} ms after the checks began`;
  });
  await attempt('a model from fetched bytes (Uint8Array)', async () => {
    const bytes = new TextEncoder().encode(JSON.stringify(churnFile));
    const model = loadModel(bytes);
    const test = model.selfTest();
    model.dispose();
    if (!test.passed) throw new Error(`${test.failureCount} values differ`);
    return `${bytes.length.toLocaleString()} bytes, ${test.values} values match`;
  });
  await attempt('sync and async give the same bits', async () => {
    const model = await loadModelAsync(churnFile);
    const rows = Array.from({ length: 2000 }, (_, i) => ({ ...sampleRow, age: 18 + (i % 60), visits: i % 13 }));
    const sync = model.predictProba(rows);
    const async_ = await model.predictProbaAsync(rows);
    model.dispose();
    if (JSON.stringify(sync) !== JSON.stringify(async_)) throw new Error('outputs differ');
    return `${rows.length} rows, page and Web Worker agree`;
  });
  await attempt('loadModelFromFile is refused', async () => {
    try {
      loadModelFromFile('/models/churn.lk.json');
    } catch (e: any) {
      if (String(e?.message).startsWith('[react-native-learnkit] ')) return String(e.message);
      throw e;
    }
    throw new Error('loaded a file path on the web');
  });
  const passed = results.filter(r => r.ok).length;
  console.log(`[learnkit-expo] web: ${passed}/${results.length} passed`);
  for (const r of results) if (!r.ok) console.log(`[learnkit-expo] web check failed: ${r.name}: ${r.detail}`);
  return { results };
}

declare global {
  interface Window {
    __learnkitResults?: { parity: string; web: string; messages: string; failed: string[] };
  }
}

export default function App() {
  const [tab, setTab] = useState<'checks' | 'messages'>('checks');
  const messages = useModel(messagesFile);
  return (
    <View style={styles.app}>
      <StatusBar style="light" />
      <View style={styles.tabs}>
        {(['checks', 'messages'] as const).map(t => (
          <Pressable key={t} onPress={() => setTab(t)} style={[styles.tab, tab === t && styles.tabOn]}>
            <Text style={tab === t ? styles.tabTextOn : undefined}>{t === 'checks' ? 'Checks' : 'Messages'}</Text>
          </Pressable>
        ))}
      </View>
      {/* Stays mounted, so the checks run whichever tab is shown. */}
      <View style={tab === 'checks' ? styles.root : styles.hidden}>
        <ChecksScreen />
      </View>
      {tab === 'messages' ? <Messages model={messages.model ?? null} error={messages.error ?? null} /> : null}
    </View>
  );
}

function ResultLines({ checks }: { checks: Checks }) {
  return (
    <>
      {checks.results.map(r => (
        <Text key={r.name} style={r.ok ? styles.good : styles.bad}>
          {r.ok ? '✓' : '✗'} {r.name}: {r.detail}
        </Text>
      ))}
    </>
  );
}

function ChecksScreen() {
  const { model, error } = useModel(churnFile);
  const [parity, setParity] = useState<Parity | null>(null);
  const [web, setWeb] = useState<Checks | null>(null);
  const [messages, setMessages] = useState<MessageChecks | null>(null);

  useEffect(() => {
    checkWeb()
      .then(setWeb)
      .then(checkParity)
      .then(setParity)
      .then(checkMessages)
      .then(setMessages);
  }, []);

  useEffect(() => {
    if (parity === null || web === null || messages === null) return;
    const count = (c: Checks) => `${c.results.filter(r => r.ok).length}/${c.results.length}`;
    window.__learnkitResults = {
      parity: `${parity.passed}/${parity.total}`,
      web: count(web),
      messages: count(messages),
      failed: [
        ...parity.failed,
        ...[...web.results, ...messages.results].filter(r => !r.ok).map(r => `${r.name}: ${r.detail}`),
      ],
    };
  }, [parity, web, messages]);

  const row = { plan: 'pro', region: 'eu', device: 'ios', tier: 2, age: 41, spend: null, visits: 7 };
  const proba = model?.predictProbaOne(row);

  return (
    <ScrollView contentContainerStyle={styles.content}>
      <Text style={styles.title}>react-native-learnkit · Web</Text>
      <Text style={styles.meta}>WebAssembly runtime {model ? nativeVersion() : '(loading)'}</Text>

      <View style={styles.card}>
        <Text style={styles.cardTitle}>useModel</Text>
        {error ? <Text style={styles.bad}>{error.message}</Text> : null}
        {model && proba ? (
          <>
            <Text>{model.steps.join(' → ')}</Text>
            <Text>
              {JSON.stringify(row)} →{' '}
              {model.classes?.map((c, i) => `${c} ${((proba[i] as number) * 100).toFixed(1)}%`).join(', ')}
            </Text>
          </>
        ) : (
          <Text>loading…</Text>
        )}
      </View>

      <View style={styles.card}>
        <Text style={styles.cardTitle}>The web</Text>
        {web ? <ResultLines checks={web} /> : <Text>running…</Text>}
      </View>

      <View style={styles.card}>
        <Text style={styles.cardTitle}>Parity (selfTestAsync on every fixture, in the Web Worker)</Text>
        {parity ? (
          <>
            <Text style={parity.failed.length ? styles.bad : styles.good}>
              {parity.passed} of {parity.total} models match · {parity.values.toLocaleString()} values compared
            </Text>
            {parity.failed.map(f => (
              <Text key={f} style={styles.bad}>
                {f}
              </Text>
            ))}
          </>
        ) : (
          <Text>{web ? 'running…' : 'waiting for the web checks…'}</Text>
        )}
      </View>

      <View style={styles.card}>
        <Text style={styles.cardTitle}>Text (the Messages tab's model)</Text>
        {messages ? <ResultLines checks={messages} /> : <Text>waiting for the parity check…</Text>}
      </View>
    </ScrollView>
  );
}

const styles = StyleSheet.create({
  app: { flex: 1, backgroundColor: colors.background },
  root: { flex: 1 },
  hidden: { display: 'none' },
  tabs: { flexDirection: 'row', gap: 6, paddingTop: 20, paddingHorizontal: 20 },
  tab: { paddingVertical: 8, paddingHorizontal: 10, borderRadius: 8, backgroundColor: colors.raised },
  tabOn: { backgroundColor: colors.accent },
  tabTextOn: { color: colors.onAccent, fontWeight: '700' },
  content: { padding: 20, paddingTop: 14, gap: 14 },
  title: { fontSize: 24, fontWeight: '800' },
  meta: { color: colors.muted },
  card: { backgroundColor: colors.card, borderWidth: StyleSheet.hairlineWidth, borderColor: colors.border, borderRadius: 12, padding: 14, gap: 6 },
  cardTitle: { fontSize: 17, fontWeight: '700' },
  good: { color: colors.good, fontWeight: '600' },
  bad: { color: colors.bad },
});
