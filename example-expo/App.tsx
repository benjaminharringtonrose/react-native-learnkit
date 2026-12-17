/**
 * react-native-learnkit in an Expo development build: useModel on a
 * ColumnTransformer pipeline, selfTest() on every parity fixture in the
 * repository, loading from files (an asset, a written file), and models in
 * worklets (Worklets.tsx), run once on launch. The Worklets tab has a swipe
 * classifier in a gesture callback and a camera frame processor; the
 * Messages tab, a text classifier scoring as you type (Messages.tsx).
 */
import { Asset } from 'expo-asset';
import { Directory, File, Paths } from 'expo-file-system';
import { StatusBar } from 'expo-status-bar';
import { useEffect, useState } from 'react';
import { Pressable, ScrollView, StyleSheet, Text, View } from 'react-native';
import { GestureHandlerRootView } from 'react-native-gesture-handler';
import {
  loadModelAsync,
  loadModelFromFile,
  loadModelFromFileAsync,
  nativeVersion,
  useModel,
  useModelFromFile,
  type LearnkitModel,
  type ModelSource,
} from 'react-native-learnkit';

import churnFile from '../test/fixtures/column_transformer_logistic.lk.json';
import lightFile from './models/light.lk.json';
import messagesFile from './models/messages.lk.json';
import swipeFile from './models/swipe.lk.json';
import { checkMessages, Messages, type MessageChecks } from './Messages';
import { Updates } from './Updates';
import { checkWorklets, LightDemo, SwipeDemo, type WorkletChecks } from './Worklets';

// Metro's require.context, which React Native's types don't declare.
type RequireContext = { keys(): string[]; (key: string): unknown };
declare const require: {
  (id: string): number;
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

type FileChecks = { results: { name: string; ok: boolean; detail: string }[]; writtenUri: string | null };

const sampleRow = { plan: 'basic', region: 'us', device: 'web', tier: 1, age: 30, spend: 12.5, visits: 3 };

// loadModelFromFile with the URIs an Expo app has: an asset that expo-asset
// put on disk, and a file the app wrote (in a folder with a space, so the
// URI has a percent escape).
async function checkFiles(): Promise<FileChecks> {
  const results: FileChecks['results'] = [];
  let writtenUri: string | null = null;
  const reference = await loadModelAsync(churnFile);
  const expected = JSON.stringify(reference.predictProba([sampleRow]));
  async function attempt(name: string, body: () => Promise<string>) {
    try {
      results.push({ name, ok: true, detail: await body() });
    } catch (e: any) {
      results.push({ name, ok: false, detail: String(e?.message ?? e) });
    }
  }
  function verify(model: LearnkitModel) {
    if (!model.selfTest().passed) throw new Error('selfTest failed');
    if (JSON.stringify(model.predictProba([sampleRow])) !== expected) throw new Error('predictions differ');
  }

  await attempt('asset (expo-asset localUri)', async () => {
    const [asset] = await Asset.loadAsync(require('./assets/models/churn.lkmodel'));
    if (!asset.localUri) throw new Error('asset has no localUri');
    const model = await loadModelFromFileAsync(asset.localUri);
    verify(model);
    model.dispose();
    return asset.localUri;
  });
  await attempt('written file (expo-file-system, sync load)', async () => {
    const dir = new Directory(Paths.cache, 'learnkit models');
    dir.create({ idempotent: true, intermediates: true });
    const file = new File(dir, 'churn.lk.json');
    await file.write(JSON.stringify(churnFile));
    const model = loadModelFromFile(file.uri);
    verify(model);
    model.dispose();
    writtenUri = file.uri;
    return file.uri;
  });
  await attempt('content:// is refused', async () => {
    try {
      loadModelFromFile('content://com.android.providers.downloads.documents/document/7');
    } catch (e: any) {
      if (String(e?.message).includes('is a content: URI, not a file path')) return String(e.message);
      throw e;
    }
    throw new Error('loaded a content:// URI');
  });
  reference.dispose();
  const passed = results.filter(r => r.ok).length;
  console.log(`[learnkit-expo] files: ${passed}/${results.length} passed`);
  for (const r of results) if (!r.ok) console.log(`[learnkit-expo] file check failed: ${r.name}: ${r.detail}`);
  return { results, writtenUri };
}

const TAB_NAMES = { checks: 'Checks', worklets: 'Worklets', messages: 'Messages', updates: 'Updates' } as const;

export default function App() {
  const [tab, setTab] = useState<'checks' | 'worklets' | 'messages' | 'updates'>(
    process.env.EXPO_PUBLIC_LEARNKIT_UPDATES_AUTORUN === '1' ? 'updates' : 'checks',
  );
  const swipe = useModel(swipeFile);
  const light = useModel(lightFile);
  const messages = useModel(messagesFile);
  return (
    <GestureHandlerRootView style={styles.app}>
      <StatusBar style="dark" />
      <View style={styles.tabs}>
        {(['checks', 'worklets', 'messages', 'updates'] as const).map(t => (
          <Pressable key={t} onPress={() => setTab(t)} style={[styles.tab, tab === t && styles.tabOn]}>
            <Text style={tab === t ? styles.tabTextOn : undefined}>
              {TAB_NAMES[t]}
            </Text>
          </Pressable>
        ))}
      </View>
      {/* Both stay mounted, so the launch checks run whichever tab is shown. */}
      <View style={tab === 'checks' ? styles.root : styles.hidden}>
        <Checks />
      </View>
      {tab === 'worklets' ? (
        <View style={styles.worklets}>
          <SwipeDemo model={swipe.model ?? null} />
          <LightDemo model={light.model ?? null} />
        </View>
      ) : null}
      {tab === 'messages' ? <Messages model={messages.model ?? null} error={messages.error ?? null} /> : null}
      {tab === 'updates' ? <Updates /> : null}
    </GestureHandlerRootView>
  );
}

function Checks() {
  const { model, error } = useModel(churnFile);
  const [parity, setParity] = useState<Parity | null>(null);
  const [files, setFiles] = useState<FileChecks | null>(null);
  const [worklets, setWorklets] = useState<WorkletChecks | null>(null);
  const [messages, setMessages] = useState<MessageChecks | null>(null);
  const fromFile = useModelFromFile(files?.writtenUri ?? null);

  useEffect(() => {
    checkParity()
      .then(setParity)
      .then(checkFiles)
      .then(setFiles)
      .then(checkWorklets)
      .then(setWorklets)
      .then(checkMessages)
      .then(setMessages);
  }, []);

  // A Release build on a phone doesn't show console.log: the results also go
  // to Documents/learnkit-expo.json (xcrun devicectl device copy from ...).
  useEffect(() => {
    if (parity === null || files === null || worklets === null || messages === null) return;
    const summary = {
      parity: `${parity.passed}/${parity.total}`,
      files: `${files.results.filter(r => r.ok).length}/${files.results.length}`,
      worklets: `${worklets.results.filter(r => r.ok).length}/${worklets.results.length}`,
      messages: `${messages.results.filter(r => r.ok).length}/${messages.results.length}`,
      // The time for one message, for the v0.7 target (under 1 ms on a Pixel 7).
      messageTime: messages.results.find(r => r.name.startsWith('one message'))?.detail ?? null,
      failed: [
        ...parity.failed,
        ...files.results.filter(r => !r.ok).map(r => `${r.name}: ${r.detail}`),
        ...worklets.results.filter(r => !r.ok).map(r => `${r.name}: ${r.detail}`),
        ...messages.results.filter(r => !r.ok).map(r => `${r.name}: ${r.detail}`),
      ],
    };
    new File(Paths.document, 'learnkit-expo.json').write(JSON.stringify(summary));
  }, [parity, files, worklets, messages]);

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
        <Text style={styles.cardTitle}>Loading from files</Text>
        {files ? (
          <>
            {files.results.map(r => (
              <Text key={r.name} style={r.ok ? styles.good : styles.bad}>
                {r.ok ? '✓' : '✗'} {r.name}: {r.detail}
              </Text>
            ))}
            <Text>
              useModelFromFile:{' '}
              {fromFile.error ? fromFile.error.message : fromFile.model ? fromFile.model.steps.join(' → ') : 'loading…'}
            </Text>
          </>
        ) : (
          <Text>waiting for the parity check…</Text>
        )}
      </View>

      <View style={styles.card}>
        <Text style={styles.cardTitle}>Worklets (UI and worker runtimes)</Text>
        {worklets ? (
          worklets.results.map(r => (
            <Text key={r.name} style={r.ok ? styles.good : styles.bad}>
              {r.ok ? '✓' : '✗'} {r.name}: {r.detail}
            </Text>
          ))
        ) : (
          <Text>waiting for the file checks…</Text>
        )}
      </View>

      <View style={styles.card}>
        <Text style={styles.cardTitle}>Text (the Messages tab's model)</Text>
        {messages ? (
          messages.results.map(r => (
            <Text key={r.name} style={r.ok ? styles.good : styles.bad}>
              {r.ok ? '✓' : '✗'} {r.name}: {r.detail}
            </Text>
          ))
        ) : (
          <Text>waiting for the worklet checks…</Text>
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
  // White whatever the system theme: the app's colours are for a light background.
  app: { flex: 1, backgroundColor: 'white' },
  root: { flex: 1 },
  hidden: { display: 'none' },
  tabs: { flexDirection: 'row', gap: 6, paddingTop: 60, paddingHorizontal: 20 },
  tab: { paddingVertical: 8, paddingHorizontal: 10, borderRadius: 8, backgroundColor: '#E5E7EB' },
  tabOn: { backgroundColor: '#111827' },
  tabTextOn: { color: 'white', fontWeight: '700' },
  worklets: { padding: 20, gap: 14 },
  content: { padding: 20, paddingTop: 14, gap: 14 },
  title: { fontSize: 24, fontWeight: '800' },
  meta: { color: '#6B7280' },
  card: { backgroundColor: '#F3F4F6', borderRadius: 12, padding: 14, gap: 6 },
  cardTitle: { fontSize: 17, fontWeight: '700' },
  good: { color: '#16A34A', fontWeight: '600' },
  bad: { color: '#DC2626' },
});
