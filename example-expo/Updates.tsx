/**
 * The Updates tab: a model the app downloads and swaps in while it runs.
 *
 * The model versions come from a computer on the network: run
 * `python scripts/train_update_models.py`, then
 * `cd updates && python3 -m http.server 8090` (see the README). Each button
 * downloads one version with expo-file-system, checks it with
 * inspectModelFileAsync, and hands it to useModelFromFile with the SHA-256
 * from the manifest. The current model stays in use until the new one has
 * loaded, matched the hash and passed selfTest().
 *
 * "Measure" times each step on version 2 (a forest of a few megabytes) and
 * the largest gap between JS frames during the swap, and writes the results
 * to Documents/learnkit-updates.json.
 */
import Constants from 'expo-constants';
import { Directory, File, Paths } from 'expo-file-system';
import { useCallback, useEffect, useRef, useState } from 'react';
import { Pressable, ScrollView, StyleSheet, View } from 'react-native';
import { Text, colors, mono } from './theme';
import {
  inspectModelFileAsync,
  loadModelFromFileAsync,
  useModelFromFile,
  type LearnkitModel,
  type Row,
} from 'react-native-learnkit';

interface ManifestEntry {
  label: string;
  file: string;
  version: number;
  sha256: string;
  bytes: number;
}

// The model server: EXPO_PUBLIC_LEARNKIT_UPDATES_URL (set it for a release
// build), else port 8090 on the computer running Metro.
function serverUrl(): string | null {
  const configured = process.env.EXPO_PUBLIC_LEARNKIT_UPDATES_URL;
  if (configured) return configured.replace(/\/$/, '');
  const host = Constants.expoConfig?.hostUri?.split(':')[0];
  return host ? `http://${host}:8090` : null;
}

const ROW: Row = {
  tenure_months: 4,
  monthly_spend: 80,
  support_tickets: 3,
  logins_per_week: 1.5,
  days_since_login: 12,
  seats: 3,
  discount: 0.1,
  late_payments: 1,
  features_used: 3,
  nps: 4,
};

const now = () => performance.now();
const ms = (t: number) => `${t.toFixed(1)} ms`;

// The largest gap between animation frames while `watching` is true: how
// long the JS thread was blocked at worst.
function useFrameGaps() {
  const state = useRef({ running: false, last: 0, worst: 0 });
  const start = useCallback(() => {
    const s = state.current;
    s.running = true;
    s.last = now();
    s.worst = 0;
    const tick = () => {
      if (!s.running) return;
      const t = now();
      s.worst = Math.max(s.worst, t - s.last);
      s.last = t;
      requestAnimationFrame(tick);
    };
    requestAnimationFrame(tick);
  }, []);
  const stop = useCallback(() => {
    state.current.running = false;
    return state.current.worst;
  }, []);
  return { start, stop };
}

function median(values: number[]): number {
  const s = [...values].sort((a, b) => a - b);
  return s[Math.floor(s.length / 2)];
}

export function Updates() {
  const server = serverUrl();
  const [manifest, setManifest] = useState<ManifestEntry[] | null>(null);
  const [choice, setChoice] = useState<{ path: string; sha256: string } | null>(null);
  const [log, setLog] = useState<string[]>([]);
  const [busy, setBusy] = useState(false);
  const { model, error, loading } = useModelFromFile(choice?.path ?? null, { sha256: choice?.sha256 });
  const frames = useFrameGaps();
  const swap = useRef<{ resolve: (m: LearnkitModel | Error) => void; sawLoading: boolean } | null>(null);

  const note = useCallback((line: string) => {
    console.log(`[learnkit-expo] updates: ${line}`);
    setLog(l => [line, ...l].slice(0, 40));
  }, []);

  // Settles the swap in progress once the hook has loaded the new file (it
  // reports loading first) and has a new model or an error.
  useEffect(() => {
    const s = swap.current;
    if (!s) return;
    if (loading) {
      s.sawLoading = true;
      return;
    }
    if (!s.sawLoading) return;
    swap.current = null;
    s.resolve(error ?? (model as LearnkitModel));
  }, [model, error, loading]);

  const download = useCallback(
    async (entry: ManifestEntry) => {
      const dir = new Directory(Paths.cache, 'model updates');
      dir.create({ idempotent: true, intermediates: true });
      return File.downloadFileAsync(`${server}/${entry.file}`, new File(dir, entry.file), { idempotent: true });
    },
    [server],
  );

  // Download, inspect, then swap through useModelFromFile.
  const install = useCallback(
    async (entry: ManifestEntry) => {
      setBusy(true);
      try {
        let t = now();
        const file = await download(entry);
        note(`${entry.label}: downloaded ${(entry.bytes / 1e6).toFixed(2)} MB in ${ms(now() - t)}`);
        t = now();
        const info = await inspectModelFileAsync(file.uri);
        note(`${entry.label}: inspected in ${ms(now() - t)}: ${info.steps.join(' → ')}`);
        if (!info.supported) {
          note(`${entry.label}: not installed, ${info.problems.join('; ')}`);
          return;
        }
        if (choice?.path === file.uri && choice.sha256 === entry.sha256) {
          note(`${entry.label}: already in use`);
          return;
        }
        frames.start();
        const started = now();
        const result = await new Promise<LearnkitModel | Error>(resolve => {
          swap.current = { resolve, sawLoading: false };
          setChoice({ path: file.uri, sha256: entry.sha256 });
        });
        const worst = frames.stop();
        if (result instanceof Error) {
          note(`${entry.label}: refused, the current model stays: ${result.message}`);
        } else {
          note(
            `${entry.label}: swapped in after ${ms(now() - started)} (load, SHA-256, selfTest); ` +
              (worst > 0 ? `longest JS frame ${ms(worst)}` : 'done within one frame'),
          );
        }
      } catch (e) {
        note(`${entry.label}: ${(e as Error).message}`);
      } finally {
        setBusy(false);
      }
    },
    [download, frames, note, choice],
  );

  useEffect(() => {
    if (!server) return;
    fetch(`${server}/manifest.json`)
      .then(r => r.json())
      .then((m: { models: ManifestEntry[] }) => {
        setManifest(m.models);
        note(`manifest from ${server}: ${m.models.length} models`);
        setAutorunReady(true);
      })
      .catch(e => note(`no manifest at ${server}: ${(e as Error).message}; is the model server running?`));
    // Once, on mount.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [server]);

  // The first version on launch; with EXPO_PUBLIC_LEARNKIT_UPDATES_AUTORUN=1,
  // every version in turn, then back to the first, then Measure.
  const [autorunReady, setAutorunReady] = useState(false);
  const installRef = useRef(install);
  installRef.current = install;
  useEffect(() => {
    if (!autorunReady || !manifest) return;
    void (async () => {
      await installRef.current(manifest[0]);
      if (process.env.EXPO_PUBLIC_LEARNKIT_UPDATES_AUTORUN !== '1') return;
      for (const entry of [...manifest.slice(1), manifest[0]]) await installRef.current(entry);
      await measureRef.current();
      note('done');
    })();
    // Once the manifest is in.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [autorunReady]);

  // Each step on version 2, three times, and the swap's longest frame.
  const measure = useCallback(async () => {
    const v2 = manifest?.find(m => m.version === 2 && !m.label.includes('tampered'));
    if (!v2) return;
    setBusy(true);
    try {
      const times: Record<string, number[]> = { download: [], inspect: [], load: [], loadWithSha256: [], selfTest: [] };
      let uri = '';
      for (let i = 0; i < 3; i++) {
        let t = now();
        uri = (await download(v2)).uri;
        times.download.push(now() - t);
        t = now();
        await inspectModelFileAsync(uri);
        times.inspect.push(now() - t);
        t = now();
        (await loadModelFromFileAsync(uri)).dispose();
        times.load.push(now() - t);
        t = now();
        const m = await loadModelFromFileAsync(uri, { sha256: v2.sha256 });
        times.loadWithSha256.push(now() - t);
        t = now();
        await m.selfTestAsync();
        times.selfTest.push(now() - t);
        m.dispose();
      }
      const result: Record<string, number | string> = { model: v2.file, bytes: v2.bytes };
      for (const [k, v] of Object.entries(times)) result[k] = Number(median(v).toFixed(2));
      result.sha256 = Number(((result.loadWithSha256 as number) - (result.load as number)).toFixed(2));
      note(`measured (medians of 3): ${JSON.stringify(result)}`);
      new File(Paths.document, 'learnkit-updates.json').write(JSON.stringify(result, null, 2));
    } catch (e) {
      note(`measure: ${(e as Error).message}`);
    } finally {
      setBusy(false);
    }
  }, [manifest, download, note]);

  const measureRef = useRef(measure);
  measureRef.current = measure;

  const meta = model?.metadata as { version?: number; note?: string } | undefined;
  return (
    <ScrollView contentContainerStyle={styles.body}>
      <Text style={styles.title}>Model updates</Text>
      {server ? null : (
        <Text style={styles.bad}>
          No model server: set EXPO_PUBLIC_LEARNKIT_UPDATES_URL, or run from Metro with the server on port 8090.
        </Text>
      )}
      <View style={styles.card}>
        <Text style={styles.label}>In use</Text>
        <Text style={styles.big}>
          {model ? `Version ${meta?.version ?? '?'} (${meta?.note ?? model.steps.join(', ')})` : 'none'}
          {loading ? '  · loading…' : ''}
        </Text>
        {model ? <Text>Example customer: {String(model.predictOne(ROW))}</Text> : null}
        {error ? <Text style={styles.bad}>{error.message}</Text> : null}
      </View>
      <View style={styles.buttons}>
        {(manifest ?? []).map(entry => (
          <Pressable key={entry.file + entry.sha256} disabled={busy} onPress={() => install(entry)} style={styles.button}>
            <Text style={styles.buttonText}>{entry.label}</Text>
          </Pressable>
        ))}
        {manifest ? (
          <Pressable disabled={busy} onPress={measure} style={[styles.button, styles.measure]}>
            <Text style={styles.buttonText}>Measure</Text>
          </Pressable>
        ) : null}
      </View>
      {log.map((line, i) => (
        <Text key={i} style={styles.log}>
          {line}
        </Text>
      ))}
    </ScrollView>
  );
}

const styles = StyleSheet.create({
  body: { padding: 20, gap: 12 },
  title: { fontSize: 22, fontWeight: '700' },
  card: { padding: 14, borderRadius: 12, backgroundColor: colors.card, borderWidth: StyleSheet.hairlineWidth, borderColor: colors.border, gap: 4 },
  label: { color: colors.muted },
  big: { fontSize: 17, fontWeight: '600' },
  bad: { color: colors.bad },
  buttons: { flexDirection: 'row', flexWrap: 'wrap', gap: 8 },
  button: { paddingVertical: 10, paddingHorizontal: 14, borderRadius: 8, backgroundColor: colors.accent },
  measure: { backgroundColor: colors.blue },
  buttonText: { color: colors.onAccent, fontWeight: '600' },
  log: { fontFamily: mono, fontSize: 12, color: colors.muted },
});
