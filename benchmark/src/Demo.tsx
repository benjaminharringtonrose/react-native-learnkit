/**
 * A side-by-side demo for recording: the churn pipeline run by learnkit and
 * by ONNX Runtime on the same phone. Change a subscriber and both score it;
 * race 10,000 one-row calls; compare both with scikit-learn on 1,000 rows.
 *
 * Every number on screen is measured here, on this device, as it runs.
 * Build it in Release: a Debug build's numbers mean nothing.
 */
import { File, Paths } from 'expo-file-system';
import type { InferenceSession } from 'onnxruntime-react-native';
import { useEffect, useRef, useState } from 'react';
import { Platform, Pressable, ScrollView, StyleSheet, View } from 'react-native';
import { Text, colors } from './theme';
import { loadModel, type LearnkitModel, type Row } from 'react-native-learnkit';

import { base64ToBytes, FETCH, onnx, onnxFeeds } from './bench';
import churnFile from './models/churn.lk.json';
import { churnOnnx } from './models/churnOnnx';
import { testRows } from './models/rows';

declare const performance: { now(): number };
const now = () => performance.now();

const PLANS = ['free', 'pro', 'team', 'enterprise'];
const DEVICES = ['ios', 'android', 'web'];
const RACE_ROWS = 10_000;
// The single-call timing: BATCHES runs of BATCH_MS each, the median shown.
const BATCHES = 5;
const BATCH_MS = 10;
const median = (xs: number[]) => [...xs].sort((a, b) => a - b)[Math.floor(xs.length / 2)];
/** Rows within this of scikit-learn's probability count as matching (as docs/compared-with-onnx.md). */
const MATCH = 1e-9;

type Subscriber = {
  plan: string;
  device: string;
  tenure_months: number;
  monthly_spend: number | null;
  support_tickets: number;
};

type Scored = { lk: number; lkUs: number; ort: number | null; ortUs: number | null };
type Lane = { done: number; ms: number };
type Parity = { lkMatch: number; lkMax: number; ortMatch: number; ortMax: number } | null;

const LK = colors.accent;
const ORT = colors.muted;

const fmtTime = (us: number) => (us < 1000 ? `${us.toFixed(us < 10 ? 1 : 0)} µs` : `${(us / 1000).toFixed(us < 10_000 ? 2 : 1)} ms`);
const fmtMs = (ms: number) => (ms < 1000 ? `${ms.toFixed(ms < 10 ? 1 : 0)} ms` : `${(ms / 1000).toFixed(2)} s`);
const count = (n: number) => n.toLocaleString('en-US');

export default function Demo({ benchmarkRunning, autoRace }: { benchmarkRunning: boolean; autoRace?: boolean }) {
  const lk = useRef<LearnkitModel | null>(null);
  const ort = useRef<InferenceSession | null>(null);
  const churn = useRef(0);
  const width = useRef(2);
  const [ready, setReady] = useState(false);
  const [who, setWho] = useState<Subscriber>({
    plan: 'pro',
    device: 'ios',
    tenure_months: 14,
    monthly_spend: 20,
    support_tickets: 2,
  });
  const [scored, setScored] = useState<Scored | null>(null);
  const [parity, setParity] = useState<Parity>(null);
  const [race, setRace] = useState<{ lk: Lane; ort: Lane } | null>(null);
  const [racing, setRacing] = useState(false);

  // What the screen shows, also in Documents/learnkit-demo.json (a Release build logs nothing).
  useEffect(() => {
    new File(Paths.document, 'learnkit-demo.json').write(JSON.stringify({ scored, race, parity }));
  }, [scored, race, parity]);

  // Load both once.
  useEffect(() => {
    let live = true;
    (async () => {
      const model = loadModel(churnFile);
      lk.current = model;
      churn.current = (model.classes ?? []).indexOf('churn');
      width.current = (model.classes ?? []).length;
      if (onnx) ort.current = await onnx.InferenceSession.create(base64ToBytes(churnOnnx.base64));
      if (!live) return;
      setReady(true);
      setParity(await checkParity());
      if (autoRace) setTimeout(runRace, 1500);
    })();
    return () => {
      live = false;
      lk.current?.dispose();
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // Score the subscriber on both whenever it changes, once the parity check
  // (which also uses the session) is done. One call's time is the median of
  // five batches, each as many calls as fit in BATCH_MS: a short run (200
  // learnkit calls are under half a millisecond) moves with any garbage
  // collection or render that lands in it.
  useEffect(() => {
    if (!ready || !parity) return;
    let live = true;
    (async () => {
      const row = who as unknown as Row;
      const model = lk.current!;
      let p: number[] = [];
      const lkBatches: number[] = [];
      for (let i = 0; i < 20; i++) p = model.predictProbaOne(row) as number[];
      for (let b = 0; b < BATCHES; b++) {
        let n = 0;
        const t = now();
        while (now() - t < BATCH_MS) {
          for (let i = 0; i < 50; i++) p = model.predictProbaOne(row) as number[];
          n += 50;
        }
        lkBatches.push(((now() - t) * 1000) / n);
      }
      const lkUs = median(lkBatches);
      let ortP: number | null = null;
      let ortUs: number | null = null;
      if (ort.current) {
        const session = ort.current;
        for (let i = 0; i < 5; i++) await session.run(onnxFeeds([row]), FETCH);
        let out: Float32Array | null = null;
        const ortBatches: number[] = [];
        for (let b = 0; b < BATCHES && live; b++) {
          let n = 0;
          const t = now();
          while (now() - t < BATCH_MS) {
            out = (await session.run(onnxFeeds([row]), FETCH)).probabilities!.data as Float32Array;
            n++;
          }
          ortBatches.push(((now() - t) * 1000) / n);
        }
        if (out) {
          ortUs = median(ortBatches);
          ortP = out[churn.current] as number;
        }
      }
      if (live) setScored({ lk: p[churn.current] as number, lkUs, ort: ortP, ortUs });
    })();
    return () => {
      live = false;
    };
  }, [who, ready, parity]);

  async function checkParity(): Promise<Parity> {
    const rows = testRows.rows as Row[];
    const want = testRows.expectedChurn as number[];
    const lkP = lk.current!.predictProba(rows) as number[][];
    const ortP = ort.current ? ((await ort.current.run(onnxFeeds(rows), FETCH)).probabilities!.data as Float32Array) : null;
    let lkMatch = 0, lkMax = 0, ortMatch = 0, ortMax = 0;
    want.forEach((w, i) => {
      const a = Math.abs((lkP[i] as number[])[churn.current] as number - w);
      lkMax = Math.max(lkMax, a);
      if (a <= MATCH) lkMatch++;
      if (ortP) {
        const b = Math.abs((ortP[i * width.current + churn.current] as number) - w);
        ortMax = Math.max(ortMax, b);
        if (b <= MATCH) ortMatch++;
      }
    });
    return { lkMatch, lkMax, ortMatch: ortP ? ortMatch : -1, ortMax };
  }

  // 10,000 one-row calls each: learnkit first (sync), then ONNX Runtime, live.
  // Only the calls are timed; the screen updates between batches of calls.
  async function runRace() {
    if (racing || !lk.current) return;
    setRacing(true);
    const rows = testRows.rows as Row[];
    const lane = { lk: { done: 0, ms: 0 }, ort: { done: 0, ms: 0 } };
    setRace({ lk: { ...lane.lk }, ort: { ...lane.ort } });
    await frame();
    const model = lk.current;
    for (let i = 0; i < 20; i++) model.predictProbaOne(rows[i] as Row);
    while (lane.lk.done < RACE_ROWS) {
      const t = now();
      const end = Math.min(lane.lk.done + 1000, RACE_ROWS);
      for (let i = lane.lk.done; i < end; i++) model.predictProbaOne(rows[i % rows.length] as Row);
      lane.lk.ms += now() - t;
      lane.lk.done = end;
      setRace({ lk: { ...lane.lk }, ort: { ...lane.ort } });
      await frame();
    }
    const session = ort.current;
    if (session) {
      for (let i = 0; i < 5; i++) await session.run(onnxFeeds([rows[i] as Row]), FETCH);
      while (lane.ort.done < RACE_ROWS) {
        const t = now();
        const end = Math.min(lane.ort.done + 50, RACE_ROWS);
        for (let i = lane.ort.done; i < end; i++) await session.run(onnxFeeds([rows[i % rows.length] as Row]), FETCH);
        lane.ort.ms += now() - t;
        lane.ort.done = end;
        setRace({ lk: { ...lane.lk }, ort: { ...lane.ort } });
        await frame();
      }
    }
    setRacing(false);
  }

  const set = (patch: Partial<Subscriber>) => setWho((w) => ({ ...w, ...patch }));
  const diff = scored && scored.ort != null ? Math.abs(scored.lk - scored.ort) : null;
  const flips = scored && scored.ort != null && scored.lk >= 0.5 !== scored.ort >= 0.5;

  return (
    <ScrollView contentContainerStyle={styles.content}>
      <Text style={styles.title}>Same model. Same phone.</Text>
      <Text style={styles.lede}>
        A scikit-learn pipeline (ColumnTransformer, imputer, scaler, 100-tree random forest), run two ways on this{' '}
        {Platform.OS === 'ios' ? 'iPhone' : 'phone'}.
      </Text>

      <View style={styles.card}>
        <Text style={styles.cardTitle}>A subscriber</Text>
        <Chips values={PLANS} value={who.plan} onChange={(plan) => set({ plan })} />
        <Chips values={DEVICES} value={who.device} onChange={(device) => set({ device })} />
        <Stepper label="Months subscribed" value={who.tenure_months} step={1} min={0} onChange={(v) => set({ tenure_months: v })} />
        <Stepper
          label="Monthly spend"
          value={who.monthly_spend}
          step={5}
          min={0}
          onChange={(v) => set({ monthly_spend: v })}
          onMissing={() => set({ monthly_spend: who.monthly_spend == null ? 20 : null })}
        />
        <Stepper label="Support tickets" value={who.support_tickets} step={1} min={0} onChange={(v) => set({ support_tickets: v })} />
      </View>

      <View style={styles.pair}>
        <Side
          name="learnkit"
          color={LK}
          big={scored ? `${(scored.lk * 100).toFixed(2)}%` : '…'}
          line={scored ? `${scored.lk.toFixed(6)}` : ''}
          time={scored ? fmtTime(scored.lkUs) : ''}
          foot="sync, on the JS thread"
        />
        <Side
          name="ONNX Runtime"
          color={ORT}
          big={scored?.ort != null ? `${(scored.ort * 100).toFixed(2)}%` : onnx ? '…' : 'not linked'}
          line={scored?.ort != null ? `${scored.ort.toFixed(6)}` : ''}
          time={scored?.ortUs != null ? fmtTime(scored.ortUs) : ''}
          foot="async, float32"
        />
      </View>
      <Text style={styles.caption}>
        Chance of churning, and the time for one call.
        {diff != null ? ` They differ by ${diff.toExponential(1)}${flips ? ': the prediction flips' : ''}.` : ''}
      </Text>

      <View style={styles.card}>
        <Text style={styles.cardTitle}>Score {count(RACE_ROWS)} rows, one call each</Text>
        <Bar name="learnkit" color={LK} lane={race?.lk} />
        <Bar name="ONNX Runtime" color={ORT} lane={onnx ? race?.ort : undefined} missing={!onnx} />
        {race && !racing && race.ort.ms > 0 ? (
          <Text style={styles.verdict}>learnkit was {(race.ort.ms / race.lk.ms).toFixed(0)}× faster</Text>
        ) : null}
        <Pressable
          onPress={runRace}
          disabled={!ready || racing || benchmarkRunning}
          style={[styles.button, (!ready || racing || benchmarkRunning) && styles.buttonOff]}
        >
          <Text style={styles.buttonText}>{benchmarkRunning ? 'Benchmark running…' : racing ? 'Racing…' : race ? 'Race again' : 'Race'}</Text>
        </Pressable>
      </View>

      <View style={styles.card}>
        <Text style={styles.cardTitle}>Same answers as scikit-learn? 1,000 held-out rows</Text>
        <Match name="learnkit" color={LK} n={parity?.lkMatch} max={parity?.lkMax} />
        <Match name="ONNX Runtime" color={ORT} n={parity && parity.ortMatch >= 0 ? parity.ortMatch : undefined} max={parity?.ortMax} />
        <Text style={styles.note}>Rows within 1e-9 of scikit-learn's churn probability, and the largest difference.</Text>
      </View>
    </ScrollView>
  );
}

const frame = () => new Promise<void>((resolve) => requestAnimationFrame(() => resolve()));

function Chips({ values, value, onChange }: { values: string[]; value: string; onChange: (v: string) => void }) {
  return (
    <View style={styles.chips}>
      {values.map((v) => (
        <Pressable key={v} onPress={() => onChange(v)} style={[styles.chip, v === value && styles.chipOn]}>
          <Text style={[styles.chipText, v === value && styles.chipTextOn]}>{v}</Text>
        </Pressable>
      ))}
    </View>
  );
}

function Stepper(props: {
  label: string;
  value: number | null;
  step: number;
  min: number;
  onChange: (v: number) => void;
  onMissing?: () => void;
}) {
  const { label, value, step, min, onChange, onMissing } = props;
  return (
    <View style={styles.stepper}>
      <Text style={styles.stepLabel}>{label}</Text>
      {onMissing ? (
        <Pressable onPress={onMissing} style={[styles.chip, value == null && styles.chipOn]}>
          <Text style={[styles.chipText, value == null && styles.chipTextOn]}>missing</Text>
        </Pressable>
      ) : null}
      <Pressable onPress={() => value != null && onChange(Math.max(min, value - step))} style={styles.stepButton}>
        <Text style={styles.stepButtonText}>−</Text>
      </Pressable>
      <Text style={styles.stepValue}>{value == null ? 'null' : value}</Text>
      <Pressable onPress={() => onChange((value ?? 0) + step)} style={styles.stepButton}>
        <Text style={styles.stepButtonText}>+</Text>
      </Pressable>
    </View>
  );
}

function Side(props: { name: string; color: string; big: string; line: string; time: string; foot: string }) {
  return (
    <View style={[styles.side, { borderColor: props.color }]}>
      <Text style={[styles.sideName, { color: props.color }]}>{props.name}</Text>
      <Text style={styles.big}>{props.big}</Text>
      <Text style={styles.digits}>{props.line}</Text>
      <Text style={[styles.time, { color: props.color }]}>{props.time}</Text>
      <Text style={styles.note}>{props.foot}</Text>
    </View>
  );
}

function Bar({ name, color, lane, missing }: { name: string; color: string; lane?: Lane; missing?: boolean }) {
  const share = lane ? lane.done / RACE_ROWS : 0;
  return (
    <View style={styles.bar}>
      <View style={styles.barHead}>
        <Text style={[styles.barName, { color }]}>{name}</Text>
        <Text style={styles.barValue}>
          {missing ? 'not linked' : lane ? `${count(lane.done)} · ${fmtMs(lane.ms)}` : ''}
        </Text>
      </View>
      <View style={styles.track}>
        <View style={[styles.fill, { width: `${share * 100}%`, backgroundColor: color }]} />
      </View>
    </View>
  );
}

function Match({ name, color, n, max }: { name: string; color: string; n?: number; max?: number }) {
  return (
    <View style={styles.barHead}>
      <Text style={[styles.barName, { color }]}>{name}</Text>
      <Text style={styles.barValue}>
        {n == null ? '…' : `${count(n)} of 1,000 · largest ${max === 0 ? '0' : max!.toExponential(1)}`}
      </Text>
    </View>
  );
}

const styles = StyleSheet.create({
  content: { padding: 16, paddingTop: 12, gap: 12, paddingBottom: 48 },
  title: { fontSize: 28, fontWeight: '800' },
  lede: { fontSize: 14, color: colors.muted },
  card: { backgroundColor: colors.card, borderWidth: StyleSheet.hairlineWidth, borderColor: colors.border, borderRadius: 12, padding: 12, gap: 10 },
  cardTitle: { fontSize: 15, fontWeight: '700' },
  chips: { flexDirection: 'row', flexWrap: 'wrap', gap: 6 },
  chip: { paddingHorizontal: 12, paddingVertical: 6, borderRadius: 16, backgroundColor: colors.raised },
  chipOn: { backgroundColor: colors.accent },
  chipText: { fontSize: 13, color: colors.text },
  chipTextOn: { color: colors.onAccent },
  stepper: { flexDirection: 'row', alignItems: 'center', gap: 8 },
  stepLabel: { flex: 1, fontSize: 14 },
  stepButton: { width: 36, height: 32, borderRadius: 8, backgroundColor: colors.raised, alignItems: 'center', justifyContent: 'center' },
  stepButtonText: { fontSize: 18, fontWeight: '700' },
  stepValue: { width: 44, textAlign: 'center', fontSize: 15, fontWeight: '700', fontVariant: ['tabular-nums'] },
  pair: { flexDirection: 'row', gap: 10 },
  side: { flex: 1, borderWidth: 2, borderRadius: 12, padding: 12, gap: 2 },
  sideName: { fontSize: 15, fontWeight: '800' },
  big: { fontSize: 30, fontWeight: '800', fontVariant: ['tabular-nums'] },
  digits: { fontSize: 13, color: colors.muted, fontVariant: ['tabular-nums'] },
  time: { fontSize: 20, fontWeight: '800', marginTop: 6, fontVariant: ['tabular-nums'] },
  caption: { fontSize: 12, color: colors.muted, marginTop: -4 },
  bar: { gap: 4 },
  barHead: { flexDirection: 'row', justifyContent: 'space-between', gap: 8 },
  barName: { fontSize: 14, fontWeight: '800' },
  barValue: { fontSize: 14, fontWeight: '700', fontVariant: ['tabular-nums'] },
  track: { height: 14, borderRadius: 7, backgroundColor: colors.raised, overflow: 'hidden' },
  fill: { height: 14, borderRadius: 7 },
  verdict: { fontSize: 18, fontWeight: '800', color: LK },
  button: { backgroundColor: colors.accent, borderRadius: 10, paddingVertical: 12, alignItems: 'center' },
  buttonOff: { opacity: 0.4 },
  buttonText: { color: colors.onAccent, fontSize: 16, fontWeight: '700' },
  note: { fontSize: 11, color: colors.muted },
});
