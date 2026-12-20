/**
 * The Messages tab: a support inbox's message router (TF-IDF and logistic
 * regression, scripts/train_message_model.py) scoring what you type, on
 * every keystroke, on the JS thread. checkMessages() is the launch check:
 * the model's parity sample, and the time to score one message.
 */
import { useMemo, useState } from 'react';
import { Pressable, ScrollView, StyleSheet, TextInput, View } from 'react-native';
import { Text, colors } from './theme';
import { loadModelAsync, type LearnkitModel } from 'react-native-learnkit';

import messagesFile from './models/messages.lk.json';

declare const performance: { now(): number };

/** Messages to try, in the languages the model was trained on. */
export const EXAMPLES = [
  'Where is my order? It was supposed to arrive Monday 😡',
  'Me cobraron dos veces este mes, necesito un reembolso',
  "Je n'arrive pas à me connecter, mot de passe oublié",
  'Danke für die schnelle Hilfe, tolle App!',
  '荷物が届きません。注文番号は4471です',
  'CONGRATULATIONS!!! You WON a free iPhone, click here',
];

/** The v0.7 target: one message in under 1 ms on a Pixel 7. */
const TARGET_US = 1000;

/**
 * Microseconds per call of predictProbaOne on each message: `rounds` calls
 * timed together (a single call is below the clock's useful resolution),
 * after a warm-up. Returns the median over the messages.
 */
export function timeMessages(model: LearnkitModel, messages: readonly string[], rounds = 200): number {
  const perMessage = messages.map(message => {
    const row = { message };
    for (let i = 0; i < 20; i++) model.predictProbaOne(row);
    const t = performance.now();
    for (let i = 0; i < rounds; i++) model.predictProbaOne(row);
    return ((performance.now() - t) * 1000) / rounds;
  });
  perMessage.sort((a, b) => a - b);
  return perMessage[Math.floor(perMessage.length / 2)] as number;
}

export type MessageChecks = { results: { name: string; ok: boolean; detail: string }[] };

export async function checkMessages(): Promise<MessageChecks> {
  const results: MessageChecks['results'] = [];
  try {
    const model = await loadModelAsync(messagesFile);
    const test = model.selfTest();
    results.push({
      name: 'message router matches scikit-learn',
      ok: test.passed,
      detail: `${test.values} values, ${test.failureCount} differ`,
    });
    const top = model.predictOne({ message: EXAMPLES[0] as string });
    results.push({ name: 'routes a delivery question', ok: top === 'delivery', detail: String(top) });
    const us = timeMessages(model, EXAMPLES);
    // Only a release build says anything about the target: a debug build
    // runs the C++ unoptimized.
    results.push({
      name: 'one message (predictProbaOne)',
      ok: __DEV__ || us < TARGET_US,
      detail: `${us.toFixed(1)} µs, median of ${EXAMPLES.length} messages${__DEV__ ? ' (debug build)' : ''}`,
    });
    model.dispose();
  } catch (e: any) {
    results.push({ name: 'message router', ok: false, detail: String(e?.message ?? e) });
  }
  const passed = results.filter(r => r.ok).length;
  console.log(`[learnkit-expo] messages: ${passed}/${results.length} passed`);
  for (const r of results) console.log(`[learnkit-expo] messages: ${r.name}: ${r.detail}`);
  return { results };
}

export function Messages({ model, error }: { model: LearnkitModel | null; error: Error | null }) {
  const [text, setText] = useState(EXAMPLES[0] as string);

  // Scored on every keystroke, synchronously: one message takes microseconds.
  const scored = useMemo(() => {
    if (!model) return null;
    const proba = model.predictProbaOne({ message: text }) as number[];
    const classes = (model.classes ?? []) as string[];
    const ranked = classes.map((c, i) => ({ c, p: proba[i] as number })).sort((a, b) => b.p - a.p);
    return { ranked };
  }, [model, text]);

  const timing = useMemo(() => (model ? timeMessages(model, [text], 100) : null), [model, text]);

  return (
    <ScrollView contentContainerStyle={styles.content} keyboardShouldPersistTaps="handled">
      <Text style={styles.title}>Message router</Text>
      <Text style={styles.meta}>
        TfidfVectorizer (words and word pairs) → LogisticRegression, scored as you type
      </Text>
      <TextInput
        style={styles.input}
        value={text}
        onChangeText={setText}
        multiline
        placeholder="Type a message to support…"
        placeholderTextColor={colors.muted}
        selectionColor={colors.accent}
        autoCorrect={false}
      />
      <View style={styles.examples}>
        {EXAMPLES.map(e => (
          <Pressable key={e} onPress={() => setText(e)} style={styles.example}>
            <Text numberOfLines={1} style={styles.exampleText}>
              {e}
            </Text>
          </Pressable>
        ))}
      </View>
      {error ? <Text style={styles.bad}>{error.message}</Text> : null}
      {scored ? (
        <View style={styles.card}>
          {scored.ranked.map(({ c, p }, i) => (
            <View key={c} style={styles.bar}>
              <Text style={[styles.label, i === 0 && styles.top]}>{c}</Text>
              <View style={styles.track}>
                <View style={[styles.fill, { width: `${(p * 100).toFixed(1)}%` as `${number}%` }, i === 0 && styles.fillTop]} />
              </View>
              <Text style={styles.percent}>{(p * 100).toFixed(1)}%</Text>
            </View>
          ))}
          <Text style={styles.meta}>
            {timing === null ? '' : `${timing.toFixed(1)} µs per call (mean of 100)`}
            {__DEV__ ? ' · debug build: C++ unoptimized' : ''}
          </Text>
        </View>
      ) : (
        <Text>loading…</Text>
      )}
    </ScrollView>
  );
}

const styles = StyleSheet.create({
  content: { padding: 20, paddingTop: 14, gap: 12 },
  title: { fontSize: 22, fontWeight: '800' },
  meta: { color: colors.muted, fontSize: 12 },
  input: {
    minHeight: 80,
    borderRadius: 10,
    borderWidth: 1,
    borderColor: colors.border,
    padding: 12,
    fontSize: 16,
    color: colors.text,
    backgroundColor: colors.card,
    textAlignVertical: 'top',
  },
  examples: { flexDirection: 'row', flexWrap: 'wrap', gap: 6 },
  example: { backgroundColor: colors.raised, borderRadius: 14, paddingVertical: 5, paddingHorizontal: 10, maxWidth: '100%' },
  exampleText: { fontSize: 12 },
  card: { backgroundColor: colors.card, borderWidth: StyleSheet.hairlineWidth, borderColor: colors.border, borderRadius: 12, padding: 14, gap: 8 },
  bar: { flexDirection: 'row', alignItems: 'center', gap: 8 },
  label: { width: 70, fontSize: 13 },
  top: { fontWeight: '700' },
  track: { flex: 1, height: 10, borderRadius: 5, backgroundColor: colors.raised, overflow: 'hidden' },
  fill: { height: 10, backgroundColor: colors.muted },
  fillTop: { backgroundColor: colors.accent },
  percent: { width: 52, textAlign: 'right', fontSize: 13, fontVariant: ['tabular-nums'] },
  bad: { color: colors.bad },
});
