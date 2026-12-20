import React from 'react';
import { Platform, Pressable, StyleSheet, Text, View } from 'react-native';

// The documentation site's dark theme (docs/site/style.css), shared by the
// example apps and the benchmark.
export const colors = {
  background: '#09130F',
  card: '#0F1F1B',
  raised: '#162B25',
  text: '#E6F1ED',
  muted: '#93AEA6',
  border: '#1F3832',
  accent: '#5FD0B5',
  onAccent: '#062019',
  good: '#5FD0B5',
  warn: '#FFAD7A',
  bad: '#FF7B7B',
};

export const mono = Platform.select({ ios: 'Menlo', default: 'monospace' });

export function Card({
  title,
  subtitle,
  children,
}: {
  title: string;
  subtitle?: string;
  children: React.ReactNode;
}) {
  return (
    <View style={styles.card}>
      <Text style={styles.cardTitle}>{title}</Text>
      {subtitle ? <Text style={styles.cardSubtitle}>{subtitle}</Text> : null}
      <View style={styles.cardBody}>{children}</View>
    </View>
  );
}

type StepperProps = {
  label: string;
  value: number | null;
  step: number;
  min: number;
  max: number;
  decimals?: number;
  unit?: string;
  onChange: (value: number) => void;
};

/** A labelled -/+ control. `null` renders as "unknown". */
export function Stepper({
  label,
  value,
  step,
  min,
  max,
  decimals = 0,
  unit = '',
  onChange,
}: StepperProps) {
  const current = value ?? min;
  const set = (v: number) =>
    onChange(Math.min(max, Math.max(min, Number(v.toFixed(decimals + 2)))));
  return (
    <View style={styles.stepperRow}>
      <Text style={styles.stepperLabel}>{label}</Text>
      <View style={styles.stepperControls}>
        <StepButton
          label="−"
          onPress={() => set(current - step)}
          disabled={value !== null && current <= min}
        />
        <Text style={styles.stepperValue} testID={`value-${label}`}>
          {value === null ? 'unknown' : `${value.toFixed(decimals)}${unit}`}
        </Text>
        <StepButton
          label="+"
          onPress={() => set(current + step)}
          disabled={value !== null && current >= max}
        />
      </View>
    </View>
  );
}

function StepButton({
  label,
  onPress,
  disabled,
}: {
  label: string;
  onPress: () => void;
  disabled?: boolean;
}) {
  return (
    <Pressable
      accessibilityRole="button"
      accessibilityLabel={label === '+' ? 'increase' : 'decrease'}
      onPress={onPress}
      disabled={disabled}
      style={({ pressed }) => [
        styles.stepButton,
        pressed && styles.pressed,
        disabled && styles.disabled,
      ]}
    >
      <Text style={styles.stepButtonText}>{label}</Text>
    </Pressable>
  );
}

export function Button({
  title,
  onPress,
  disabled,
}: {
  title: string;
  onPress: () => void;
  disabled?: boolean;
}) {
  return (
    <Pressable
      accessibilityRole="button"
      onPress={onPress}
      disabled={disabled}
      style={({ pressed }) => [
        styles.button,
        pressed && styles.pressed,
        disabled && styles.disabled,
      ]}
    >
      <Text style={styles.buttonText}>{title}</Text>
    </Pressable>
  );
}

export function Chip({
  title,
  active,
  onPress,
}: {
  title: string;
  active?: boolean;
  onPress: () => void;
}) {
  return (
    <Pressable
      onPress={onPress}
      style={[styles.chip, active && styles.chipActive]}
    >
      <Text style={[styles.chipText, active && styles.chipTextActive]}>
        {title}
      </Text>
    </Pressable>
  );
}

/** A labelled horizontal bar for a probability in [0, 1]. */
export function ProbabilityBar({
  label,
  value,
  color,
}: {
  label: string;
  value: number;
  color: string;
}) {
  return (
    <View style={styles.barRow}>
      <View style={styles.barHeader}>
        <Text style={styles.barLabel}>{label}</Text>
        <Text style={styles.barValue}>{(value * 100).toFixed(1)}%</Text>
      </View>
      <View style={styles.barTrack}>
        <View
          style={[
            styles.barFill,
            {
              width: `${Math.max(0, Math.min(1, value)) * 100}%`,
              backgroundColor: color,
            },
          ]}
        />
      </View>
    </View>
  );
}

export function Stat({ label, value }: { label: string; value: string }) {
  return (
    <View style={styles.stat}>
      <Text style={styles.statValue}>{value}</Text>
      <Text style={styles.statLabel}>{label}</Text>
    </View>
  );
}

const styles = StyleSheet.create({
  card: {
    backgroundColor: colors.card,
    borderRadius: 14,
    padding: 16,
    marginBottom: 16,
    borderWidth: StyleSheet.hairlineWidth,
    borderColor: colors.border,
  },
  cardTitle: { fontSize: 18, fontWeight: '700', color: colors.text, letterSpacing: -0.2 },
  cardSubtitle: { fontSize: 13, color: colors.muted, marginTop: 2 },
  cardBody: { marginTop: 12 },
  stepperRow: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
    paddingVertical: 5,
  },
  stepperLabel: { fontSize: 14, color: colors.text, flex: 1 },
  stepperControls: { flexDirection: 'row', alignItems: 'center' },
  stepperValue: {
    width: 84,
    textAlign: 'center',
    fontSize: 15,
    fontVariant: ['tabular-nums'],
    color: colors.text,
  },
  stepButton: {
    width: 34,
    height: 34,
    borderRadius: 17,
    backgroundColor: colors.raised,
    alignItems: 'center',
    justifyContent: 'center',
  },
  stepButtonText: { fontSize: 20, color: colors.accent, fontWeight: '600' },
  button: {
    backgroundColor: colors.accent,
    borderRadius: 10,
    paddingVertical: 12,
    alignItems: 'center',
  },
  buttonText: { color: colors.onAccent, fontWeight: '600', fontSize: 15 },
  pressed: { opacity: 0.6 },
  disabled: { opacity: 0.35 },
  chip: {
    paddingHorizontal: 12,
    paddingVertical: 6,
    borderRadius: 16,
    borderWidth: 1,
    borderColor: colors.border,
    marginRight: 8,
    marginBottom: 8,
  },
  chipActive: { backgroundColor: colors.accent, borderColor: colors.accent },
  chipText: { color: colors.text, fontSize: 13 },
  chipTextActive: { color: colors.onAccent, fontWeight: '600' },
  barRow: { marginVertical: 5 },
  barHeader: {
    flexDirection: 'row',
    justifyContent: 'space-between',
    marginBottom: 4,
  },
  barLabel: { fontSize: 14, color: colors.text },
  barValue: {
    fontSize: 14,
    color: colors.text,
    fontVariant: ['tabular-nums'],
    fontWeight: '600',
  },
  barTrack: {
    height: 10,
    borderRadius: 5,
    backgroundColor: colors.raised,
    overflow: 'hidden',
  },
  barFill: { height: 10, borderRadius: 5 },
  stat: { flex: 1, alignItems: 'center' },
  statValue: {
    fontSize: 18,
    fontWeight: '700',
    color: colors.text,
    fontVariant: ['tabular-nums'],
  },
  statLabel: {
    fontSize: 12,
    color: colors.muted,
    marginTop: 2,
    textAlign: 'center',
  },
});
