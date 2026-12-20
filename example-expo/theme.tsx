// The documentation site's dark theme (docs/site/style.css), shared by the
// example apps and the benchmark (example/src/components/ui.tsx and
// benchmark/src/theme.tsx hold the same colours).
import React from 'react';
import { Platform, Text as RNText, type TextProps } from 'react-native';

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
  blue: '#8FB6FF',
  violet: '#C9A2FF',
};

export const mono = Platform.select({ ios: 'Menlo', default: 'monospace' });

/** React Native's `Text` in the theme's colour: text doesn't inherit one from its view. */
export function Text({ style, ...props }: TextProps) {
  return <RNText {...props} style={[{ color: colors.text }, style]} />;
}
