/**
 * selfTest() on every parity fixture in the repository, through
 * loadModelAsync and selfTestAsync: on a phone they run on learnkit's worker
 * threads, on the web in its Web Worker. Shared by App.tsx and App.web.tsx.
 */
import { loadModelAsync, type ModelSource } from 'react-native-learnkit';

// Metro's require.context, which React Native's types don't declare.
type RequireContext = { keys(): string[]; (key: string): unknown };
declare const require: { context(dir: string, deep: boolean, filter: RegExp): RequireContext };
const fixtures = require.context('../test/fixtures', false, /\.lk\.json$/);

export type Parity = { passed: number; total: number; values: number; failed: string[] };

export async function checkParity(): Promise<Parity> {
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
