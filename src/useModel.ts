import { useEffect, useRef, useState } from 'react';

import { loadModelAsync, loadModelFromFileAsync } from './load';
import { ModelSlot, type ModelSlotState } from './modelSlot';
import type { LearnkitModel } from './LearnkitModel';
import type { ModelSource } from './types';

export type UseModelResult = ModelSlotState;

export interface UseModelOptions {
  /**
   * Run `selfTest()` on a model that has a sample before using it, and keep
   * the current model if it fails. Default: `false` for `useModel`, `true`
   * for `useModelFromFile`.
   */
  selfTest?: boolean;
  /** Boosting rounds to use (see `LoadOptions.iterationRange`). */
  iterationRange?: readonly [number, number];
}

export interface UseModelFromFileOptions extends UseModelOptions {
  /** The SHA-256 the file must have (see `loadModelFromFile`). */
  sha256?: string;
}

/**
 * Loads a model off the JS thread for use in a component, and disposes it
 * when the component unmounts.
 *
 * When `source` changes, the current model stays in use until the new one
 * has loaded, then is replaced and disposed. If the new one fails to load,
 * `error` says why and the current model stays.
 *
 * Pass a stable `source` (an imported model file, or a memoized value): a new
 * object on every render reloads the model every render.
 *
 * ```tsx
 * import churnFile from './models/churn.lk.json';
 *
 * function ChurnBadge() {
 *   const { model } = useModel(churnFile);
 *   ...
 * }
 * ```
 */
export function useModel(source: ModelSource | null | undefined, options?: UseModelOptions): UseModelResult {
  const range = options?.iterationRange;
  return useSlot(source, (s: ModelSource) => loadModelAsync(s, { iterationRange: range }), options?.selfTest ?? false, [
    range?.[0],
    range?.[1],
  ]);
}

/**
 * Like `useModel`, for a model file at a path or `file://` URI (see
 * `loadModelFromFile`): the way to use a model the app downloads.
 *
 * When `path` (or `sha256`) changes, the new file replaces the current model
 * only once it has loaded, matched `sha256` if given, and passed
 * `selfTest()` if it has a sample. Until then, and if any of that fails,
 * the current model stays in use and `error` says why. So a bad update
 * never replaces a good model. `null` drops the model.
 *
 * ```tsx
 * function ChurnBadge({ update }: { update: { path: string; sha256: string } }) {
 *   const { model, error } = useModelFromFile(update.path, { sha256: update.sha256 });
 *   ...
 * }
 * ```
 */
export function useModelFromFile(
  path: string | null | undefined,
  options?: UseModelFromFileOptions,
): UseModelResult {
  const sha256 = options?.sha256;
  const range = options?.iterationRange;
  return useSlot(
    path,
    (p: string) => loadModelFromFileAsync(p, { sha256, iterationRange: range }),
    options?.selfTest ?? true,
    [sha256, range?.[0], range?.[1]],
  );
}

function useSlot<K>(
  key: K | null | undefined,
  load: (key: K) => Promise<LearnkitModel>,
  verify: boolean,
  deps: unknown[],
): UseModelResult {
  const [state, setState] = useState<UseModelResult>({ model: undefined, error: undefined, loading: key != null });
  const slot = useRef<ModelSlot<K> | null>(null);
  const loadRef = useRef(load);
  loadRef.current = load;
  if (slot.current === null || slot.current.verify !== verify) {
    // A new setting takes over the old slot's model, not disposing it: this
    // render still returns it.
    slot.current = new ModelSlot<K>((k) => loadRef.current(k), verify, setState, slot.current ?? undefined);
  }
  const s = slot.current;

  // Declared first so that, when effects re-run (React's StrictMode, Fast
  // Refresh), the slot is closed and then loads again.
  useEffect(() => () => s.close(), [s]);

  useEffect(() => {
    void s.set(key);
    // `load` may be a new function each render; it is read through loadRef.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [s, key, ...deps]);

  // A replaced model is disposed after the render that stopped using it.
  useEffect(() => s.commit(), [s, state.model]);

  return state;
}
