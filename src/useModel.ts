import { useEffect, useState } from 'react';

import { loadModelAsync, loadModelFromFileAsync } from './load';
import type { LearnkitModel } from './LearnkitModel';
import type { ModelSource } from './types';

export interface UseModelResult {
  /** The loaded model, once ready. */
  model: LearnkitModel | undefined;
  /** Why loading failed, if it did. */
  error: Error | undefined;
  loading: boolean;
}

/**
 * Loads a model off the JS thread for use in a component, and disposes it
 * when the component unmounts or `source` changes.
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
export function useModel(source: ModelSource | null | undefined): UseModelResult {
  return useLoadedModel(source, loadModelAsync);
}

/**
 * Like `useModel`, for a model file at a path or `file://` URI (see
 * `loadModelFromFile`). Reloads when `path` changes; `null` loads nothing,
 * for example while the file is still downloading.
 *
 * ```tsx
 * function ChurnBadge({ modelPath }: { modelPath: string | null }) {
 *   const { model, error } = useModelFromFile(modelPath);
 *   ...
 * }
 * ```
 */
export function useModelFromFile(path: string | null | undefined): UseModelResult {
  return useLoadedModel(path, loadModelFromFileAsync);
}

// Loads `key` with `load` off the JS thread; reloads when `key` changes and
// disposes the model on change and on unmount.
function useLoadedModel<K>(key: K | null | undefined, load: (key: K) => Promise<LearnkitModel>): UseModelResult {
  const [state, setState] = useState<UseModelResult>({
    model: undefined,
    error: undefined,
    loading: key != null,
  });

  useEffect(() => {
    if (key == null) {
      setState({ model: undefined, error: undefined, loading: false });
      return undefined;
    }
    let cancelled = false;
    let loaded: LearnkitModel | undefined;
    setState({ model: undefined, error: undefined, loading: true });
    load(key).then(
      (model) => {
        if (cancelled) {
          model.dispose();
          return;
        }
        loaded = model;
        setState({ model, error: undefined, loading: false });
      },
      (e: unknown) => {
        if (cancelled) return;
        setState({ model: undefined, error: e instanceof Error ? e : new Error(String(e)), loading: false });
      },
    );
    return () => {
      cancelled = true;
      loaded?.dispose();
    };
    // `load` is one of the module's loaders, the same on every render.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key]);

  return state;
}
