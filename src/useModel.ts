import { useEffect, useState } from 'react';

import { loadModelAsync } from './load';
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
  const [state, setState] = useState<UseModelResult>({
    model: undefined,
    error: undefined,
    loading: source != null,
  });

  useEffect(() => {
    if (source == null) {
      setState({ model: undefined, error: undefined, loading: false });
      return undefined;
    }
    let cancelled = false;
    let loaded: LearnkitModel | undefined;
    setState({ model: undefined, error: undefined, loading: true });
    loadModelAsync(source).then(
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
  }, [source]);

  return state;
}
