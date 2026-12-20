import { LearnkitError } from './errors';
import type { LearnkitModel } from './LearnkitModel';

/** What a model hook returns. */
export interface ModelSlotState {
  /** The model in use: the last one that loaded (and passed `selfTest`). */
  model: LearnkitModel | undefined;
  /** Why the last load failed, if it did. The previous model stays in use. */
  error: LearnkitError | undefined;
  /** A load is in progress. */
  loading: boolean;
}

/**
 * @internal The rules behind `useModel` and `useModelFromFile`, kept apart
 * from React so they can be tested directly.
 *
 * A new model replaces the current one only once it has loaded and, with
 * `verify`, passed `selfTest()`: until then, and if it fails, the current
 * model stays in use. A replaced model is disposed at `commit()` (after the
 * render that stopped using it), and everything at `close()`.
 */
export class ModelSlot<K> {
  private state: ModelSlotState = { model: undefined, error: undefined, loading: false };
  private retired: LearnkitModel[] = [];
  private generation = 0; // bumped by every set() and close(): older loads are dropped
  private closed = false;

  constructor(
    private readonly load: (key: K) => Promise<LearnkitModel>,
    readonly verify: boolean,
    private readonly onChange: (state: ModelSlotState) => void,
    previous?: ModelSlot<K>,
  ) {
    // Taking over from a slot with other settings: its model stays in use
    // (the render that replaces the slot still shows it) until this slot's
    // first load replaces it, and the models it retired wait for commit().
    if (previous) {
      this.state = { model: previous.state.model, error: undefined, loading: false };
      this.retired = previous.retired;
      previous.retired = [];
      previous.state = { model: undefined, error: undefined, loading: false };
      previous.close();
    }
  }

  get current(): ModelSlotState {
    return this.state;
  }

  /** Loads `key` to replace the current model; `null` drops the model. */
  set(key: K | null | undefined): Promise<void> {
    const generation = ++this.generation;
    this.closed = false;
    if (key == null) {
      this.retire();
      this.emit({ model: undefined, error: undefined, loading: false });
      return Promise.resolve();
    }
    this.emit({ model: this.state.model, error: undefined, loading: true });
    return this.loadAndSwap(key, generation);
  }

  /** Disposes the models that have been replaced. */
  commit(): void {
    const retired = this.retired;
    this.retired = [];
    for (const m of retired) if (m !== this.state.model) m.dispose();
  }

  /** Disposes every model and drops loads in progress. */
  close(): void {
    this.closed = true;
    ++this.generation;
    this.retire();
    this.state = { model: undefined, error: undefined, loading: false };
    this.commit();
  }

  private async loadAndSwap(key: K, generation: number): Promise<void> {
    let next: LearnkitModel | undefined;
    try {
      next = await this.load(key);
      if (this.verify && next.hasSample) {
        const r = await next.selfTestAsync();
        if (!r.passed) {
          throw new LearnkitError(
            'self_test_failed',
            `the new model failed selfTest (${r.failureCount} of ${r.values} values differ from scikit-learn)` +
              (this.state.model ? ', so the current model stays in use' : ''),
          );
        }
      }
    } catch (e) {
      next?.dispose();
      if (generation !== this.generation) return;
      this.emit({ model: this.state.model, error: e instanceof LearnkitError ? e : new LearnkitError('internal', String(e)), loading: false });
      return;
    }
    if (generation !== this.generation || this.closed) {
      next.dispose();
      return;
    }
    this.retire();
    this.emit({ model: next, error: undefined, loading: false });
  }

  private retire(): void {
    if (this.state.model) this.retired.push(this.state.model);
  }

  private emit(state: ModelSlotState): void {
    this.state = state;
    if (!this.closed) this.onChange(state);
  }
}
