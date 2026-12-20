/**
 * What went wrong, as a stable code an app can branch on. Messages are for
 * people and may be reworded in any release; the codes only grow.
 *
 * - `bad_input`: the call is wrong: an argument of the wrong type or shape, a
 *   row without one of the model's features, a text value for a number.
 * - `value_error`: a value scikit-learn would refuse too (its `ValueError`):
 *   a category the encoder never saw, a missing value a step doesn't take.
 * - `no_method`: this model doesn't have the method (`predictProba` on a
 *   regressor), or the method isn't available here (`*Async` in a worklet).
 * - `bad_file`: the file is not a valid model: not JSON, cut short, a field
 *   missing or of the wrong shape.
 * - `unsupported`: the file names a step, method, task, feature type or
 *   format version this runtime doesn't know. A newer version of the library
 *   may read it; `inspectModelFile()` answers the same without throwing.
 * - `hash_mismatch`: the file's SHA-256 is not the one passed in.
 * - `io`: the file could not be opened or read.
 * - `disposed`: the model was disposed.
 * - `self_test_failed`: `useModel`'s `verify` option: the new model's answers
 *   differ from the scikit-learn outputs its file carries.
 * - `not_ready`: the web build's module is still loading (`await ready()`).
 * - `not_installed`: the native module isn't in this build of the app.
 * - `internal`: none of the above: out of memory, a failed Web Worker.
 */
export type LearnkitErrorCode =
  | 'bad_input'
  | 'value_error'
  | 'no_method'
  | 'bad_file'
  | 'unsupported'
  | 'hash_mismatch'
  | 'io'
  | 'disposed'
  | 'self_test_failed'
  | 'not_ready'
  | 'not_installed'
  | 'internal';

const PREFIX = '[react-native-learnkit] ';

/**
 * Every error this library throws or rejects with. It is an `Error` whose
 * message starts with "[react-native-learnkit] " and whose `code` says what
 * went wrong.
 *
 * Most errors are made in native code (or in a worklet), where this class
 * doesn't exist, as plain `Error`s with a `code`. `instanceof LearnkitError`
 * is true for those too: it tests for the prefix and a code, not for the
 * constructor.
 */
export class LearnkitError extends Error {
  readonly code: LearnkitErrorCode;

  constructor(code: LearnkitErrorCode, message: string) {
    super(message.startsWith(PREFIX) ? message : PREFIX + message);
    this.name = 'LearnkitError';
    this.code = code;
  }

  static override [Symbol.hasInstance](value: unknown): boolean {
    if (typeof value !== 'object' || value === null) return false;
    const e = value as { message?: unknown; code?: unknown };
    return typeof e.code === 'string' && typeof e.message === 'string' && e.message.startsWith(PREFIX);
  }
}
