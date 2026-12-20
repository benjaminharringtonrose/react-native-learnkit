---
title: Errors
group: Guides
---

# Errors

Everything the library throws, and every promise it rejects with, is a `LearnkitError`: an `Error` whose message starts with `[react-native-learnkit] ` and whose `code` says what went wrong.

```ts
import { LearnkitError, loadModelFromFileAsync } from 'react-native-learnkit';

try {
  model = await loadModelFromFileAsync(path, { sha256 });
} catch (e) {
  if (e instanceof LearnkitError && e.code === 'hash_mismatch') {
    await downloadAgain(); // not the file the server described
  } else if (e instanceof LearnkitError && e.code === 'unsupported') {
    keepTheBundledModel(); // written for a newer version of the library
  } else {
    throw e;
  }
}
```

Branch on the code, never on the message. Messages are written for people: they name the field, feature, row or step at fault, and they may be reworded in any release. The codes are part of the API: from 1.0 a code is never renamed or given another meaning, and a new one is a minor release.

## The codes

| Code | What happened | What an app can do |
|---|---|---|
| `bad_input` | The call is wrong: an argument of the wrong type or shape, a row without one of the model's features, text where a number belongs, a `Float64Array` of the wrong length, a path that isn't a file's | A bug in the calling code, or input that needs validating before it reaches the model |
| `value_error` | A value scikit-learn would refuse too, with its `ValueError`: a category the encoder never saw (with `handle_unknown="error"`), a missing value in a step that takes none, a negative number for `NMF`. The message names the row, the column and the step | Show the user which value was refused, or fall back to a default answer |
| `no_method` | The model doesn't have the method (`predictProba` on a regressor; `model.methods` lists what it has), or the method isn't available here: an `*Async` method in a worklet, `loadModelFromFile` on the web | Check `model.methods` first |
| `bad_file` | The file is not a valid model: not JSON, cut short, a field missing or of the wrong shape | Download it again, or keep the model in use |
| `unsupported` | The file is well formed but names something this runtime doesn't know: a step, a method, a task, a feature type, a newer `schema_version`, a booster objective | Keep the model in use until the app is updated. [`inspectModelFile`](api-reference.md#loaders) answers the same question without throwing |
| `hash_mismatch` | The file's SHA-256 isn't the `sha256` passed in | Download it again |
| `io` | The file couldn't be opened or read | Check the path; download it again |
| `disposed` | The model was disposed | Load it again |
| `self_test_failed` | `useModel` and `useModelFromFile` with `selfTest`: the new model's answers differ from the scikit-learn outputs its file carries, so it wasn't put into use | Keep the model in use; report the file |
| `not_ready` | Web only: a sync call before the WebAssembly module has loaded | `await ready()`, or use the async calls |
| `not_installed` | The native module isn't in this build of the app | Rebuild the app (see [Troubleshooting](troubleshooting.md)) |
| `internal` | None of the above: out of memory, a Web Worker that failed | Report it |

An option value this runtime doesn't know (a newer kernel or metric name inside a step it does know) is refused as `bad_file`: the loader can't tell a newer value from a wrong one. `inspectModelFile` and the versions in the file's header (`exporter_version`) say more.

## Where the code is set

Most errors are made in native code, and in worklet runtimes, where the `LearnkitError` class doesn't exist: they are plain `Error`s with a `code` property. `instanceof LearnkitError` is true for those too, because it tests for the prefix and a code and not for the constructor. So one test works for every error, on iOS, Android and the web, from sync calls, promises and the hooks' `error`.

In a worklet, where the class can't be imported, read the property:

```ts
const answer = () => {
  'worklet';
  try {
    return workletPredict(native, [row])[0];
  } catch (e) {
    if ((e as { code?: string }).code === 'value_error') return undefined;
    throw e;
  }
};
```

An error that isn't the library's (a `TypeError` from your own code inside a callback, say) has no code and isn't a `LearnkitError`.

## In Python

The exporter's errors are separate: `UnsupportedStepError` and `ExportError`, with a `reason` an app's build can branch on. See [Exporting models](exporting-models.md).
