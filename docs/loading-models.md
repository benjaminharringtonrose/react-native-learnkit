---
title: Loading models
group: Guides
---

# Loading models

A model loads from any of three sources: the imported JSON object, the file's text as a string, or its bytes as an `ArrayBuffer`.

## Which one to use

| | Use it for |
|---|---|
| `useModel(source)` | a model used by one component: loads off the JS thread, frees the model on unmount |
| `await loadModelAsync(source)` | anything over a few hundred KB, outside components |
| `loadModel(source)` | small models where a sync call is simpler, at startup or in tests |

```ts
import { loadModel, loadModelAsync, useModel } from 'react-native-learnkit';

const model = loadModel(churnFile);
const model = await loadModelAsync(churnFile);
const { model, error, loading } = useModel(churnFile);
```

`useModel` reloads when `source` changes, so pass a stable value: an imported file or a memoized string, not an object built during render.

## Bundling a model with the app

Import the file and Metro bundles it as a JavaScript object:

```ts
import churnFile from './models/churn.lk.json';
```

This is the simplest way, and fine for models up to about 1 MB. For larger ones it costs time twice: the object is built when the bundle loads, and the loader turns it back into text before parsing it in C++. For a 9.9 MB forest that is 230 ms instead of 174 ms, and the JS thread is blocked for longer.

For large models, ship the file's text instead. Read it from the app's assets or the file system with the library you already use (for example `expo-file-system` or `react-native-fs`) and pass the string:

```ts
const text = await readModelText(); // your file reading
const model = await loadModelAsync(text);
```

## Downloading at runtime

A model can come from your server, which lets you update it without an app release. Fetch the text, or the bytes, and load it:

```ts
const response = await fetch('https://example.com/models/churn-v7.lk.json');
const model = await loadModelAsync(await response.text());
// or: loadModelAsync(await response.arrayBuffer())
```

The loader checks everything it reads (see [Errors](#errors)), so a truncated or corrupted download fails cleanly. If the file has a sample, run [`selfTest()`](checking-parity.md) once after downloading to confirm the device reproduces scikit-learn before you use it.

## Swapping and freeing models

Native memory is freed when the model object is garbage-collected. Call `dispose()` to free it at once, for example when swapping a large model for a new version:

```ts
const next = await loadModelAsync(newText);
current.dispose();
current = next;
```

After `dispose()`, `isDisposed` is `true` and every call throws `[react-native-learnkit] model has been disposed`. An async call that was already running finishes normally: it holds its own reference to the model. `useModel` disposes its model when the component unmounts or the source changes.

## Errors

Every error starts with `[react-native-learnkit]` and names the field at fault. Loading rejects (or throws, for `loadModel`) when:

- the text isn't JSON, or isn't a learnkit model file (`not a learnkit model file`);
- the file's `schema_version` is newer than this runtime reads (`upgrade react-native-learnkit or export with an older learnkit-export`);
- a step isn't supported by this version of the runtime (`step 1 (...) is not supported by this version of react-native-learnkit`);
- a field is missing or inconsistent, for example a coefficient array of the wrong length. The message names the field and the step.

A file written by learnkit-export doesn't hit the last case unless it was edited or truncated.
