---
title: Loading models
group: Guides
---

# Loading models

A model loads from the imported JSON object, the file's text as a string, its bytes as an `ArrayBuffer`, or a file on the device. From a file, native code reads and parses it, so its text never passes through JavaScript.

## Which one to use

| | Use it for |
|---|---|
| `useModel(source)` | a model used by one component: loads off the JS thread, frees the model on unmount |
| `await loadModelAsync(source)` | anything over a few hundred KB, outside components |
| `loadModel(source)` | small models where a sync call is simpler, at startup or in tests |
| `useModelFromFile(path)`, `await loadModelFromFileAsync(path)`, `loadModelFromFile(path)` | the same three, for a file on the device: large models and downloaded ones |

```ts
import {
  loadModel,
  loadModelAsync,
  loadModelFromFileAsync,
  useModel,
  useModelFromFile,
} from 'react-native-learnkit';

const model = loadModel(churnFile);
const model = await loadModelAsync(churnFile);
const { model, error, loading } = useModel(churnFile);

const model = await loadModelFromFileAsync(fileUri); // a path or a file:// URI
const { model, error, loading } = useModelFromFile(fileUri);
```

`useModel` reloads when `source` changes, so pass a stable value: an imported file or a memoized string, not an object built during render. `useModelFromFile` reloads when the path changes, and loads nothing for `null`, for example while a download is still running.

## XGBoost, LightGBM and CatBoost files

The same functions load a model in its library's own format, as `save_model` writes it, without exporting it first:

| Library | File | Pass it as |
|---|---|---|
| XGBoost | `booster.save_model("model.json")` | the imported object, the text, or a file |
| XGBoost | `booster.save_model("model.ubj")` (UBJSON) | an `ArrayBuffer` or a file |
| LightGBM | `booster.save_model("model.txt")` | the text, an `ArrayBuffer` or a file |
| CatBoost | `model.save_model("model.json", format="json")` | the imported object, the text, or a file |

The format is told from the first bytes. The model loads as the scikit-learn wrapper would run it:

- `binary:*` and `multi:*` objectives (LightGBM's `binary`, `multiclass`, `multiclassova`) load as classifiers with classes `0`, `1`, …: `predict` gives the class, `predictProba` the probabilities. `binary:hinge` and `multi:softmax` predict classes only, so they have no `predictProba`. `binary:logitraw` predicts the margin itself, so it loads as a regressor, as does any other objective: ranking (`rank:*`, `lambdarank`, `rank_xendcg`) gives the scores, `survival:cox` the hazard ratio, `survival:aft` the predicted time, and a model with several targets (several quantiles, say) one value per target.
- `decisionFunction` gives the raw scores (XGBoost's `output_margin=True`, LightGBM's `raw_score=True`) and `apply` the leaf each tree reaches (XGBoost's `apply`, LightGBM's `pred_leaf=True`), for classifiers and regressors.
- Features are named as the library names them: the names it was trained with, otherwise XGBoost's `f0`, `f1`, … or LightGBM's `Column_0`, `Column_1`, …. A `Float64Array` row takes them in order.
- The objectives and settings supported are the ones in [Supported models](supported-models.md). A categorical split reads the category's integer code.
- A CatBoost file loads by its loss function: `Logloss`, `CrossEntropy`, `MultiClass` and `MultiClassOneVsAll` as classifiers with the class names the file records, the regression losses as regressors (`Poisson` and `Tweedie` predict `exp` of the raw score, as `CatBoostRegressor` does). Features are named by the file's `feature_id`, otherwise `0`, `1`, …; a categorical feature takes a string (a whole-number category as its digits). CatBoost's binary `.cbm` isn't read: save as JSON, or export.
- The file has no parity sample, so `selfTest()` throws and the hooks skip it. Export with learnkit-export to get one, or to run the model behind scikit-learn preprocessing.
- To use only some boosting rounds, load with `{ iterationRange: [begin, end] }` (XGBoost's `iteration_range`, CatBoost's `ntree_start` and `ntree_end`); this works for exported models too.
- Every model in react-native-forest's test suite loads and matches the library: forest's 51 models (every objective forest ran, legacy XGBoost JSON with boolean fields included), plus a `survival:aft` model, are in `test/library`, and the C++ tests check each one.

```ts
import xgbModel from './models/churn.json'; // booster.save_model("churn.json")

const model = loadModel(xgbModel);
model.predictProba([{ f0: 3, f1: 0.5 }]);
```

## Bundling a model with the app

Import the file and Metro bundles it as a JavaScript object:

```ts
import churnFile from './models/churn.lk.json';
```

This is the simplest way, and fine for models up to about 1 MB. For larger ones it costs time twice: the object is built when the bundle loads, and the loader turns it back into text before parsing it in C++. For a 9.9 MB forest on a Pixel 7, loading from the imported object takes about 410 ms, against 87–195 ms from a file (42 ms from a binary file). The JS thread is blocked for about 200 ms of it.

For large models, ship the file as an asset and load it from a file. With Expo, give the model an extension Metro treats as an asset rather than as JSON (here `.lkmodel`, added to `resolver.assetExts` in `metro.config.js`), then let expo-asset put it on disk:

```ts
import { Asset } from 'expo-asset';

const [asset] = await Asset.loadAsync(require('./models/churn.lkmodel'));
const model = await loadModelFromFileAsync(asset.localUri!);
```

The file is read and parsed in native code, off the JS thread, and its text never becomes a JavaScript string.

## Binary files for large models

For a large model, mostly a big tree ensemble, export a [binary file](model-format.md#binary-files) instead: `export(model, "forest.lkb")`. Its lists of numbers are stored as raw values, so loading copies them rather than parsing text: a 400-tree forest of 2.2 million nodes loads in 69 ms instead of 283 ms on a Mac. On a Pixel 7 a 75-tree forest loads in 42 ms from a 6.4 MB binary file against 87 ms from 10.5 MB of JSON, and on an iPhone 17 in 6.8 ms against 34 ms. It loads the same way as JSON from a file or from bytes, `loadModelFromFile*` or `loadModel*` with an `ArrayBuffer` or `Uint8Array`, and gives the same bits. It can't be imported as an object: bundle it as an asset (add `'lkb'` to `resolver.assetExts` in `metro.config.js`), or download it.

```ts
const [asset] = await Asset.loadAsync(require('./models/forest.lkb'));
const model = await loadModelFromFileAsync(asset.localUri!);
```

It needs react-native-learnkit 0.19 or later; an older version refuses it with a parse error, so ship it with an app update rather than to installed apps. On the web, fetch it as bytes: `loadModelAsync(await (await fetch(url)).arrayBuffer())`.

## Downloading at runtime

A model can come from your server, which lets you update it without an app release. Download it to a file and load the file; the download is also kept for the next launch:

```ts
import { Directory, File, Paths } from 'expo-file-system';

const dir = new Directory(Paths.document, 'models');
dir.create({ idempotent: true });
const file = await File.downloadFileAsync('https://example.com/models/churn-v7.lk.json', dir);
const model = await loadModelFromFileAsync(file.uri);
```

For a small model, fetching the text works too: `loadModelAsync(await response.text())`.

The loader checks everything it reads (see [Errors](#errors)), so a truncated or corrupted download fails cleanly. If the file has a sample, run [`selfTest()`](checking-parity.md) once after downloading to confirm the device reproduces scikit-learn before you use it.

To make sure the app runs exactly the file you published, publish its SHA-256 next to it (`file_sha256` in the exporter; see [Exporting models](exporting-models.md#export)) and pass it to the loader. A file with any other content is refused before it is parsed, whether it was changed, corrupted or cut short:

```ts
const { url, sha256 } = await (await fetch('https://example.com/models/churn.json')).json();
const file = await File.downloadFileAsync(url, dir);
const model = await loadModelFromFileAsync(file.uri, { sha256 });
```

The hash is only as trustworthy as the place it comes from: serve it over HTTPS from your own server, not next to the file on a CDN anyone else can write to.

Fields you passed as `metadata` when exporting come back as `model.metadata`, for example to show or log which model version is running.

Before switching to a downloaded model, [`inspectModelFile`](api-reference.md#inspectmodelfile-path-inspectmodelfileasync-path) tells you whether this version of the library can run it, and why not, without loading it. Use it when the server may publish models that need a newer app:

```ts
const info = await inspectModelFileAsync(file.uri);
if (!info.supported) {
  // e.g. "this runtime can't run GaussianProcessClassifier; upgrade react-native-learnkit"
  log(`model ${info.metadata?.version} needs a newer app: ${info.problems.join('; ')}`);
  return; // keep the current model
}
```

## Updating a model

`useModelFromFile` handles switching to a new version. Give it the downloaded file's path and the SHA-256 your server published; it keeps the current model in use until the new one has loaded, matched the hash and passed `selfTest()`, so a bad update never replaces a good model:

```tsx
function ChurnScore({ row }: { row: Row }) {
  const update = useLatestModel(); // your code: { path, sha256 } of the newest downloaded file
  const { model, error } = useModelFromFile(update.path, { sha256: update.sha256 });
  if (error) log(error.code, error.message); // e.g. 'hash_mismatch'; the previous model is still in use
  return model ? <Text>{String(model.predictOne(row))}</Text> : null;
}
```

Point it back at the previous file to roll back. Exporting with a `sample` is what makes the `selfTest()` check possible: without one, a model that loads is used.

## Swapping and freeing models

Native memory is freed when the model object is garbage-collected. The collector is told each model's size (its file's), so models an app drops are collected as their memory adds up, not only as the JavaScript heap grows. Call `dispose()` to free it at once, for example when swapping a large model for a new version:

```ts
const next = await loadModelAsync(newText);
current.dispose();
current = next;
```

After `dispose()`, `isDisposed` is `true` and every call throws `[react-native-learnkit] model has been disposed`. An async call that was already running finishes normally: it holds its own reference to the model. `useModel` disposes its model when the component unmounts or the source changes.

## Paths and URIs

`loadModelFromFile` takes a plain path (`/data/user/0/…/model.lk.json`, as react-native-fs returns) or a `file://` URI (as expo-file-system and expo-asset return), with percent escapes such as `%20` decoded. Other URIs name no file the app can open directly, so they are refused with a message saying so: Android `content://` URIs (from a document picker), `asset://`, and web URLs. Copy or download such a model to a file first.

## Errors

Every error starts with `[react-native-learnkit]`, names the field at fault, and has a `code` to branch on (in brackets below; see [Errors](errors.md)). Loading rejects (or throws, for `loadModel`) when:

- a file can't be opened or read (`cannot open model file '…': No such file or directory`) [`io`], or a URI names no file (`is a content: URI, not a file path`) [`bad_input`];
- the text isn't JSON, or isn't a learnkit model file (`not a learnkit model file`) [`bad_file`];
- the file's `schema_version` is newer than this runtime reads (`upgrade react-native-learnkit or export with an older learnkit-export`) [`unsupported`];
- a step isn't supported by this version of the runtime (`step 1 (...) is not supported by this version of react-native-learnkit`) [`unsupported`];
- the file's SHA-256 isn't the `sha256` you passed [`hash_mismatch`];
- a field is missing or inconsistent, for example a coefficient array of the wrong length [`bad_file`]. The message names the field and the step.

A file written by learnkit-export doesn't hit the last case unless it was edited or truncated. Errors from a file's contents start with `model file '<path>':`.
