# react-native-learnkit

![react-native-learnkit: run scikit-learn models in React Native. pipeline.fit(), then model.lk.json, then predictProba(): native speed, numerical parity with scikit-learn, on the device.](.github/hero.jpg)

Run fitted scikit-learn models and pipelines inside React Native apps, on
the device, with the same outputs as Python.

- **React Native first.** A pure C++ TurboModule over JSI, for the New
  Architecture. Autolinks on iOS and Android; works in Expo development builds
  and, as WebAssembly, on react-native-web.
- **Same numbers as Python.** Predictions are checked against scikit-learn in CI.
- **Your preprocessing comes along.** Scalers, imputers, encoders and
  `ColumnTransformer` run on the device as part of the pipeline.
- **Small and safe.** No dependencies, no ONNX Runtime, no pickles: models
  ship as a plain JSON file.

**Documentation:** https://benjaminharringtonrose.github.io/react-native-learnkit/

> **Status: M5 (release).** Scalers, `SimpleImputer`, `OneHotEncoder`,
> `OrdinalEncoder`, `ColumnTransformer`, `Pipeline`, the linear models, the
> tree models (with categorical features), naive Bayes and `IsolationForest`
> run on the device and match scikit-learn, with every method in JavaScript.
> Next: publishing v0.1.0 to npm and PyPI. See
> [Supported models](docs/supported-models.md).

## How it works

1. In Python, export a fitted model or `Pipeline` with
   [`learnkit-export`](python/README.md):

   ```python
   from learnkit_export import export

   export(pipeline, "churn.lk.json", sample=X_test[:50])
   ```

2. In the app, import the file and load it:

   ```ts
   import { loadModel, useModel } from 'react-native-learnkit';
   import churnFile from './models/churn.lk.json';

   const model = loadModel(churnFile);
   model.classes;      // ['stay', 'churn']
   model.featureNames; // ['tenure_months', 'monthly_spend']

   // or, in a component, loaded off the JS thread:
   const { model, error, loading } = useModel(churnFile);
   ```

3. Score rows: plain objects keyed by feature name, strings for categories,
   `null` for a missing value:

   ```ts
   const [pStay, pChurn] = model.predictProbaOne({ tenure_months: 14, plan: 'pro', monthly_spend: null });
   model.featureCategories.plan;                    // ['enterprise', 'free', 'pro', 'team'], for a picker
   const labels = model.predict(rows);              // ['stay', 'churn', ...]
   const scores = model.decisionFunction(rows);     // one per row (binary) or one per class

   // Large batches: a Float64Array in feature order (NaN = missing) is read in
   // place and gives a flat Float64Array back; *Async runs off the JS thread.
   const probs = await model.predictProbaAsync(matrix); // rows * classes.length values

   // The other scikit-learn methods, where the model has them:
   model.transform(rows);      // a pipeline of transformers; names in model.featureNamesOut
   model.scoreSamples(rows);   // IsolationForest anomaly scores
   model.apply(rows);          // leaf index per tree (trees, forests, gradient boosting)

   // On the device, check the model against the sample exported with it:
   model.selfTest().passed; // true
   ```

   Every path (one row or many, objects or `Float64Array`, sync or async)
   gives bit-identical numbers. Async calls split a large batch over a pool
   of worker threads (one fewer than the cores, at most 4). More than 2,500
   row objects are read 2,500 at a time with the event loop running in
   between, so don't change them until the promise settles.

   Ship a large model (more than about 1 MB) as a file rather than an
   imported `.lk.json`, and load it with `loadModelFromFileAsync(path)` or
   `useModelFromFile(path)`: native code reads and parses the file, so its
   text never passes through JavaScript. The same goes for a model the app
   downloads.

## Example apps

- [`example/`](example): a React Native 0.89 app (Swift Package Manager on
  iOS) with live churn scoring from a `ColumnTransformer` + random forest
  pipeline, anomaly scores from an `IsolationForest`, a benchmark, and a
  parity check that runs `selfTest()` on every fixture in the repository.
- [`example-expo/`](example-expo): the same parity check in an Expo SDK 58
  development build (CocoaPods on iOS).
- [`benchmark/`](benchmark): the same pipeline through react-native-learnkit
  and onnxruntime-react-native, with results.

## Requirements

- React Native 0.88 or later, New Architecture (the default).
- Expo: a development build (`npx expo prebuild`), not Expo Go.

## Development

```sh
npm install
npm run typecheck
npm run test:cpp      # C++ core: needs cmake and a C++17 compiler
npm run test:jsi      # JSI bindings in Hermes; builds Hermes into .hermes/ on first run (slow)
npm run test:python   # exporter: needs pip install -e "python[test]"
```

The model file format is specified in [docs/model-format.md](docs/model-format.md).
`npm run docs:build` builds the documentation site from `docs/` into
`build/docs/index.html`.

## License

MIT

## Trademarks

react-native-learnkit is not officially associated with scikit-learn.
scikit-learn is a trademark operated under exclusive trademark licence granted to PROBABL in the US and other countries.
