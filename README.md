# react-native-learnkit

Run fitted **scikit-learn** models and pipelines inside React Native apps, on
the device, with the same outputs as Python.

- **React Native first.** A pure C++ TurboModule over JSI, for the New
  Architecture. Autolinks on iOS and Android; works in Expo development builds.
- **Same numbers as Python.** Predictions are checked against scikit-learn in CI.
- **Your preprocessing comes along.** Scalers, imputers, encoders and
  `ColumnTransformer` run on the device as part of the pipeline.
- **Small and safe.** No dependencies, no ONNX Runtime, no pickles: models
  ship as a plain JSON file.

> **Status: M0 (scaffold).** The native module, the TypeScript API, the model
> file format and the exporter are in place and tested, but no estimators are
> supported yet. See [Supported models](docs/supported-models.md) for the plan.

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
   model.featureNames; // ['tenure_months', 'plan', 'monthly_spend']

   // or, in a component, loaded off the JS thread:
   const { model, error, loading } = useModel(churnFile);
   ```

   Prediction methods (`predict`, `predictProba`, `decisionFunction`, ...)
   arrive with the first estimators in M1.

## Requirements

- React Native 0.87 or later, New Architecture (the default).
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

## License

MIT
