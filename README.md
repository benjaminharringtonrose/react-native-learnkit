# react-native-learnkit

![react-native-learnkit: run scikit-learn models in React Native. pipeline.fit(), then model.lk.json, then predictProba(): native speed, numerical parity with scikit-learn, on the device.](.github/hero.jpg)

Run fitted scikit-learn models and pipelines inside React Native apps, on
the device, with the same outputs as Python.

- **React Native first.** A pure C++ TurboModule over JSI, for the New
  Architecture. Autolinks on iOS and Android; works in Expo development
  builds and, as WebAssembly, on react-native-web.
- **Same numbers as Python.** Every supported model is checked against
  scikit-learn in CI, and `selfTest()` checks a model on the device.
- **Your preprocessing comes along.** Scalers, imputers, encoders, text
  vectorizers and `ColumnTransformer` run on the device as part of the
  pipeline.
- **Small and safe.** No dependencies, no ONNX Runtime, no pickles: models
  ship as a plain JSON file.

**Documentation:** https://benjaminharringtonrose.github.io/react-native-learnkit/

## Install

```sh
npm install react-native-learnkit   # the app
pip install learnkit-export         # the exporter, next to scikit-learn
```

Requires React Native 0.88 or later with the New Architecture (the
default). With Expo, use a development build, not Expo Go.

## What it runs

Linear models, trees, forests and gradient boosting (XGBoost and LightGBM
too), naive Bayes, nearest neighbours, SVMs, MLPs, anomaly detectors,
clustering, ensembles, text features and the common preprocessing steps,
with scikit-learn's methods on each. See
[Supported models](https://benjaminharringtonrose.github.io/react-native-learnkit/#supported-models).

## Contributing

`example/`, `example-expo/` and `benchmark/` are apps that run the library
from this repository. `npm run test:cpp`, `npm run test:jsi`,
`npm run test:web` and `npm run test:python` run the tests; the file
format is specified in [docs/model-format.md](docs/model-format.md).

## License

MIT

## Trademarks

react-native-learnkit is not officially associated with scikit-learn.
scikit-learn is a trademark operated under exclusive trademark licence granted to PROBABL in the US and other countries.
