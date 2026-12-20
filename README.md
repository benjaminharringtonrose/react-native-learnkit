# react-native-learnkit

![react-native-learnkit: run scikit-learn models in React Native. pipeline.fit(), then model.lk.json, then predictProba(): native speed, numerical parity with scikit-learn, on the device.](.github/hero.jpg)

Run fitted scikit-learn models and pipelines inside React Native apps, on
the device, with the same outputs as Python. Every scikit-learn estimator
that can work on new data is supported: 196 of the 209 in scikit-learn 1.10,
plus XGBoost, LightGBM and CatBoost.

- **React Native first.** A pure C++ TurboModule over JSI, for the New
  Architecture. Autolinks on iOS and Android; works in Expo development
  builds and, as WebAssembly, on react-native-web.
- **Same numbers as Python.** Every supported model is checked against
  scikit-learn 1.6 to 1.10 in CI, bit for bit wherever scikit-learn's own
  arithmetic allows, and `selfTest()` checks a model on the device.
- **The whole pipeline comes along.** Preprocessing, feature selection,
  text vectorizers, `ColumnTransformer`, `FeatureUnion`, grid searches and
  nested ensembles run on the device exactly as they were fitted. Rows are
  plain objects keyed by feature name, category strings and text included.
- **Off the JS thread.** Every method has an `*Async` twin on a native
  thread pool, and models can be called from worklets (Reanimated gestures,
  VisionCamera frame processors).
- **Small and safe.** No dependencies, no ONNX Runtime, no pickles: models
  ship as a plain JSON file, or a binary `.lkb` file for large ensembles,
  and the loader is fuzzed in CI so a downloaded file can't crash the app.
- **Files keep working.** Every file a released exporter wrote is checked
  against each new runtime, so updating the library never breaks a model
  your app already ships.

**Documentation:** https://benjaminharringtonrose.github.io/react-native-learnkit/

## Install

```sh
npm install react-native-learnkit   # the app
pip install learnkit-export         # the exporter, next to scikit-learn
```

Requires React Native 0.88 or later with the New Architecture (the
default). With Expo, use a development build, not Expo Go.

## What it runs

| Family | Models |
|---|---|
| Linear | every `sklearn.linear_model` estimator (the `*CV` variants, GLMs, robust and Bayesian regressors, SGD), single and multi-target |
| Trees and ensembles | decision trees, random and extra forests, gradient and histogram gradient boosting, AdaBoost, bagging, voting, stacking, isolation forest; XGBoost, LightGBM and CatBoost models and model files, categorical and multi-output |
| Kernel and neighbour models | SVMs (`SVC`, `NuSVC`, `SVR`, one-class), k-nearest and radius neighbours, `NearestNeighbors`, local outlier factor, kernel ridge, label propagation |
| Probabilistic | naive Bayes (all five), Gaussian processes (with `return_std` and `return_cov`), Gaussian mixtures, discriminant analysis, kernel density, covariance and elliptic envelope |
| Neural networks | `MLPClassifier`, `MLPRegressor` |
| Clustering | k-means and its variants, `Birch`, `MeanShift`, `AffinityPropagation` |
| Decomposition and manifolds | PCA and its variants, truncated SVD, NMF, ICA, factor analysis, dictionary learning, LDA, PLS, random projections, kernel approximations, Isomap, locally linear embedding |
| Preprocessing | scalers, imputers (KNN and iterative too), one-hot, ordinal and target encoders, binning, splines, power and quantile transforms, polynomial features, feature selectors |
| Text and dicts | `CountVectorizer`, `TfidfVectorizer`, `HashingVectorizer`, `DictVectorizer`, `FeatureHasher`, with Python's own Unicode rules |
| Meta-estimators | `Pipeline`, `ColumnTransformer`, `FeatureUnion`, grid and randomized searches, calibrated classifiers, one-vs-rest and one-vs-one, multi-output wrappers and chains, `TransformedTargetRegressor` |

Each model gets scikit-learn's methods: `predict`, `predict_proba`,
`predict_log_proba`, `decision_function`, `transform`,
`inverse_transform`, `score`, `score_samples`, `kneighbors`,
`decision_path`, the staged boosting methods and the rest, wherever
scikit-learn has them. The 13 estimators that can't run on new rows (such
as `DBSCAN` and `TSNE`, which have no `predict` or `transform`) are listed
with the reason. See
[Supported models](https://benjaminharringtonrose.github.io/react-native-learnkit/#supported-models)
for every class and method.

## Stability

From 1.0 both packages follow semantic versioning: the API and the error
codes don't break before 2.0, and every model file any release has written
keeps loading and gives the same outputs. See
[Versions and stability](https://benjaminharringtonrose.github.io/react-native-learnkit/#versions-and-stability).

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
