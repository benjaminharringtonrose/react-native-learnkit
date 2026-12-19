---
title: Introduction
group: Getting started
---

# Introduction

react-native-learnkit runs fitted scikit-learn models and pipelines inside a React Native app, and XGBoost, LightGBM and CatBoost models too. You export the model in Python to a JSON file, or a binary `.lkb` file for large models. The app imports the file or loads it from disk or a download, and scores rows on the device in C++ through JSI (as WebAssembly on the web). There is no server round trip and no other runtime to ship.

A lot of the models apps would like to run on the device are tabular: churn and propensity scores, risk and fraud checks, triage, anomaly flags. Many of them are scikit-learn pipelines, where the model itself is the easy part. The scaling, imputing and encoding in front of it is what makes porting by hand error-prone. learnkit runs the whole pipeline, preprocessing included.

```ts
import { loadModel } from 'react-native-learnkit';
import churnFile from './models/churn.lk.json'; // export(pipeline, "churn.lk.json")

const model = loadModel(churnFile);
const [pChurn, pStay] = model.predictProbaOne({ plan: 'pro', device: 'ios', tenure_months: 14, monthly_spend: null });
```

## Why use it

- **The same numbers as Python.** Outputs match scikit-learn within a tight tolerance, and transforms are bit-identical. Every supported step has parity fixtures in CI, and each exported file can carry a sample that the app checks on the device with [`selfTest()`](checking-parity.md).
- **Your preprocessing comes along.** Scalers, `SimpleImputer`, `OneHotEncoder`, `OrdinalEncoder` and `ColumnTransformer` run as part of the pipeline. Rows are plain objects keyed by column name, with strings for categories and `null` for missing values, as in a pandas DataFrame.
- **Fast.** One row through a `ColumnTransformer` and a 100-tree random forest takes about 6 µs on a Pixel 7 and 4 µs on an iPhone 17, so you can score on every keystroke. Large batches run off the JS thread on several cores. See [Compared with ONNX Runtime](compared-with-onnx.md).
- **Small and safe.** A C++ core with no dependencies: the benchmark app's whole native library was 859 KB in v0.8, against 36 MB for ONNX Runtime. Models are plain JSON: no pickles, so loading a file never runs code.
- **React Native first.** A pure C++ TurboModule for the New Architecture. It autolinks on iOS and Android and works in Expo development builds, and on react-native-web the same core runs as WebAssembly.

## What you can run

| | |
|---|---|
| Preprocessing | the scalers, `SimpleImputer`, `OneHotEncoder`, `OrdinalEncoder`, `TargetEncoder`, `KBinsDiscretizer`, `PolynomialFeatures`, `PowerTransformer`, `PCA`, `TruncatedSVD`, feature selectors, `ColumnTransformer`, `Pipeline` |
| Text | `CountVectorizer`, `TfidfVectorizer`, `TfidfTransformer`, `HashingVectorizer` |
| Linear models | every linear model in scikit-learn, from `LinearRegression` and `LogisticRegression` to the `*CV` forms, the GLMs and `SGDClassifier` |
| Trees | decision trees, random forests, extra trees, `GradientBoosting*`, `HistGradientBoosting*`, `IsolationForest` |
| XGBoost, LightGBM and CatBoost | `XGB*`, `LGBM*` and `CatBoost*` models, from a pipeline or from the files the libraries save |
| Other models | naive Bayes, nearest neighbours, kernel SVMs, `MLPClassifier` and `MLPRegressor`, `KMeans`, `LocalOutlierFactor` |
| Ensembles and wrappers | voting, stacking, bagging, AdaBoost, one-vs-rest, `CalibratedClassifierCV`, `TransformedTargetRegressor`, and a `GridSearchCV` exported as it is |
| Methods | `predict`, `predict_proba`, `decision_function`, `transform`, `score_samples`, `apply`, and more where scikit-learn has them, such as `inverse_transform` and `kneighbors` |

Models fitted with scikit-learn 1.6 to 1.10 are supported. The details are in [Supported models](supported-models.md).

## Where to go next

1. [Installation](installation.md): add the package to your app and the exporter to your Python environment.
2. [Quick start](quick-start.md): export a pipeline and score a row.
3. [Exporting models](exporting-models.md): what the exporter writes and what it refuses.
4. [Example apps](example-apps.md): complete apps with live scoring, a parity check and a benchmark.
