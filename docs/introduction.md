---
title: Introduction
group: Getting started
---

# Introduction

react-native-learnkit runs fitted scikit-learn models and pipelines inside a React Native app. You export the model in Python to a small JSON file, import the file in the app, and score rows on the device in C++ through JSI. There is no server round trip and no conversion to another format.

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
- **Fast.** One row through a `ColumnTransformer` and a 100-tree random forest takes about 3 µs, so you can score on every keystroke. Large batches run off the JS thread on several cores. See [Compared with ONNX Runtime](compared-with-onnx.md).
- **Small and safe.** A C++ core with no dependencies, under 436 KB per Android ABI. Models are plain JSON: no pickles, so loading a file never runs code.
- **React Native first.** A pure C++ TurboModule for the New Architecture. It autolinks on iOS and Android and works in Expo development builds, and on react-native-web the same core runs as WebAssembly.

## What you can run

| | |
|---|---|
| Preprocessing | `StandardScaler`, `MinMaxScaler`, `RobustScaler`, `MaxAbsScaler`, `SimpleImputer`, `OneHotEncoder`, `OrdinalEncoder`, `ColumnTransformer`, `Pipeline` |
| Linear models | `LinearRegression`, `Ridge`, `Lasso`, `ElasticNet`, `LogisticRegression`, `SGDClassifier`, `SGDRegressor`, `LinearSVC` |
| Trees | decision trees, random forests, extra trees, `GradientBoosting*`, `HistGradientBoosting*`, `IsolationForest` |
| Naive Bayes | `GaussianNB`, `BernoulliNB`, `MultinomialNB`, `ComplementNB` |
| Methods | `predict`, `predict_proba`, `decision_function`, `transform`, `score_samples`, `apply` |

Models fitted with scikit-learn 1.6 to 1.10 are supported. The details are in [Supported models](supported-models.md).

## Where to go next

1. [Installation](installation.md): add the package to your app and the exporter to your Python environment.
2. [Quick start](quick-start.md): export a pipeline and score a row.
3. [Exporting models](exporting-models.md): what the exporter writes and what it refuses.
4. [Example apps](example-apps.md): complete apps with live scoring, a parity check and a benchmark.
