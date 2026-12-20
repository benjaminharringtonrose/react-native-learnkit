---
title: Quick start
group: Getting started
---

# Quick start

This page takes a scikit-learn pipeline from a notebook to a score on the device. It uses the churn model from the [example app](example-apps.md): two string columns, three numeric columns with some values missing, and a random forest.

## 1. Export the model

Fit the pipeline as usual, then export it with a sample of held-out rows:

```python
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from learnkit_export import export

pipeline = make_pipeline(
    ColumnTransformer([
        ("category", OneHotEncoder(handle_unknown="ignore"), ["plan", "device"]),
        ("number", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()),
         ["tenure_months", "monthly_spend", "support_tickets"]),
    ]),
    RandomForestClassifier(n_estimators=100, max_depth=8),
).fit(X_train, y_train)

export(pipeline, "churn.lk.json", sample=X_test[:50])
```

`X_train` is a pandas DataFrame, so the file records the column names, and `plan` and `device` become string features. `sample` stores 50 rows and the scikit-learn outputs for them, which the app can check against later.

If a step can't be reproduced exactly, `export` raises `UnsupportedStepError` and names it. See [Exporting models](exporting-models.md).

## 2. Get the model into the app

Copy `churn.lk.json` into your app's source, for example `src/models/`. Metro imports JSON files as objects, so no asset setup is needed:

```ts
import churnFile from './models/churn.lk.json';
```

That suits models up to about 1 MB. Ship a larger one as an asset and load it from a file, or export it as a binary `.lkb` file; see [Loading models](loading-models.md#bundling-a-model-with-the-app).

## 3. Load it once

In a component, `useModel` loads the model off the JS thread and frees it on unmount:

```tsx
import { ActivityIndicator, Text } from 'react-native';
import { useModel, type Row } from 'react-native-learnkit';

function ChurnBadge({ subscriber }: { subscriber: Row }) {
  const { model, error } = useModel(churnFile);
  if (error) return <Text>Couldn't load the model: {error.message}</Text>;
  if (!model) return <ActivityIndicator />;
  const [pChurn] = model.predictProbaOne(subscriber);
  return <Text>{Math.round(pChurn * 100)}% likely to churn</Text>;
}
```

Outside components, `loadModel` (sync) and `loadModelAsync` do the same.

## 4. Predict

Rows are plain objects keyed by the column names you trained on. Strings go to category columns and `null` marks a missing value:

```ts
const row = { plan: 'pro', device: 'ios', tenure_months: 14, monthly_spend: null, support_tickets: 2 };
const row2 = { plan: 'enterprise', device: 'ios', tenure_months: 30, monthly_spend: 80, support_tickets: 0 };

model.classes;               // ['churn', 'stay']
model.predictOne(row);       // 'churn'
model.predictProbaOne(row);  // [0.66, 0.34], in the order of model.classes
model.predict([row, row2]);  // ['churn', 'stay']
```

The outputs are the example app's model's, rounded.

Every scikit-learn method the model has is there, camel-cased, with an `*Async` form for large batches. See [Predicting](predicting.md).

## 5. Check the numbers

The sample from step 1 lets the app check, on the device, that it reproduces scikit-learn:

```ts
const result = model.selfTest();
result.passed; // true: all 50 rows match scikit-learn
```

Run it once in development or in an internal build. See [Checking parity](checking-parity.md).

## Next

- [Categories and missing values](categories-and-missing.md): unseen strings, `null`, and pickers built from the model.
- [Async and threads](async-and-threads.md): scoring thousands of rows without dropping frames.
- [API reference](api-reference.md): every method and property.
