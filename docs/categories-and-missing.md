---
title: Categories and missing values
group: Guides
---

# Categories and missing values

Real rows have strings in them and gaps. learnkit takes both the way scikit-learn does, so a row that works in your notebook works in the app.

## Category features

A column that an encoder (`OneHotEncoder`, `OrdinalEncoder`) or a string `SimpleImputer` reads first is a **category feature**. In the app it takes a string:

```ts
model.featureTypes;      // ['category', 'category', 'number', 'number', 'number']
model.predictOne({ plan: 'pro', device: 'ios', tenure_months: 14, monthly_spend: 29.5, support_tickets: 0 });
```

`featureCategories` lists the strings each category feature was fitted with, which is what a picker or a segmented control needs:

```ts
model.featureCategories.plan; // ['enterprise', 'free', 'pro', 'team']
```

Tree models with native categorical support (`HistGradientBoosting*` with `categorical_features`, and decision trees and forests from scikit-learn 1.10) carry their own category encoding inside the file. Their category features take strings in the same way.

## Strings the model never saw

A string outside the fitted categories is an **unknown category**. Each encoder treats it as its `handle_unknown` says, exactly as scikit-learn would:

| `handle_unknown` | In the app |
|---|---|
| `"ignore"` (`OneHotEncoder`) | the block of columns is all zeros |
| `"infrequent_if_exist"` | the infrequent category's column is set |
| `"use_encoded_value"` (`OrdinalEncoder`) | the `unknown_value` you chose |
| `"error"` (the default) | the call throws, naming the row, the feature and the step |

If your model was trained with the default `handle_unknown="error"`, any new value in production, such as a new plan name, makes it throw. Use `"ignore"` or `"infrequent_if_exist"` for columns that can grow.

## Missing values

`null` is a missing value, in number and category features alike (`NaN` also works for numbers). What happens next depends on the steps, as in scikit-learn:

- **`SimpleImputer`** fills it with the fitted statistic: the mean, median, most frequent value or a constant.
- **Scalers** pass it through as missing.
- **Encoders** treat it as the missing category if one was fitted (the training data had missing values in that column), and as an unknown value otherwise.
- **Estimators** take a missing value only where scikit-learn does:

| Estimator | Missing values | Infinite values |
|---|---|---|
| `HistGradientBoosting*`, `IsolationForest` | yes | yes |
| `DecisionTree*`, `RandomForest*`, `ExtraTrees*` | yes, when the fitted scikit-learn version supports them | no |
| `GradientBoosting*`, linear models, naive Bayes | no: add a `SimpleImputer` | no |

When a missing value reaches a step that can't take it, the call throws: `row 3: 'tenure_months' is missing (null or NaN), and step 1 (LinearRegression) doesn't accept missing values; add a SimpleImputer before it`.

## Pandas types

Export with the same column types you trained with. A pandas `category` or `string` column, or an `object` column of strings, becomes a category feature when an encoder reads it. Numbers stored as strings in a DataFrame are strings to scikit-learn too, so they are category features in the app as well.

## A `Float64Array` can't hold strings

The fast `Float64Array` input holds numbers only. A model with category features needs row objects; passing a `Float64Array` throws `this model has category features ('plan'), which a Float64Array can't hold; pass an array of row objects`.
