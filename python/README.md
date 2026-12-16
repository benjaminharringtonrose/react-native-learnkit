# learnkit-export

Exports a fitted scikit-learn model or `Pipeline` to a `.lk.json` file that
[react-native-learnkit](https://github.com/benjaminharringtonrose/react-native-learnkit)
runs on iOS and Android.

```python
from learnkit_export import export

export(pipeline, "churn.lk.json", sample=X_test[:50])
```

The exporter refuses any step it can't reproduce exactly and names it, so an
unsupported pipeline never reaches the app. The file format is specified in
[Model file format](https://benjaminharringtonrose.github.io/react-native-learnkit/#model-format).

`sample` embeds input rows and the scikit-learn outputs for them, so the app
can check the model on the device with `model.selfTest()`.

Supported: `StandardScaler`, `MinMaxScaler`, `MaxAbsScaler`,
`RobustScaler`, `SimpleImputer`, `OneHotEncoder`, `OrdinalEncoder`,
`ColumnTransformer`, `Pipeline`, `LinearRegression`, `Ridge`, `Lasso`,
`ElasticNet`, `SGDRegressor`, `LogisticRegression`, `SGDClassifier`,
`LinearSVC`, `DecisionTree*`, `RandomForest*`, `ExtraTrees*`,
`GradientBoosting*`, `HistGradientBoosting*`, `IsolationForest`,
`GaussianNB`, `MultinomialNB`, `BernoulliNB` and `ComplementNB`. Columns an
encoder reads first become `"category"` features (strings in the app);
columns a leading `ColumnTransformer` drops are left out of the file's
features. See
[Supported models](https://benjaminharringtonrose.github.io/react-native-learnkit/#supported-models) for parameters and methods.

## Trademarks

learnkit-export and react-native-learnkit are not officially associated with
scikit-learn. scikit-learn is a trademark operated under exclusive trademark
licence granted to PROBABL in the US and other countries.
