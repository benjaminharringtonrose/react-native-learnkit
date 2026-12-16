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
[docs/model-format.md](../docs/model-format.md).

Status: M0 scaffold. The format, the checks and the file writer are in place;
no estimators are registered yet, so every real model is refused. See
[docs/supported-models.md](../docs/supported-models.md) for the plan.
