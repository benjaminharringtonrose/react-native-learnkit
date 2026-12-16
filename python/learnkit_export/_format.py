"""Constants shared with the C++ runtime (cpp/Model.h) and docs/model-format.md."""

FORMAT = "learnkit"

# Bump together with kSchemaVersion in cpp/Model.h and docs/model-format.md.
SCHEMA_VERSION = 1

# scikit-learn method names a model file can declare, in this order.
METHODS = ("predict", "predict_proba", "decision_function", "transform", "score_samples", "apply")

# scikit-learn minor versions this release is tested against (CI runs each).
# Outside the range export still works, with a warning.
SKLEARN_TESTED = ((1, 6), (1, 10))
