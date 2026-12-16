"""Constants shared with the C++ runtime (cpp/Model.h) and docs/model-format.md."""

FORMAT = "learnkit"

# Bump together with kSchemaVersion in cpp/Model.h and docs/model-format.md.
SCHEMA_VERSION = 1

# scikit-learn method names a model file can declare, in this order.
METHODS = ("predict", "predict_proba", "decision_function", "transform", "score_samples", "apply")
