"""Constants shared with the C++ runtime (cpp/Model.h) and docs/model-format.md."""

FORMAT = "learnkit"

# The newest schema_version the exporter writes. Bump together with
# kSchemaVersion in cpp/Model.h and docs/model-format.md.
SCHEMA_VERSION = 6

# A file is written with the oldest version that can hold it, so it loads in
# as many runtimes as possible: 1, or 2 when it has packed arrays
# (kPackedSchemaVersion; 0.8 and later).
PLAIN_SCHEMA_VERSION = 1
PACKED_SCHEMA_VERSION = 2
# A classifier with several outputs (output.classes a list per output;
# kMultiOutputSchemaVersion, 0.15 and later).
MULTI_OUTPUT_SCHEMA_VERSION = 3
# A ColumnTransformer with transformer_weights (a branch's "weight";
# kWeightsSchemaVersion, 0.16 and later): older runtimes would ignore it.
WEIGHTS_SCHEMA_VERSION = 4
# Options from 0.22 that change a step's arithmetic through a field older
# runtimes would ignore (a text vectorizer's "analyzer" other than "word", or
# its "strip_accents"; a CatBoost classifier's "probability_threshold"; a step's
# "fit_dtype"; kOptionsSchemaVersion, 0.22 and later).
OPTIONS_SCHEMA_VERSION = 5
# An XGBoost model's "sorted_quantiles" (0.23): a model from XGBoost before
# 3.4, whose several quantiles aren't put in order. Older runtimes would
# ignore the field and sort them.
QUANTILES_SCHEMA_VERSION = 6

# scikit-learn method names a model file can declare, in this order.
# kneighbors only for NearestNeighbors (task "neighbors"): runtimes from
# 0.11 add it to the other k-neighbours models, and older ones refuse a
# file that lists it. mahalanobis (0.19) only for the covariance estimators
# and EllipticEnvelope, which older runtimes refuse by name anyway.
METHODS = ("predict", "predict_proba", "decision_function", "transform", "score_samples", "apply", "kneighbors",
           "mahalanobis")

# scikit-learn minor versions this release is tested against (CI runs each).
# Outside the range export still works, with a warning.
SKLEARN_TESTED = ((1, 6), (1, 10))

# The Unicode versions the runtime's text tables cover (kVersions in
# cpp/UnicodeTables.h): those of Python 3.10 to 3.14. A text vectorizer is
# written with the exporting Python's version, so the app splits text as it did.
UNICODE_VERSIONS = ("13.0.0", "14.0.0", "15.0.0", "15.1.0", "16.0.0")
