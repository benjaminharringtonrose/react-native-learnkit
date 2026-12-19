"""Registry of step exporters, keyed by scikit-learn class name.

Each exporter takes the fitted step and returns the JSON object that the C++
runtime reads for it: {"type": <class name>, ...fitted parameters}. The
parameters of each step are specified in docs/model-format.md.

One module per family, named after the C++ file that runs it (see each
module's docstring); `_base` holds the registry and the value helpers. An
exporter registers itself with `@register(...)` when its module is
imported, so every module is imported here.

The C++ side keeps its own registry (stepKinds() / supportedSteps() in
cpp/Model.cpp); the two must list the same names.
"""

from . import (  # noqa: F401  (each module registers its steps)
    boosters,
    catboost,
    clustering,
    decomposition,
    encoders,
    ensembles,
    gaussian_process,
    imputers,
    inputs,
    linear,
    mlp,
    naive_bayes,
    neighbors,
    pipelines,
    preprocessing,
    probabilistic,
    scalers,
    svm,
    text,
    trees,
)
from ._base import exporter_for, register, sklearn_version, supported_steps
from .boosters import booster_categories, booster_encoder
from .catboost import CATBOOST, catboost_categorical, catboost_feature_names, catboost_labels
from .coverage import STRUCTURAL, TARGET_ENCODERS, WONT_SUPPORT
from .ensembles import _unfrozen, ensemble_members
from .inputs import dict_keys, input_categories, input_kinds
from .pipelines import flatten, is_identity, unwrapped, with_final_estimator
from .preprocessing import SELECTORS, TRANSFORMING_ESTIMATORS
