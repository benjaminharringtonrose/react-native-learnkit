"""Registry of step exporters, keyed by scikit-learn class name.

Each exporter takes the fitted step and returns the JSON object that the C++
runtime reads for it: {"type": <class name>, ...fitted parameters}. The C++
side keeps its own list (supportedSteps() in cpp/Model.cpp); the two must
match. M0 registers none; M1 adds scalers, SimpleImputer and linear models.
"""

_EXPORTERS = {}


def register(cls_name):
    def wrap(fn):
        _EXPORTERS[cls_name] = fn
        return fn

    return wrap


def exporter_for(step):
    return _EXPORTERS.get(type(step).__name__)


def supported_steps():
    return sorted(_EXPORTERS)
