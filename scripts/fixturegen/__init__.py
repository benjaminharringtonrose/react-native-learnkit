"""The parity fixtures, a module per family (named after the exporter's and the C++ runtime's), each
adding its cases with `add(...)` in `add_fixtures(add)`. `writer.generate()` fits and writes them."""

# Before the modules that import IterativeImputer and the halving searches
# (experimental before scikit-learn 1.10).
from sklearn.experimental import enable_halving_search_cv, enable_iterative_imputer  # noqa: F401

from . import (
    boosters, catboost, clustering, decomposition, encoders, ensembles, formats, linear, mlp, naive_bayes,
    neighbors, preprocessing, probabilistic, svm, text, trees,
)


def fixtures():
    """(name, model, X, y, extra sample rows or None). Models are unfitted."""
    out = []

    # native: also save the fitted booster in its library's own format
    # ("json" or "ubj" for XGBoost, "txt" for LightGBM) as <name>.model.<ext>.
    def add(name, model, data, extra=None, packed=False, native=None, target=None, fit=None, after=None,
            sparse=False, float32=False):
        # target: an encoder for y (LabelEncoder, LabelBinarizer,
        # MultiLabelBinarizer); the model is fitted on what it writes, and the
        # file names the original labels. fit: more arguments for fit, such
        # as a ranker's query groups. after: called with the fitted model
        # (CatBoost's set_probability_threshold). sparse: fitted on the data
        # as a CSR matrix; the sample rows stay dense, as the app sends them.
        # float32: fitted and scored on the data as float32 (scikit-learn then
        # computes in float32).
        out.append((name, model, data, extra, packed, native, target, fit or {}, after, sparse, float32))

    preprocessing.add_fixtures(add)
    encoders.add_fixtures(add)
    text.add_fixtures(add)
    linear.add_fixtures(add)
    trees.add_fixtures(add)
    naive_bayes.add_fixtures(add)
    decomposition.add_fixtures(add)
    probabilistic.add_fixtures(add)
    ensembles.add_fixtures(add)
    neighbors.add_fixtures(add)
    clustering.add_fixtures(add)
    svm.add_fixtures(add)
    mlp.add_fixtures(add)
    boosters.add_fixtures(add)
    catboost.add_fixtures(add)
    formats.add_fixtures(add)
    return out
