"""Writes the fixtures: fits each model, exports it with its sample, and adds what the file can't
carry (.expected.json, the .lkb twin, the library's own model file)."""

import json
import inspect
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.ensemble import IsolationForest
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.neighbors import LocalOutlierFactor
from sklearn.metrics import accuracy_score, r2_score
from sklearn.svm import OneClassSVM

from learnkit_export import export, to_binary
from learnkit_export._export import (
    STAGED_METHODS, _catboost_categories, _clean_gpc, _final_and_input, _gpc_factor_needs_cleaning,
    _none_as_nan, _scored_sample, kneighbors_output, radius_neighbors_output, staged_output,
)

from . import fixtures
from .data import sample_rows, take


# Methods the runtime offers beyond a file's output.methods. A file can't
# carry their outputs (a runtime before 0.11 refuses a sample naming a method
# it doesn't know), so scikit-learn's go in <name>.expected.json beside the
# fixture, which test/cpp adds to the sample. JSON as Python writes it:
# -Infinity for log(0), NaN as null.
EXTRA_METHODS = ("predict_log_proba",)
NAIVE_BAYES = ("GaussianNB", "MultinomialNB", "BernoulliNB", "ComplementNB", "CategoricalNB")


def _cell(v):
    # A category comes back as its string; missing (None or NaN) as null.
    if v is None or (isinstance(v, (float, np.floating)) and np.isnan(v)):
        return None
    if isinstance(v, str):
        return v
    return float(v)


def _inverse_input(model, rows, doc=None):
    # transform's output, as the sample holds it: the input inverse_transform
    # is checked on. None where the runtime has no inverse_transform though
    # scikit-learn has one: text vectorizers (their inverse gives term
    # lists) and encoders with infrequent categories.
    steps = [s for _, s in model.steps] if hasattr(model, "steps") else [model]
    for step in steps:
        if isinstance(step, (CountVectorizer, TfidfVectorizer)):
            return None
        if getattr(step, "infrequent_categories_", None) and any(c is not None for c in step.infrequent_categories_):
            return None
    if doc is not None and any(step["type"] in ROW_BY_ROW for step in doc["steps"]):
        # Batched, scikit-learn's NMF transform differs from the sample's
        # (one row at a time).
        return np.array(doc["sample"]["outputs"]["transform"], dtype=float)
    Xt = model.transform(rows)
    return Xt.toarray() if hasattr(Xt, "toarray") else np.asarray(Xt)


# The steps the exporter's sample scores one row at a time (scikit-learn's
# batched NMF transform differs).
ROW_BY_ROW = ("NMF", "MiniBatchNMF")

TREE_STEPS = ("DecisionTreeClassifier", "DecisionTreeRegressor", "ExtraTreeClassifier", "ExtraTreeRegressor",
              "RandomForestClassifier", "RandomForestRegressor", "ExtraTreesClassifier", "ExtraTreesRegressor")


def _decision_paths(model, rows, doc):
    # decision_path of the final step, after any preprocessing, as the
    # runtime writes it: per tree, the nodes from the root in a slot of the
    # tree's depth + 1, padded with -1. None unless the file's final step is
    # a decision tree or a forest of them (a multi-output tree is written as
    # one tree per target, which has none).
    if doc["steps"][-1]["type"] not in TREE_STEPS:
        return None
    final, Xt = _final_and_input(model, rows)
    trees = list(final.estimators_) if hasattr(final, "estimators_") else [final]
    indicator = final.decision_path(Xt)
    if isinstance(indicator, tuple):
        indicator, ptr = indicator
    else:
        ptr = [0, indicator.shape[1]]
    indicator = indicator.tocsr()
    leaves = np.asarray(final.apply(Xt)).reshape(indicator.shape[0], len(trees))
    paths = []
    for r in range(indicator.shape[0]):
        nodes = sorted(indicator.indices[indicator.indptr[r]:indicator.indptr[r + 1]])
        row = []
        for t, tree in enumerate(trees):
            path = [int(n - ptr[t]) for n in nodes if ptr[t] <= n < ptr[t + 1]]
            if path[-1] != leaves[r][t]:
                # Before scikit-learn 1.8, decision_path sent a missing value
                # the other way from apply and predict; the runtime follows
                # predict, as scikit-learn does since.
                return None
            row += path + [-1] * (tree.tree_.max_depth + 1 - len(path))
        paths.append(row)
    return paths


def expected_outputs(model, rows, doc):
    out = {}
    paths = _decision_paths(model, rows, doc)
    if paths is not None:
        out["decision_path"] = paths
    if doc["steps"][-1]["type"] in ("KNeighborsClassifier", "KNeighborsRegressor", "LocalOutlierFactor"):
        out["kneighbors"] = kneighbors_output(model, rows).tolist()
    if doc["steps"][-1]["type"] in ("RadiusNeighborsClassifier", "RadiusNeighborsRegressor", "NearestNeighbors"):
        out["radius_neighbors"] = radius_neighbors_output(model, rows)
    if "GradientBoosting" in doc["steps"][-1]["type"] or doc["steps"][-1]["type"].startswith("AdaBoost"):
        final = _final_and_input(model, rows)[0]
        for method in STAGED_METHODS:
            if hasattr(final, method):
                out[method] = staged_output(model, rows, method)
    if doc["steps"][-1]["type"] == "RandomTreesEmbedding":
        # apply, which only the step has (not a pipeline): the runtime runs
        # the steps before it.
        final, Xt = _final_and_input(model, rows)
        out["apply"] = np.asarray(final.apply(Xt), dtype=float).tolist()
    if doc["output"]["task"] == "transform" and doc["steps"][-1].get("score_samples"):
        # PCA's and FactorAnalysis's score_samples (0.22), a value a row.
        values = np.asarray(model.score_samples(rows), dtype=float)
        out["score_samples"] = [[float(v)] for v in values]
    if doc["steps"][-1]["type"] in NAIVE_BAYES:
        # Pipelines don't pass predict_joint_log_proba on; the runtime does.
        final, Xt = _final_and_input(model, rows)
        values = np.asarray(final.predict_joint_log_proba(Xt), dtype=float)
        out["predict_joint_log_proba"] = [[None if np.isnan(v) else float(v) for v in row] for row in values]
    # predict(return_std=True) and return_cov=True (a pipeline passes them
    # to its last step), which the runtime offers as predict_std and
    # predict_cov; predict_cov's row i is its covariance with each row.
    last = doc["steps"][-1]
    if last["type"] == "GaussianProcessRegressor" or (last["type"] in ("BayesianRidge", "ARDRegression") and last.get("std")):
        std = np.asarray(model.predict(rows, return_std=True)[1], dtype=float)
        out["predict_std"] = std.reshape(len(std), -1).tolist()
        if last["type"] == "GaussianProcessRegressor":
            cov = np.asarray(model.predict(rows, return_cov=True)[1], dtype=float)
            out["predict_cov"] = cov.reshape(len(cov), -1).tolist()
    # A MultiOutputClassifier runs predict and predict_proba only. A
    # ClassifierChain has predict_log_proba, np.log(predict_proba), when its
    # members have predict_proba (scikit-learn offers it either way).
    final_type = doc["steps"][-1]["type"]
    no_extra = final_type == "MultiOutputClassifier" or (
        final_type == "ClassifierChain" and "predict_proba" not in doc["output"]["methods"]
    )
    # predict_log_proba only beside predict_proba (a classifier fitted on one
    # class may offer predict alone).
    no_extra = no_extra or "predict_proba" not in doc["output"]["methods"]
    for method in EXTRA_METHODS:
        if hasattr(model, method) and not no_extra:
            if any(step["type"] in ROW_BY_ROW for step in doc["steps"]):
                values = np.vstack([np.atleast_2d(getattr(model, method)(take(rows, [i])))
                                    for i in range(len(rows))]).astype(float)
            else:
                values = np.asarray(getattr(model, method)(rows), dtype=float)
            out[method] = [[None if np.isnan(v) else float(v) for v in row] for row in values.reshape(len(values), -1)]
    # inverse_transform, of scikit-learn's transform output for the sample.
    # SimpleImputer has the method but raises without add_indicator.
    # Only a model of transformers has it in the runtime.
    # Only a model of transformers has it in the runtime; a DictVectorizer's
    # gives dicts keyed by output column, not rows, and the runtime has none.
    if (
        hasattr(model, "inverse_transform")
        and hasattr(model, "transform")
        and doc["output"]["task"] == "transform"
        and doc["steps"][0]["type"] != "DictVectorizer"
    ):
        Xt = _inverse_input(model, rows, doc)
        if Xt is not None:
            try:
                values = model.inverse_transform(Xt)
            except ValueError:
                values = None
            if values is not None:
                values = values.toarray() if hasattr(values, "toarray") else np.asarray(values, dtype=object)
                values = values.reshape(len(values), -1)
                # The file's features: a leading selector's dropped columns
                # are left out of it (and are zeros in scikit-learn's output).
                features = [f["name"] for f in doc["input"]["features"]]
                if len(features) != values.shape[1]:
                    names = list(model.feature_names_in_)
                    values = values[:, [names.index(f) for f in features]]
                out["inverse_transform"] = [[_cell(v) for v in row] for row in values]
    score = score_output(model, rows, doc)
    if score is not None:
        out["score"] = score
    return out


SCORED_CLUSTERERS = ("KMeans", "MiniBatchKMeans", "BisectingKMeans", "GaussianMixture", "BayesianGaussianMixture")
GLMS = ("PoissonRegressor", "GammaRegressor", "TweedieRegressor")


def scored(doc):
    """Whether the runtime offers score (0.20): Model.cpp's deriveMethods()."""
    last, task = doc["steps"][-1], doc["output"]["task"]
    if task == "classification":
        return last.get("scoring") is None
    if task == "regression":
        if last["type"] in ("XGBRanker", "LGBMRanker", "CatBoostRanker"):
            return False  # their score is a ranking metric over query groups
        if last.get("loss") == "RMSEWithUncertainty":
            return False  # its second output is a variance, not a target
        return last["type"] not in GLMS or last.get("power") is not None
    if task == "clustering":
        return last["type"] in SCORED_CLUSTERERS
    if task == "anomaly_detection":
        return last["type"] == "EllipticEnvelope"
    if task == "transform":
        return bool(last.get("score_samples"))  # PCA, FactorAnalysis (0.22)
    return task in ("density", "covariance")


def score_targets(model, rows, doc):
    """Targets for score: the model's own predictions with every third row
    wrong (another class, or a value moved by a fraction of the spread), so
    accuracy and R^2 are neither 0 nor 1. None where score takes no y."""
    task = doc["output"]["task"]
    if task not in ("classification", "regression", "anomaly_detection"):
        return None
    pred = model.predict(rows)
    pred = pred.toarray() if hasattr(pred, "toarray") else np.asarray(pred)  # a sparse output's
    multilabel = isinstance((doc["output"].get("classes") or [None])[0], list)
    if doc["steps"][-1]["type"] == "CatBoostClassifier" and not multilabel:
        pred = pred.reshape(-1)  # CatBoost gives several classes' labels as a column
    if task == "anomaly_detection":
        return np.where(np.arange(len(pred)) % 3 == 0, -pred, pred)
    if task == "classification":
        # As objects: a fixed-width string array would cut a longer label short.
        y = pred.astype(object) if pred.dtype.kind in "US" else pred.copy()
        first = y if y.ndim == 1 else y[:, 0]
        classes = getattr(_final_and_input(model, rows)[0], "classes_", None)
        if y.ndim > 1 and doc["steps"][-1]["type"] == "CatBoostClassifier":
            options = [0, 1]  # multilabel (0.22): classes_ is CatBoost's label indices
        elif y.ndim > 1 and isinstance(classes, list):
            options = list(classes[0])  # several outputs: each its own classes
        elif y.ndim > 1:
            options = [0, 1]  # multilabel: a 0/1 column per label
        else:
            options = list(classes) if classes is not None else list(dict.fromkeys(first.tolist()))
        for i in range(0, len(first), 3):
            if first[i] in options:
                first[i] = options[(options.index(first[i]) + 1) % len(options)]
        return y
    pred = pred.astype(float)
    last = doc["steps"][-1]
    if last["type"] in GLMS:  # targets in its loss's range (y >= 0, or y > 0 from power 2)
        factor = 0.75 + 0.125 * (np.arange(len(pred)) % 5)
        y = pred * factor
        if 1 <= last.get("power", 0) < 2:
            y[::4] = 0.0
        return y
    spread = np.std(pred, axis=0) + 1.0
    shift = ((np.arange(len(pred)) * 7) % 5 - 2) / 4.0
    return pred + (shift if pred.ndim == 1 else shift[:, None]) * spread


def _app_labels(model, rows, doc, y):
    """y as the app passes it: the file's labels. A model exported with a
    target_encoder= was fitted on encoded labels, which the file's classes
    decode: such a label is written as the class at its index."""
    classes = doc["output"].get("classes")
    nested = bool(classes) and isinstance(classes[0], list)
    fitted = getattr(_final_and_input(model, rows)[0], "classes_", None) if classes else None

    def label(v, k):
        if isinstance(v, (bool, np.bool_)):
            return bool(v)  # a boolean label (0.22), as the app passes it
        known = classes[k] if nested else classes
        if known is None or _cell(v) in known or fitted is None:
            return _cell(v)
        own = list(fitted[k] if nested else fitted)
        return known[own.index(v)]

    return [label(v, 0) if np.ndim(v) == 0 else [label(c, k) for k, c in enumerate(v)] for v in y]


def score_output(model, rows, doc):
    """scikit-learn's score on the sample: {"y", "value"} and, where score
    takes sample_weight, {"weights", "weighted"}."""
    if not scored(doc) or not hasattr(model, "score"):
        return None
    if not _catboost_categories(model):  # CatBoost takes a whole-number category as it is
        rows = _scored_sample(rows, pd)  # as the sample's outputs: whole numbers as float64
    if _gpc_factor_needs_cleaning(model):
        model = _clean_gpc(model)  # as the exporter scores it (and the runtime computes)
    y = score_targets(model, rows, doc)
    # A CatBoost regressor with several targets: CatBoost's own score pools
    # them; the runtime gives scikit-learn's R^2, each target's, averaged.
    pooled = doc["steps"][-1]["type"] == "CatBoostRegressor" and doc["output"].get("targets", 1) > 1
    # A multilabel CatBoost classifier (0.22): CatBoost's own score fails on
    # its labels' shape; the runtime gives scikit-learn's subset accuracy.
    subset = doc["steps"][-1]["type"] == "CatBoostClassifier" and np.ndim(y) > 1
    try:
        if pooled:
            value = float(r2_score(y, model.predict(rows)))
        elif subset:
            value = float(accuracy_score(y, model.predict(rows)))
        else:
            value = float(model.score(rows, y))
    except (ValueError, TypeError) as e:  # what scikit-learn itself refuses
        print(f"  score skipped ({doc['steps'][-1]['type']}): {e}")
        return None
    # NaN (scikit-learn's own, e.g. a sum over -inf and +inf densities) as
    # null, as elsewhere in the file.
    out = {"y": None if y is None else _app_labels(model, rows, doc, y), "value": _cell(value)}
    # With sample_weight where the final step's own score names it (a
    # wrapper such as RANSACRegressor refuses it without metadata routing).
    final = model.steps[-1][1] if hasattr(model, "steps") else model
    if "sample_weight" in inspect.signature(final.score).parameters:
        w = 1.0 + (np.arange(len(rows)) % 3)
        out["weights"] = w.tolist()
        out["weighted"] = _cell(float(model.score(rows, y, sample_weight=w)))
    return out


# Fixtures also written as binary files (<name>.lkb, 0.19), one of each kind
# of model (trees, boosters, neighbours, a packed file, text, nested and
# 3-D arrays): learnkit_test checks each against its JSON, bit for bit. The
# Python tests convert every fixture, in a temporary folder.
BINARY = (
    "random_forest_classifier",
    "random_forest_missing",
    "random_forest_string_labels",
    "extra_trees_regressor",
    "gradient_boosting_multiclass",
    "hist_gradient_boosting_categorical",
    "xgb_classifier_multiclass",
    "lgbm_classifier_multiclass",
    "catboost_categories",
    "mlp_classifier_relu",
    "svc_rbf_probability",
    "tfidf_logistic",
    "column_transformer_ordinal_forest",
    "knn_classifier",
    "nearest_neighbors_brute_raw",
    "gaussian_mixture_full",
    "gaussian_process_regressor",
    "gaussian_process_classifier",
    "kmeans",
    "one_hot_encoder_infrequent",
)


def generate(out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in [*out_dir.glob("*.lk.json"), *out_dir.glob("*.lkb"), *out_dir.glob("*.model.*"),
                *out_dir.glob("*.expected.json")]:
        old.unlink()
    names = []
    with warnings.catch_warnings():
        # Convergence warnings from the small max_iter defaults, and the
        # imputer's warning about the empty column, are expected here.
        warnings.simplefilter("ignore")
        for name, model, (X, y), extra, packed, native, target, fit, after, sparse, float32 in fixtures():
            final = model.steps[-1][1] if hasattr(model, "steps") else model
            if isinstance(target, list):  # an encoder (or None) per output
                y = np.column_stack([y[:, k] if t is None else t.fit_transform(y[:, k]) for k, t in enumerate(target)])
            elif target is not None:
                y = target.fit_transform(y)
            if float32:  # fitted and scored on float32 rows
                X = X.astype(np.float32)
                if extra:
                    as32 = (lambda f: lambda rows: f(rows).astype(np.float32))(extra)
                    as32.replaces_sample = getattr(extra, "replaces_sample", False)
                    extra = as32
            if sparse:  # fitted on a CSR matrix, scored on dense rows
                X = np.asarray(X, dtype=np.float64)
            fit_X = sp.csr_matrix(X) if sparse else X
            model.fit(fit_X, None if isinstance(final, (IsolationForest, LocalOutlierFactor, OneClassSVM)) else y, **fit)
            if after:
                after(model)
            rows = sample_rows(model, X, extra(X) if extra else None,
                               spread=not getattr(extra, "replaces_sample", False))
            doc = export(model, out_dir / f"{name}.lk.json", sample=rows, packed=packed, target_encoder=target)
            if name in BINARY:
                (out_dir / f"{name}.lkb").write_bytes(to_binary(doc))
            # The rest is scored as the exporter scored the sample: None in a text
            # column as NaN, the app's one missing value (pandas 2 keeps None).
            rows = _none_as_nan(rows, pd)
            expected = expected_outputs(model, rows, doc)
            if expected:
                (out_dir / f"{name}.expected.json").write_text(json.dumps(expected, separators=(",", ":")) + "\n")
            if packed and doc["schema_version"] != 2:
                raise SystemExit(f"{name}: nothing was packed")
            if native:
                path = str(out_dir / f"{name}.model.{native}")
                if type(final).__name__.startswith("CatBoost"):
                    final.save_model(path, format="json")
                    # CatBoost stamps each file with a new id and the time:
                    # blanked, so that the file is the same from run to run.
                    text = Path(path).read_text()
                    for key in ("model_guid", "train_finish_time"):
                        text, found = re.subn(rf'("{key}":\s*")[^"]*"', r'\1"', text)
                        assert found == 1, f"{name}: CatBoost's JSON has {found} {key} fields"
                    Path(path).write_text(text)
                else:
                    booster = final.booster_ if hasattr(final, "booster_") else final.get_booster()
                    booster.save_model(path)
            names.append(name)
    # XGBoost's and LightGBM's fixtures are skipped where they aren't installed.
    missing = {n for n in set(BINARY) - set(names) if not n.startswith(("xgb_", "lgbm_", "catboost_"))}
    if missing:
        raise SystemExit(f"BINARY names fixtures that don't exist: {sorted(missing)}")
    return names
