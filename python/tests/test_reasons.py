"""Every refusal says why (ExportError.reason, 0.22), and what isn't run
yet is a known list that only shrinks."""

import ast
import pathlib

from learnkit_export.errors import REASONS

PACKAGE = pathlib.Path(__file__).resolve().parents[1] / "learnkit_export"

# The refusals that are "not_yet" (the file and the start of the message's
# source), each with its line in docs/supported-models.md's "Not supported
# yet" list. Supporting one means taking it off; a new "not_yet" means
# adding it, which a review should question. When the list is empty, every
# refusal has a lasting reason.
BOOLEANS = "Boolean class labels and boolean feature values (encode them as 0/1 or strings)"
ONE_CLASS = "Classifiers fitted on one class, and one-vs-rest or output-code members that were constant in training"
XGB_MISSING = "XGBoost with a `missing` value other than NaN"
CATBOOST_LOSSES = "CatBoost losses beyond those listed above"
KERNELS = (
    "`kernel_params` (`Nystroem`, `KernelRidge`), kernels outside the list for Gaussian processes, and "
    '`GaussianProcessClassifier(multi_class="one_vs_one")`'
)
TARGET_TRANSFORMERS = "`TransformedTargetRegressor` with a transformer other than the scalers"
OUTLIER_LABEL = (
    "A `RadiusNeighborsClassifier` `outlier_label` outside the classes inside an ensemble or with "
    "several outputs"
)
MULTI_OUTPUT = (
    "Several targets for trees, neighbour regressors, `DummyClassifier` and `BaggingRegressor`; a "
    "multilabel `MLPClassifier`"
)
CALIBRATION_FOLDS = '`CalibratedClassifierCV(method="temperature")` with a fold that lacked a class'
DTYPES = "A float dtype other than float64 for the vectorizers, `DictVectorizer` and `FeatureHasher`"
SPARSE_DUMMY = "`DummyClassifier` with sparse output"
METRICS = "Other neighbour and `KernelDensity` metrics, `metric_params` beyond `V`/`VI`, and Minkowski `p` below 1"
TOKEN_PATTERNS = "Token patterns outside the runtime's subset of `re` (groups, anchors, lookarounds)"
PIPELINE_INIT = "A `Pipeline` as gradient boosting's `init`"

NOT_YET = {
    ("_export.py", "f\"{type(final).__name__}: output {k}'s classes must be strings or numbers"): BOOLEANS,
    ("_export.py", 'f"{type(final).__name__}.classes_ must be strings or numbers'): BOOLEANS,
    ("_export.py", 'f"{type(final).__name__} was fitted on one class'): ONE_CLASS,
    ("_base.py", 'f"{what} is a boolean'): BOOLEANS,
    ("boosters.py", 'f"{name} with missing={missing!r}'): XGB_MISSING,
    ("catboost.py", 'f"{name} with loss_function {loss!r}'): CATBOOST_LOSSES,
    ("decomposition.py", '"Nystroem(kernel_params=...)'): KERNELS,
    ("ensembles.py", 'f"TransformedTargetRegressor: a {name} on the target'): TARGET_TRANSFORMERS,
    ("ensembles.py", "f\"{owner} estimator {name!r}: a RadiusNeighborsClassifier's outlier_label"): OUTLIER_LABEL,
    ("ensembles.py", '"AdaBoostClassifier was fitted on one class'): ONE_CLASS,
    ("ensembles.py", 'f"OneVsRestClassifier: class {name!r} was constant'): ONE_CLASS,
    ("ensembles.py", 'f"OutputCodeClassifier: code-book column {i} was constant'): ONE_CLASS,
    ("ensembles.py", '"BaggingRegressor fitted on several target columns'): MULTI_OUTPUT,
    ("ensembles.py", '"CalibratedClassifierCV: a fold was fitted without every class'): CALIBRATION_FOLDS,
    ("gaussian_process.py", 'f"{name}: kernel {type(kernel).__name__} is not supported'): KERNELS,
    ("gaussian_process.py", 'f"{name}(multi_class={step.multi_class!r})'): KERNELS,
    ("inputs.py", 'f"DictVectorizer(dtype={np.dtype(step.dtype).name})'): DTYPES,
    ("linear.py", 'f"DummyClassifier was fitted on {step.n_outputs_} targets'): MULTI_OUTPUT,
    ("linear.py", '"DummyClassifier with sparse output'): SPARSE_DUMMY,
    ("mlp.py", 'f"MLPClassifier fitted on {step._label_binarizer.y_type_} targets'): MULTI_OUTPUT,
    ("neighbors.py", 'f"{name}(metric={step.metric!r}) is not supported'): METRICS,
    ("neighbors.py", 'f"{name}(p={p!r})'): METRICS,
    ("neighbors.py", 'f"{name}(metric_params={step.metric_params!r})'): METRICS,
    ("neighbors.py", 'f"outlier_label {value!r}: boolean labels'): BOOLEANS,
    ("neighbors.py", 'f"{name} fitted on several targets'): MULTI_OUTPUT,
    ("neighbors.py", 'f"{name}(outlier_label={step.outlier_label!r}) with several outputs'): OUTLIER_LABEL,
    ("probabilistic.py", 'f"{name}(kernel_params={step.kernel_params!r})'): KERNELS,
    ("probabilistic.py", 'f"{name}(metric={metric!r}) is not supported'): METRICS,
    ("probabilistic.py", 'f"{name}(metric_params={step.metric_params!r})'): METRICS,
    ("text.py", 'f"{name}(token_pattern={step.token_pattern!r})'): TOKEN_PATTERNS,
    ("text.py", 'f"{type(step).__name__}(dtype={dtype.name})'): DTYPES,
    ("text.py", 'f"HashingVectorizer(dtype='): DTYPES,
    ("text.py", 'f"FeatureHasher(dtype='): DTYPES,
    ("trees.py", 'f"{type(step).__name__} was fitted on {step.n_outputs_} targets'): MULTI_OUTPUT,
    ("trees.py", 'f"{name} with a Pipeline as init'): PIPELINE_INIT,
}


def _refusals():
    """(file, line, reason or None, the message's source) for every ExportError call."""
    out = []
    for path in sorted(PACKAGE.rglob("*.py")):
        src = path.read_text()
        for node in ast.walk(ast.parse(src)):
            if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "ExportError":
                reason = next((k.value for k in node.keywords if k.arg == "reason"), None)
                value = reason.value if isinstance(reason, ast.Constant) else None
                message = " ".join(ast.get_source_segment(src, node.args[0]).split()) if node.args else ""
                out.append((path.name, node.lineno, value, message))
    return out


def test_every_refusal_gives_a_reason():
    bad = [f"{f}:{line}" for f, line, reason, _ in _refusals() if reason not in REASONS]
    assert not bad, f"ExportError without a reason=\"...\" from errors.REASONS at {', '.join(bad)}"


def test_not_yet_is_a_known_list():
    found = {(f, msg) for f, _, reason, msg in _refusals() if reason == "not_yet"}

    def listed(f, msg):
        return any(f == kf and msg.startswith(km) for kf, km in NOT_YET)

    def still_there(kf, km):
        return any(f == kf and msg.startswith(km) for f, msg in found)

    unknown = sorted(f"{f}: {msg[:80]}" for f, msg in found if not listed(f, msg))
    done = sorted(f"{kf}: {km}" for kf, km in NOT_YET if not still_there(kf, km))
    assert not unknown, "new not_yet refusals (support them, or give a lasting reason): " + "; ".join(unknown)
    assert not done, "these are no longer not_yet: take them off NOT_YET: " + "; ".join(done)


def test_docs_list_what_is_not_yet_supported():
    docs = (PACKAGE.parents[1] / "docs" / "supported-models.md").read_text()
    section = docs[docs.index("## Not supported yet") :]
    section = section[: section.index("\n#")] if "\n#" in section else section
    listed = {line[2:].strip() for line in section.splitlines() if line.startswith("- ")}
    assert listed == set(NOT_YET.values()), (
        "docs/supported-models.md's 'Not supported yet' list must be NOT_YET's lines: "
        f"missing {sorted(set(NOT_YET.values()) - listed)}, extra {sorted(listed - set(NOT_YET.values()))}"
    )


def test_reasons_are_documented():
    docs = (PACKAGE.parents[1] / "docs" / "exporting-models.md").read_text()
    for reason in REASONS:
        assert f"`{reason}`" in docs, f"docs/exporting-models.md doesn't describe the reason {reason!r}"


def test_a_refusal_carries_its_reason():
    import numpy as np
    import pytest
    from sklearn.dummy import DummyClassifier

    from learnkit_export import ExportError, build_document

    model = DummyClassifier(strategy="stratified").fit(np.zeros((4, 1)), [0, 1, 0, 1])
    with pytest.raises(ExportError) as e:
        build_document(model)
    assert e.value.reason == "random"
