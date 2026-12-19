"""Every scikit-learn estimator is accounted for: a registered step, handled
by the exporter without a step of its own, a target encoder, or on the
won't-support or later list with its reason. A scikit-learn release that
adds an estimator fails here until it is one of those."""

import importlib
import re
from pathlib import Path

import pytest
import sklearn
from sklearn.utils import all_estimators

from learnkit_export import UnsupportedStepError, _steps

ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / "docs" / "supported-models.md"

for _flag in ("enable_halving_search_cv", "enable_iterative_imputer"):
    try:  # the experimental estimators, listed only once enabled
        importlib.import_module("sklearn.experimental." + _flag)
    except ImportError:
        pass


def _estimators():
    return {name for name, _ in all_estimators()}


def _accounted():
    return {
        "a registered step": set(_steps.supported_steps()),
        "handled by the exporter": set(_steps.STRUCTURAL),
        "a target encoder": set(_steps.TARGET_ENCODERS),
        "won't be supported": set(_steps.WONT_SUPPORT),
        "planned for later": set(_steps.LATER),
    }


def test_every_estimator_is_accounted_for():
    known = set().union(*_accounted().values())
    unknown = sorted(_estimators() - known)
    assert not unknown, (
        f"scikit-learn {sklearn.__version__} has estimators learnkit-export doesn't account for: "
        f"{', '.join(unknown)}. Support each (register a step), or add it to WONT_SUPPORT or LATER in "
        "_steps/coverage.py with its reason, and to docs/supported-models.md"
    )


def test_each_estimator_is_in_one_place():
    groups = _accounted()
    seen = {}
    for group, names in groups.items():
        for name in names:
            assert name not in seen, f"{name} is both {seen[name]} and {group}"
            seen[name] = group


def test_the_lists_name_real_estimators():
    # ClassicalMDS arrived in scikit-learn 1.8.
    if tuple(int(p) for p in re.findall(r"\d+", sklearn.__version__)[:2]) < (1, 8):
        pytest.skip("older scikit-learn lacks some of the listed estimators")
    names = _estimators()
    for group in ("handled by the exporter", "a target encoder", "won't be supported", "planned for later"):
        stale = sorted(_accounted()[group] - names)
        assert not stale, f"{group}: {', '.join(stale)} isn't a scikit-learn estimator"


def _docs_table(heading):
    """The rows of the table after `heading` in the docs' last section:
    (names, reason) per row."""
    text = DOCS.read_text()
    section = text[text.index("## Every scikit-learn estimator") :]
    table = section[section.index(heading) :].split("\n\n")[1]
    rows = []
    for line in table.splitlines()[2:]:
        names, reason = [cell.strip() for cell in line.strip("|").split("|")]
        rows.append((re.findall(r"`(\w+)`", names), reason))
    return rows


@pytest.mark.parametrize("heading,listed", [("Won't be supported", "WONT_SUPPORT"), ("Planned for", "LATER")])
def test_docs_give_each_reason(heading, listed):
    reasons = getattr(_steps, listed)
    if not reasons:
        text = DOCS.read_text()
        assert heading not in text[text.index("## Every scikit-learn estimator") :], f"{listed} is empty"
        return
    documented = {}
    for names, reason in _docs_table(heading):
        for name in names:
            documented[name] = reason
    assert documented == reasons, f"docs/supported-models.md's table under '{heading}' must match {listed}"


def test_docs_list_the_rest():
    text = DOCS.read_text()
    for name in sorted(set(_steps.STRUCTURAL) | set(_steps.TARGET_ENCODERS)):
        assert f"`{name}`" in text, f"{name} is missing from docs/supported-models.md"


def test_refusals_give_the_reason():
    from sklearn.cluster import DBSCAN
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    with pytest.raises(UnsupportedStepError, match=r"step 1 \(DBSCAN\) is not supported by learnkit-export: it has no"):
        from learnkit_export import build_document

        build_document(make_pipeline(StandardScaler(), DBSCAN()).fit([[0.0], [1.0], [2.0]]))
