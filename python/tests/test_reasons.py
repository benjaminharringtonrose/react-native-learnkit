"""Every refusal says why (ExportError.reason, 0.22), and none is
"not_yet": since 0.22 the runtime runs everything it could, so every
refusal has a lasting reason. A new "not_yet" refusal is a regression (or
needs this test, and docs/supported-models.md's "Not supported yet", to
change in review)."""

import ast
import pathlib

from learnkit_export.errors import REASONS

PACKAGE = pathlib.Path(__file__).resolve().parents[1] / "learnkit_export"

def _refusals():
    """(file, line, reason or None, the message's source) for every ExportError call."""
    out = []
    for path in sorted(PACKAGE.rglob("*.py")):
        src = path.read_text()
        for node in ast.walk(ast.parse(src)):
            if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "ExportError":
                reason = next((k.value for k in node.keywords if k.arg == "reason"), None)
                # A literal, or `"a" if ... else "b"` (both checked).
                options = [reason.body, reason.orelse] if isinstance(reason, ast.IfExp) else [reason]
                message = " ".join(ast.get_source_segment(src, node.args[0]).split()) if node.args else ""
                for option in options:
                    value = option.value if isinstance(option, ast.Constant) else None
                    out.append((path.name, node.lineno, value, message))
    return out


def test_every_refusal_gives_a_reason():
    bad = [f"{f}:{line}" for f, line, reason, _ in _refusals() if reason not in REASONS]
    assert not bad, f"ExportError without a reason=\"...\" from errors.REASONS at {', '.join(bad)}"


def test_nothing_is_not_yet():
    found = sorted(f"{f}:{line}: {msg[:80]}" for f, line, reason, msg in _refusals() if reason == "not_yet")
    assert not found, "not_yet refusals (support them, or give a lasting reason): " + "; ".join(found)


def test_docs_say_nothing_is_not_yet():
    docs = (PACKAGE.parents[1] / "docs" / "supported-models.md").read_text()
    section = docs[docs.index("## Not supported yet") :]
    section = section[: section.index("\n#")] if "\n#" in section else section
    assert not [line for line in section.splitlines() if line.startswith("- ")], (
        "docs/supported-models.md's 'Not supported yet' lists something, but no refusal is not_yet"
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
