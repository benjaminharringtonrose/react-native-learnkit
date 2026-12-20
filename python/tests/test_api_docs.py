"""The TypeScript API and the docs that describe it agree.

1.0 freezes the API, so the reference must be complete: every export of
`src/index.ts`, every public member of `LearnkitModel`, every error code.
"""

import re

from support import ROOT

INDEX = (ROOT / "src" / "index.ts").read_text()
MODEL = (ROOT / "src" / "LearnkitModel.ts").read_text()
ERRORS = (ROOT / "src" / "errors.ts").read_text()
WORKLET = (ROOT / "src" / "worklet.ts").read_text()
REFERENCE = (ROOT / "docs" / "api-reference.md").read_text()


def _named(name: str, text: str) -> bool:
    return re.search(r"\b" + re.escape(name) + r"\b", text) is not None


def _exports() -> set[str]:
    names = set(re.findall(r"export function (\w+)", INDEX))
    for block in re.findall(r"export (?:type )?\{([^}]*)\}", INDEX):
        names.update(n.strip() for n in block.split(",") if n.strip())
    return names


def _members() -> set[str]:
    public = re.findall(r"^  (?:get |async )?(\w+)(?:<[^>]*>)?\(", MODEL, re.M)
    private = set(re.findall(r"^  private (?:readonly |async )?(\w+)", MODEL, re.M))
    return set(public) - private - {"constructor"}


def _codes() -> set[str]:
    union = ERRORS[ERRORS.index("export type LearnkitErrorCode") : ERRORS.index("const PREFIX")]
    return set(re.findall(r"'(\w+)'", union))


def test_the_reference_names_every_export():
    exports = _exports()
    assert len(exports) > 50
    # The deprecated alias is documented where its replacement is (worklets.md).
    missing = sorted(n for n in exports - {"workletKNeighbors"} if not _named(n, REFERENCE))
    assert not missing, f"docs/api-reference.md doesn't name {missing}"


def test_the_reference_names_every_model_member():
    members = _members()
    assert len(members) > 70
    # An *Async form is documented by its rule ("Conventions"), once its sync form is named.
    missing = sorted(
        m for m in members if not _named(m, REFERENCE) and not (m.endswith("Async") and _named(m[: -len("Async")], REFERENCE))
    )
    assert not missing, f"docs/api-reference.md doesn't name LearnkitModel.{missing}"


def test_the_conventions_hold():
    """What "Conventions" in the reference promises about the method names."""
    members = _members()
    methods = {m for m in members if m + "Async" in members}
    assert len(methods) >= 18
    # Every method that takes rows has a *One form, except score.
    no_one = sorted(m for m in methods - {"selfTest", "score"} if m + "One" not in members)
    assert not no_one, f"no *One form for {no_one}"
    # Every method that takes rows has a worklet function named after it.
    worklets = set(re.findall(r"export function (worklet\w+)", WORKLET))
    exported = _exports()
    for m in methods - {"selfTest"}:
        name = "worklet" + m[0].upper() + m[1:]
        assert name in worklets and name in exported, f"{name} is missing or not exported"
    assert worklets - {"workletKNeighbors"} == {"worklet" + m[0].upper() + m[1:] for m in methods - {"selfTest"}}


def test_every_error_code_is_documented_and_checked():
    codes = _codes()
    assert {"bad_input", "bad_file", "unsupported"} <= codes
    page = (ROOT / "docs" / "errors.md").read_text()
    for code in codes:
        assert f"| `{code}` |" in page, f"docs/errors.md has no row for {code}"
        assert f"'{code}'" in REFERENCE, f"docs/api-reference.md's LearnkitErrorCode lacks {code}"
    # The codes native code sets are among the TypeScript type's.
    native = set(re.findall(r'return "(\w+)";', (ROOT / "cpp" / "Errors.h").read_text()))
    native |= set(re.findall(r'throwJs\([^;]*, "(\w+)"\);', (ROOT / "cpp" / "LearnkitJsi.cpp").read_text()))
    native |= set(re.findall(r'setError\([^;]*, "(\w+)"\);', (ROOT / "wasm" / "LearnkitWasm.cpp").read_text()))
    assert len(native) >= 8 and native <= codes, f"native codes not in LearnkitErrorCode: {sorted(native - codes)}"


def test_the_reference_names_the_exporter_api():
    import inspect

    import learnkit_export

    table = REFERENCE[REFERENCE.index("## Python: `learnkit_export`") :]
    for name in learnkit_export.__all__:
        assert _named(name, table), f"docs/api-reference.md doesn't name learnkit_export.{name}"
    assert (ROOT / "python" / "learnkit_export" / "py.typed").exists()
    # The signatures the reference shows are the real ones.
    for fn in (learnkit_export.export, learnkit_export.build_document):
        shown = re.search(r"`" + fn.__name__ + r"\(([^`]*)\)`", table).group(1)
        real = ", ".join(
            ("*, " if p.kind is p.KEYWORD_ONLY and i == first_kw else "") + p.name + ("" if p.default is p.empty else f"={p.default!r}".replace("'", '"'))
            for first_kw in [next(i for i, p in enumerate(inspect.signature(fn).parameters.values()) if p.kind is p.KEYWORD_ONLY)]
            for i, p in enumerate(inspect.signature(fn).parameters.values())
        )
        assert shown == real, f"{fn.__name__}: the reference shows ({shown}), the function takes ({real})"
        assert all(p.annotation is not p.empty for p in inspect.signature(fn).parameters.values())
    # A reason is one of REASONS's keys, and the attributes are there to read.
    try:
        learnkit_export.export(object())
    except learnkit_export.UnsupportedStepError as e:
        assert e.reason in learnkit_export.REASONS and e.step_type == "object" and e.index == 0
    else:
        raise AssertionError("export(object()) did not raise")
    # Every refusal is an ExportError, whatever is passed: never scikit-learn's own TypeError.
    from sklearn.linear_model import LinearRegression

    for wrong, reason in ((LinearRegression, "invalid"), (LinearRegression(), "invalid"), (None, "python_code")):
        try:
            learnkit_export.export(wrong)
        except learnkit_export.ExportError as e:
            assert e.reason == reason, (wrong, e.reason, str(e))
        else:
            raise AssertionError(f"export({wrong!r}) did not raise")
