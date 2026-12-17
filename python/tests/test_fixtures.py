"""Regenerates the parity fixtures with the installed scikit-learn and runs
the C++ runtime on them.

CI runs this for every supported scikit-learn version, so the runtime is
checked against fresh sklearn outputs, not only the committed fixtures
(generated with one version; see test/fixtures/README.md).
"""

import importlib.util
import json
import subprocess
from pathlib import Path

import pytest
import sklearn

ROOT = Path(__file__).resolve().parents[2]
BINARY = ROOT / "build" / "test" / "learnkit_test"


def load_generator():
    spec = importlib.util.spec_from_file_location("generate_fixtures", ROOT / "scripts" / "generate_fixtures.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_runtime_matches_fresh_fixtures(tmp_path):
    if not BINARY.exists():
        pytest.skip("run `npm run test:cpp` first to build the C++ tests")
    names = load_generator().generate(tmp_path)
    assert len(names) >= 30
    result = subprocess.run([str(BINARY), "--fixtures", str(tmp_path)], capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr


def test_committed_fixtures_cover_every_fixture():
    """test/fixtures holds every fixture the generator writes. Which fixtures
    exist depends on the sklearn version, so this runs only with the version
    the committed files were generated with."""
    files = sorted((ROOT / "test" / "fixtures").glob("*.lk.json"))
    generated_with = json.loads(files[0].read_text())["sklearn_version"]
    if generated_with.split(".")[:2] != sklearn.__version__.split(".")[:2]:
        pytest.skip(f"test/fixtures was generated with scikit-learn {generated_with}")
    committed = {p.name[: -len(".lk.json")] for p in files}
    names = {f[0] for f in load_generator().fixtures()}
    assert names <= committed, f"regenerate test/fixtures: missing {sorted(names - committed)}"


def test_runtime_matches_fresh_library_models(tmp_path):
    """react-native-forest's models (scripts/generate_library_fixtures.py),
    trained with the installed XGBoost and LightGBM and loaded as they save
    them: the runtime gives the libraries' predict, raw scores and leaves."""
    if not BINARY.exists():
        pytest.skip("run `npm run test:cpp` first to build the C++ tests")
    try:
        import lightgbm  # noqa: F401
        import xgboost  # noqa: F401
    except Exception as e:  # ImportError, or no OpenMP runtime on macOS
        pytest.skip(f"xgboost and lightgbm aren't usable here: {e}")
    spec = importlib.util.spec_from_file_location("generate_library_fixtures",
                                                  ROOT / "scripts" / "generate_library_fixtures.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.main(tmp_path)
    result = subprocess.run([str(BINARY), "--library", str(tmp_path)], capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
