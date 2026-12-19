"""The document: header, versions, registry, samples, NaN and metadata, packed and binary files, and
what every export refuses."""

import base64
import json
import re
import subprocess
import warnings

import numpy as np
import pandas as pd
import pytest
import sklearn
from sklearn.cluster import KMeans
from sklearn.datasets import load_breast_cancer, load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import learnkit_export
from learnkit_export import ExportError, UnsupportedStepError, build_document, export

from support import ROOT, Unknown, _runtime_checks, iris_frame


def test_versions_match_the_runtime():
    model_h = (ROOT / "cpp" / "Model.h").read_text()
    assert f"kSchemaVersion = {learnkit_export.SCHEMA_VERSION};" in model_h
    pkg = json.loads((ROOT / "package.json").read_text())
    assert pkg["version"] == learnkit_export.__version__


def test_compat_files_from_every_released_exporter():
    # test/compat/<version>/ (scripts/generate_compat_files.py) holds files from
    # every release in the changelog but the current one, which isn't on PyPI
    # until its release finishes: add its folder after each release.
    import re

    current = json.loads((ROOT / "package.json").read_text())["version"]
    released = set(re.findall(r"^## (\d+\.\d+\.\d+)\s*$", (ROOT / "CHANGELOG.md").read_text(), flags=re.M))
    missing = sorted(v for v in released - {current} if not list((ROOT / "test" / "compat" / v).glob("*.lk.json")))
    assert not missing, f"no test/compat files for {missing}: run scripts/generate_compat_files.py"


def test_refuses_unsupported_steps_by_name():
    X, y = iris_frame()
    pipe = make_pipeline(StandardScaler(), Unknown(), LogisticRegression(max_iter=500)).fit(X, y)
    with pytest.raises(UnsupportedStepError, match=r"step 1 \(Unknown\) is not supported"):
        export(pipe)


def test_registry_matches_the_runtime():
    """The exporter and cpp/Model.cpp register the same step kinds."""
    model_cpp = (ROOT / "cpp" / "Model.cpp").read_text()
    runtime = sorted(re.findall(r'\{"(\w+)", Role::', model_cpp))
    assert runtime == learnkit_export.supported_steps()
    docs = (ROOT / "docs" / "supported-models.md").read_text()
    for name in runtime:
        assert f"`{name}`" in docs, f"{name} is missing from docs/supported-models.md"


def test_refuses_unfitted_models():
    with pytest.raises(ExportError, match="not fitted"):
        export(LinearRegression())


def test_classifier_document(tmp_path):
    X, y = iris_frame()
    model = LogisticRegression(max_iter=500).fit(X, y)
    path = tmp_path / "iris.lk.json"
    doc = export(model, path, sample=X.iloc[:3])

    assert doc["format"] == "learnkit"
    assert doc["schema_version"] == 1
    assert doc["sklearn_version"] == sklearn.__version__
    assert [f["name"] for f in doc["input"]["features"]] == list(X.columns)
    step = doc["steps"][0]
    assert step["type"] == "LogisticRegression" and step["proba"] == "softmax"
    np.testing.assert_array_equal(step["coef"], model.coef_)
    np.testing.assert_array_equal(step["intercept"], model.intercept_)
    assert doc["output"]["task"] == "classification"
    assert doc["output"]["classes"] == [0, 1, 2]
    assert doc["output"]["methods"] == ["predict", "predict_proba", "decision_function"]

    sample = doc["sample"]
    assert len(sample["inputs"]) == 3 and set(sample["inputs"][0]) == set(X.columns)
    np.testing.assert_array_equal(sample["outputs"]["predict_proba"], model.predict_proba(X.iloc[:3]))
    assert json.loads(path.read_text()) == doc


def test_numpy_input_gets_generated_names():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(20, 3))
    X[0, 1] = np.nan
    model = make_pipeline(SimpleImputer(), Ridge()).fit(X, rng.normal(size=20))
    doc = build_document(model, sample=X[:2])
    assert [f["name"] for f in doc["input"]["features"]] == ["x0", "x1", "x2"]
    assert doc["output"] == {"task": "regression", "methods": ["predict"]}
    assert doc["sample"]["inputs"][0]["x1"] is None  # a missing input is written as null


def test_nan_is_written_as_null(tmp_path):
    X = pd.DataFrame({"a": [1.0, np.nan, 3.0], "b": [np.nan, np.nan, np.nan]})
    imputer = SimpleImputer().fit(X)
    scaler = StandardScaler().fit(X[["a"]])
    path = tmp_path / "imputer.lk.json"
    doc = export(imputer, path)
    assert doc["steps"][0]["missing_values"] is None
    assert doc["steps"][0]["statistics"][1] is None
    assert "NaN" not in path.read_text()  # strict JSON, so Metro and JSON.parse read it
    doc = build_document(scaler, sample=X[["a"]])
    assert doc["sample"]["inputs"][1]["a"] is None
    assert doc["sample"]["outputs"]["transform"][1][0] is None


def test_flattens_nested_pipelines():
    X, y = iris_frame()
    inner = make_pipeline(SimpleImputer(), StandardScaler())
    model = make_pipeline(inner, "passthrough", LogisticRegression(max_iter=500)).fit(X, y)
    doc = build_document(model)
    assert [s["type"] for s in doc["steps"]] == ["SimpleImputer", "StandardScaler", "LogisticRegression"]


def test_runtime_reads_what_the_exporter_writes(tmp_path):
    """The C++ loader accepts the exporter's files and reproduces the sample."""
    binary = ROOT / "build" / "test" / "learnkit_test"
    if not binary.exists():
        pytest.skip("run `npm run test:cpp` first to build the C++ tests")
    X, y = iris_frame()
    models = {
        "clf": make_pipeline(StandardScaler(), LogisticRegression(max_iter=500)).fit(X, y),
        "reg": LinearRegression().fit(X, y),
    }
    for name, model in models.items():
        export(model, tmp_path / f"{name}.lk.json", sample=X.iloc[::10])
    result = subprocess.run([str(binary), "--fixtures", str(tmp_path)], capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr


def test_target_encoders_name_the_original_labels():
    from sklearn.multiclass import OneVsRestClassifier
    from sklearn.preprocessing import LabelBinarizer, LabelEncoder, MultiLabelBinarizer

    X, y = iris_frame()
    names = np.array(["setosa", "versicolor", "virginica"])[y]
    le = LabelEncoder().fit(names)
    model = LogisticRegression(max_iter=1000).fit(X, le.transform(names))
    doc = build_document(model, sample=X[:3], target_encoder=le)
    assert doc["output"]["classes"] == ["setosa", "versicolor", "virginica"]
    assert doc["sample"]["outputs"]["predict"] == le.inverse_transform(model.predict(X[:3])).tolist()
    # A model fitted on some of the encoder's classes only.
    few = LogisticRegression(max_iter=1000).fit(X[y > 0], le.transform(names[y > 0]))
    assert build_document(few, target_encoder=le)["output"]["classes"] == ["versicolor", "virginica"]
    with pytest.raises(ExportError, match="the model has class 3, which the encoder doesn't produce"):
        build_document(LogisticRegression().fit(X, y + 1), target_encoder=le)
    with pytest.raises(ExportError, match="target_encoder is for classifiers"):
        build_document(LinearRegression().fit(X, y), target_encoder=le)

    tags = [("a",) if v == 0 else ("b", "c") if v == 1 else ("c",) for v in y]
    mlb = MultiLabelBinarizer().fit(tags)
    ovr = build_document(OneVsRestClassifier(LogisticRegression(max_iter=1000)).fit(X, mlb.transform(tags)),
                         target_encoder=mlb)
    assert ovr["output"]["names"] == ["a", "b", "c"] and ovr["output"]["classes"] == [[0, 1]] * 3
    with pytest.raises(ExportError, match="writes a 0/1 column for each of its 3 classes"):
        build_document(model, target_encoder=mlb)
    with pytest.raises(ExportError, match="the classifier has one output: pass the encoder itself"):
        build_document(model, target_encoder=[le])
    lb = LabelBinarizer().fit(names)
    with pytest.raises(ExportError, match="writes a 0/1 column for each of its 3 classes"):
        build_document(model, target_encoder=lb)


def test_sklearn_version_warning():
    from learnkit_export._export import _check_sklearn_version

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _check_sklearn_version("1.6.1")
        _check_sklearn_version("1.10.0")
        _check_sklearn_version("1.10.0.dev0")
    for version in ("1.5.2", "1.11.0", "2.0.0"):
        with pytest.warns(UserWarning, match=f"tested with scikit-learn 1.6 to 1.10, and this is {version}"):
            _check_sklearn_version(version)


def test_metadata_is_written_as_plain_json(tmp_path):
    import hashlib

    from learnkit_export import file_sha256

    X, y = iris_frame()
    model = LogisticRegression(max_iter=500).fit(X, y)
    meta = {"version": "2026.12.1", "auc": 0.93, "trained_on": 150, "tags": ["churn", None], "ok": True}
    path = tmp_path / "m.lk.json"
    doc = export(model, path, metadata=meta)
    assert doc["metadata"] == meta and list(doc)[:5] == ["format", "schema_version", "exporter_version", "sklearn_version", "metadata"]
    assert file_sha256(path) == hashlib.sha256(path.read_bytes()).hexdigest()
    assert "metadata" not in build_document(model)
    for bad, match in [
        ({"auc": float("nan")}, "plain JSON"),
        ({"when": __import__("datetime").date(2026, 12, 17)}, "plain JSON"),
        ({"pair": (1, 2)}, "lists, not tuples"),
        ({1: "a"}, "string keys"),
        (["not", "a", "dict"], "must be a dict"),
    ]:
        with pytest.raises(ExportError, match=match):
            build_document(model, metadata=bad)


def test_packed_arrays_decode_to_the_plain_values():
    from learnkit_export._packed import PACK_MIN, pack_arrays

    floats = [i / 7 for i in range(PACK_MIN)]
    big_ints = [100_000 + i for i in range(PACK_MIN)]
    doc, count = pack_arrays({
        "floats": floats,
        "big_ints": big_ints,
        "small_ints": list(range(PACK_MIN)),  # shorter as JSON: stays
        "short": [0.123456789] * (PACK_MIN - 1),  # under the threshold: stays
        "nan": [None] + floats,  # None stays None
        "bools": [True] * PACK_MIN,
        "matrix": [floats[:8]] * 4,
        "ragged": [floats, floats[:3]],
        "nested": [{"coef": floats}],
    })
    assert count == 5
    assert doc["small_ints"] == list(range(PACK_MIN))
    assert doc["short"] == [0.123456789] * (PACK_MIN - 1)
    assert doc["nan"][0] is None and doc["bools"][0] is True
    assert doc["ragged"][0]["packed"] == "f64" and doc["ragged"][1] == floats[:3]

    def decode(p):
        dtype = "<i4" if p["packed"] == "i32" else "<f8"
        return np.frombuffer(base64.b64decode(p["base64"]), dtype=dtype).reshape(p["shape"]).tolist()

    assert doc["floats"]["packed"] == "f64" and decode(doc["floats"]) == floats
    assert doc["big_ints"]["packed"] == "i32" and decode(doc["big_ints"]) == big_ints
    assert doc["matrix"]["shape"] == [4, 8] and decode(doc["matrix"]) == [floats[:8]] * 4
    assert decode(doc["nested"][0]["coef"]) == floats


def test_packed_export_is_schema_2_only_when_something_is_packed(tmp_path):
    X, y = iris_frame()
    small = LogisticRegression(max_iter=500).fit(X, y)  # 3 x 4 coefficients: too few to pack
    assert build_document(small, packed=True)["schema_version"] == 1
    data = load_breast_cancer(as_frame=True)
    forest = RandomForestClassifier(n_estimators=3, max_depth=6, random_state=0).fit(data.data, data.target)
    doc = build_document(forest, packed=True)
    assert doc["schema_version"] == 2
    assert build_document(forest)["schema_version"] == 1
    assert '"packed"' in json.dumps(doc) and '"packed"' not in json.dumps(build_document(forest))


def test_runtime_reads_packed_files(tmp_path):
    binary = ROOT / "build" / "test" / "learnkit_test"
    if not binary.exists():
        pytest.skip("run `npm run test:cpp` first to build the C++ tests")
    data = load_breast_cancer(as_frame=True)
    models = {
        "forest": RandomForestClassifier(n_estimators=5, max_depth=6, random_state=0),
        "scaled_kmeans": make_pipeline(StandardScaler(), KMeans(n_clusters=6, n_init=1, random_state=0)),
    }
    for name, model in models.items():
        model.fit(data.data, data.target)
        doc = export(model, tmp_path / f"{name}.lk.json", sample=data.data.iloc[::25], packed=True)
        assert doc["schema_version"] == 2, name
    result = subprocess.run([str(binary), "--fixtures", str(tmp_path)], capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr


def test_float32_arithmetic():
    # A vectorizer's float32 output (0.22) and a linear model fitted on
    # float32 data (its coef_ stays float32 and it computes in float32) are
    # marked, and held to float32's precision; float16 is refused.
    from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

    texts = ["a cat", "a dog", "the cat sat", "dogs and cats"] * 5
    labels = [0, 1, 0, 1] * 5
    for vec in (TfidfVectorizer(dtype=np.float32), CountVectorizer(dtype=np.float32)):
        doc = build_document(vec.fit(texts))
        assert doc["steps"][0]["fit_dtype"] == "float32" and doc["schema_version"] == 5
    assert "fit_dtype" not in build_document(CountVectorizer().fit(texts))["steps"][0]
    # scipy can't fit float16, so change it after fitting.
    with pytest.raises(ExportError, match=r"\(dtype=float16\) is not supported: float16 rounds more") as e:
        build_document(TfidfVectorizer().fit(texts).set_params(dtype=np.float16))
    assert e.value.reason == "unmatchable"
    # A linear model fitted on float32 data is marked (0.22).
    X, y = load_iris(return_X_y=True)
    logistic = LogisticRegression(max_iter=500).fit(X.astype(np.float32), y)
    # Before 1.9.1, LogisticRegression fits in float64 anyway.
    marked = logistic.coef_.dtype == np.float32
    assert ("fit_dtype" in build_document(logistic)["steps"][0]) == marked
    assert build_document(Ridge().fit(X.astype(np.float32), y))["steps"][0]["fit_dtype"] == "float32"


def test_sample_float32_bools_and_positions(tmp_path):
    binary = ROOT / "build" / "test" / "learnkit_test"
    X, y = load_breast_cancer(return_X_y=True)
    # A float32 sample: scikit-learn's outputs of its values as float64, which
    # the runtime reads (a StandardScaler keeps float32 otherwise).
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(X, y)
    doc = build_document(model, sample=X[:5].astype(np.float32))
    # The same batch (BLAS may round one row and five differently).
    assert doc["sample"]["outputs"]["predict_proba"] == model.predict_proba(
        X[:5].astype(np.float32).astype(np.float64)).tolist()
    # Boolean columns (pd.get_dummies) are 0 and 1.
    df = pd.DataFrame({"a": [True, False] * 10, "b": np.arange(20.0)})
    bools = build_document(LinearRegression().fit(df, df.b * 2), sample=df.iloc[:2])
    assert bools["sample"]["inputs"][0] == {"a": 1, "b": 0.0}
    # A model fitted on an array takes a DataFrame sample's columns by position.
    plain = build_document(StandardScaler().fit(X), sample=pd.DataFrame(X[:2], columns=[f"c{i}" for i in range(30)]))
    assert list(plain["sample"]["inputs"][0]) == [f"x{i}" for i in range(30)]
    with pytest.raises(ExportError, match="sample has no column 'b'"):
        build_document(LinearRegression().fit(df, df.b), sample=df[["a"]])
    if binary.exists():
        for name, d in [("f32", doc), ("bools", bools), ("plain", plain)]:
            (tmp_path / f"{name}.lk.json").write_text(json.dumps(d))
        result = subprocess.run([str(binary), "--fixtures", str(tmp_path)], capture_output=True, text=True)
        assert result.returncode == 0, result.stdout + result.stderr


def test_refuses_pipelines_the_runtime_refuses():
    from sklearn.cluster import KMeans
    from sklearn.compose import make_column_transformer
    from sklearn.preprocessing import OneHotEncoder
    from sklearn.feature_extraction.text import TfidfVectorizer

    X, y = load_iris(return_X_y=True)
    with pytest.raises(ExportError, match=r"step 0 \(KMeans\) is a clustering model in the middle of the pipeline"):
        build_document(make_pipeline(KMeans(3, n_init=3, random_state=0), LogisticRegression(max_iter=500)).fit(X, y))
    # One column as text in one branch and categories in another.
    df = pd.DataFrame({"t": ["a cat", "a dog", "cat dog", "the cat"] * 10, "n": np.arange(40.0)})
    labels = np.arange(40) % 2
    both = make_pipeline(
        make_column_transformer((TfidfVectorizer(), "t"), (OneHotEncoder(handle_unknown="ignore"), ["t"])),
        LogisticRegression(),
    ).fit(df, labels)
    with pytest.raises(ExportError, match="column 't' is read as text by 'tfidfvectorizer' and as category by"):
        build_document(both)


def test_refuses_a_sample_with_strings_where_the_model_reads_numbers():
    # A Dummy model fits on anything, and scikit-learn reads number-like
    # strings as numbers; the runtime refuses a file with either.
    from sklearn.dummy import DummyClassifier, DummyRegressor

    df = pd.DataFrame({"city": ["a", "b", "c", "a"] * 5, "n": np.arange(20.0)})
    for model in (DummyClassifier().fit(df, np.arange(20) % 2), DummyRegressor().fit(df, np.arange(20.0))):
        with pytest.raises(ExportError, match=r"sample column 'city' holds a string \('a'\)"):
            build_document(model, sample=df.iloc[:5])
    numbers = pd.DataFrame({"a": ["1.5", "2.5", "3.5", "4.5"] * 5, "n": np.arange(20.0)})
    with pytest.raises(ExportError, match=r"sample column 'a' holds a string \('1.5'\)"):
        build_document(Ridge().fit(numbers, np.arange(20.0)), sample=numbers.iloc[:5])


def test_refuses_float32_fits_computed_in_float32():
    from sklearn.neighbors import KNeighborsRegressor
    from sklearn.preprocessing import PowerTransformer

    X, y = iris_frame()
    with pytest.raises(ExportError, match="float32"):
        build_document(PowerTransformer().fit(X.to_numpy(np.float32)))
    with pytest.raises(ExportError, match="float32"):
        build_document(KNeighborsRegressor().fit(X, y.to_numpy(np.float32)))


def test_binary_files_hold_each_list_in_its_narrowest_type(tmp_path):
    from learnkit_export import to_binary

    X, y = load_breast_cancer(return_X_y=True, as_frame=True)  # trees with lists past RAW_MIN
    model = RandomForestClassifier(n_estimators=3, random_state=0).fit(X, y)
    path = tmp_path / "forest.lkb"
    doc = export(model, path, sample=X.iloc[:5])
    data = path.read_bytes()
    assert data == to_binary(doc) and data[:4] == b"LKB1"
    length = int.from_bytes(data[4:8], "little")
    header = json.loads(data[8 : 8 + length])
    assert header["schema_version"] >= 2 and header["sample"] == doc["sample"]
    tree = header["steps"][0]["trees"][0]
    assert tree["feature"]["raw"] == "i8" and tree["threshold"]["raw"] in ("f32", "f64")
    assert all(ref["offset"] % 8 == 0 for ref in tree.values() if isinstance(ref, dict))
    assert (8 + length + (-(8 + length)) % 8) % 8 == 0
    # .lk.json stays JSON; binary=True writes binary to any path.
    export(model, tmp_path / "forest.lk.json")
    assert (tmp_path / "forest.lk.json").read_bytes()[:1] == b"{"
    export(model, tmp_path / "forest.bin", binary=True)
    assert (tmp_path / "forest.bin").read_bytes()[:4] == b"LKB1"


def test_every_fixture_as_a_binary_file_matches_its_json(tmp_path):
    """Converts every parity fixture (packed ones too) and checks each against
    its JSON in learnkit_test, bit for bit."""
    import shutil

    from learnkit_export import to_binary

    binary = ROOT / "build" / "test" / "learnkit_test"
    if not binary.exists():
        pytest.skip("run `npm run test:cpp` first to build the C++ tests")
    fixtures = sorted((ROOT / "test" / "fixtures").glob("*.lk.json"))
    for f in fixtures:
        shutil.copy(f, tmp_path / f.name)
        expected = f.with_name(f.name.replace(".lk.json", ".expected.json"))
        if expected.exists():
            shutil.copy(expected, tmp_path / expected.name)
        doc = json.loads(f.read_text())
        (tmp_path / f.name.replace(".lk.json", ".lkb")).write_bytes(to_binary(doc))
    result = subprocess.run([str(binary), "--fixtures", str(tmp_path)], capture_output=True, text=True)
    assert result.returncode == 0, result.stdout[-4000:] + result.stderr[-2000:]
    assert f"{len(fixtures)} as binary files" in result.stdout


def test_a_whole_number_sample_is_scored_as_doubles(tmp_path):
    # scikit-learn truncates an integer input in these; the app passes doubles.
    from sklearn.kernel_approximation import AdditiveChi2Sampler
    from sklearn.mixture import GaussianMixture

    X = (iris_frame()[0] * 10).round().astype(np.int64)
    chi2 = AdditiveChi2Sampler().fit(X)
    doc = build_document(chi2, sample=X.iloc[:5])
    assert doc["sample"]["outputs"]["transform"] == chi2.transform(X.iloc[:5].astype(float)).tolist()
    assert doc["sample"]["inputs"][0] == {c: int(v) for c, v in X.iloc[0].items()}  # the inputs as given
    mixture = GaussianMixture(2, random_state=0).fit(X)
    for name, sample in (("frame", X.iloc[::9]), ("array", X.to_numpy()[::9]), ("lists", X.to_numpy()[::9].tolist())):
        fitted = mixture if name == "frame" else GaussianMixture(2, random_state=0).fit(X.to_numpy())
        doc = export(fitted, tmp_path / f"mixture_{name}.lk.json", sample=sample)
        expected = fitted.score_samples(np.asarray(sample, dtype=float))
        assert np.array_equal(np.ravel(doc["sample"]["outputs"]["score_samples"]), expected)
    _runtime_checks(tmp_path)


def _doc_sections():
    """Each step kind's text in docs/format/*.md: the sections whose heading
    names it in backticks (`KNeighbors*` names every kind that starts so) or
    whose table names it in a row's first cell, with their parents'
    introductions; and, where that text says "`X`'s fields", X's text too."""
    kinds = set(learnkit_export.supported_steps())
    sections = {}

    def add(name, text):
        sections[name] = sections.get(name, "") + text

    for page in sorted((ROOT / "docs" / "format").glob("*.md")):
        lines = page.read_text().split("\n")
        heads = [(i, len(m.group(1)), line) for i, line in enumerate(lines) if (m := re.match(r"(#+) ", line))]
        for n, (i, level, line) in enumerate(heads):
            following = heads[n + 1][0] if n + 1 < len(heads) else len(lines)
            end = next((j for j, lv, _ in heads[n + 1 :] if lv <= level), len(lines))
            text, own, lv = "\n".join(lines[i:end]), "\n".join(lines[i:following]), level
            for k in range(n - 1, -1, -1):
                if heads[k][1] < lv:
                    text += "\n" + "\n".join(lines[heads[k][0] : heads[k + 1][0]])
                    lv = heads[k][1]
            named = set(re.findall(r"`([A-Za-z0-9_]+)`", line))
            named |= {k for stem in re.findall(r"`([A-Za-z0-9_]+)\*`", line) for k in kinds if k.startswith(stem)}
            for row in re.findall(r"^\| (`[^|]*) \|", own, re.M):
                named |= set(re.findall(r"`([A-Za-z0-9_]+)`", row))
            for name in named & kinds:
                add(name, text)
    for _ in range(3):
        for name in list(sections):
            for ref in re.findall(r"`([A-Za-z0-9_]+)`'s (?:fields|parameters)", sections[name]):
                if ref in sections and ref != name and sections[ref] not in sections[name]:
                    add(name, sections[ref])
    return kinds, sections


def test_the_spec_names_every_step_and_field():
    """The format's step pages are complete (docs/model-format.md, "Steps"):
    every step kind has a section, and every field a step carries in the
    parity fixtures is named there."""
    kinds, sections = _doc_sections()
    assert not sorted(kinds - set(sections)), f"no section in docs/format/ names {sorted(kinds - set(sections))}"
    fields = {}

    def walk(v):
        if isinstance(v, dict):
            if isinstance(v.get("type"), str) and v["type"] in kinds:
                fields.setdefault(v["type"], set()).update(v)
            for x in v.values():
                walk(x)
        elif isinstance(v, list):
            for x in v:
                walk(x)

    files = sorted((ROOT / "test" / "fixtures").glob("*.lk.json"))
    assert len(files) > 500
    for path in files:
        walk(json.loads(path.read_text())["steps"])
    common = {"type", "fit_dtype"}  # model-format.md, "Steps"
    gaps = {
        t: sorted(f for f in found - common if not re.search(r"`" + re.escape(f) + r"\b", sections[t]))
        for t, found in sorted(fields.items())
    }
    gaps = {t: missing for t, missing in gaps.items() if missing}
    assert not gaps, f"fields the fixtures' steps carry that their docs/format section doesn't name: {gaps}"

