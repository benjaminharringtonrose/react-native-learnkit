"""Text: Unicode versions, the vectorizers, TF-IDF and the hashers."""

import re
import warnings

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from learnkit_export import ExportError, build_document, export

from support import ROOT, _runtime_checks, iris_frame


TEXTS = ["Refund my order", "where is my package?", "ΣΑΣ refund", "package late", "café crème", "refund now"]


INTENTS = ["refund", "shipping", "refund", "shipping", "other", "refund"]


def test_unicode_versions_match_the_runtime():
    """The exporter's Unicode versions are the runtime tables' (cpp/UnicodeTables.h)."""
    from learnkit_export._format import UNICODE_VERSIONS

    tables = (ROOT / "cpp" / "UnicodeTables.h").read_text()
    line = re.search(r"kVersions\[\] = \{([^}]*)\}", tables).group(1)
    assert tuple(re.findall(r'"([^"]+)"', line)) == UNICODE_VERSIONS


def test_text_pipeline_is_written_with_its_unicode_version():
    import unicodedata

    from sklearn.feature_extraction.text import CountVectorizer

    pipe = make_pipeline(CountVectorizer(ngram_range=(1, 2), stop_words=["my"]), LogisticRegression()).fit(TEXTS, INTENTS)
    doc = build_document(pipe, sample=TEXTS[:3], text_feature="message")
    assert doc["input"]["features"] == [{"name": "message", "type": "text"}]
    step = doc["steps"][0]
    assert step["unicode_version"] == unicodedata.unidata_version
    assert step["stop_words"] == ["my"] and step["ngram_range"] == [1, 2]
    assert step["vocabulary"] == list(pipe[0].get_feature_names_out())
    assert doc["sample"]["inputs"][0] == {"message": "Refund my order"}
    assert build_document(pipe)["input"]["features"] == [{"name": "text", "type": "text"}]


@pytest.mark.parametrize(
    "params, message",
    [
        ({"analyzer": lambda t: t.split()}, r"analyzer=\.\.\.\) is Python code"),
        ({"analyzer": "char", "preprocessor": str.lower}, r"preprocessor=\.\.\.\) is Python code"),
        ({"analyzer": "char_wb", "ngram_range": (1, 40)}, r"n-grams of 1 to 32 characters"),
        ({"tokenizer": str.split, "token_pattern": None}, r"tokenizer=\.\.\.\) is Python code"),
        ({"preprocessor": str.lower}, r"preprocessor=\.\.\.\) is Python code"),
        ({"strip_accents": lambda t: t}, r"strip_accents=\.\.\.\) is Python code"),
        ({"token_pattern": r"(\w+)"}, r"token_pattern='\(\\\\w\+\)'\) is not supported: groups"),
        ({"token_pattern": r"\w*"}, r"is not supported: an alternative can match an empty string"),
    ],
)
def test_refuses_what_the_runtime_cannot_repeat(params, message):
    from sklearn.feature_extraction.text import CountVectorizer

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # token_pattern is unused with a tokenizer
        pipe = make_pipeline(CountVectorizer(**params), LogisticRegression()).fit(TEXTS, INTENTS)
    with pytest.raises(ExportError, match=message):
        build_document(pipe)


@pytest.mark.parametrize("analyzer", ["char", "char_wb"])
def test_character_analyzers_are_written_as_schema_5(tmp_path, analyzer):
    """0.22: character n-grams. The file is schema_version 5 (an older
    runtime would read it as words), with no token pattern or stop words
    (scikit-learn ignores both), and the runtime reproduces the sample."""
    from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # stop_words and token_pattern are unused with characters
        pipe = make_pipeline(
            TfidfVectorizer(analyzer=analyzer, ngram_range=(2, 4), stop_words=["my"], token_pattern=r"\w+"),
            LogisticRegression(),
        ).fit(TEXTS, INTENTS)
    doc = build_document(pipe, sample=TEXTS + ["  two   spaces\tand tab ", ""])
    step = doc["steps"][0]
    assert doc["schema_version"] == 5
    assert step["analyzer"] == analyzer and step["ngram_range"] == [2, 4]
    assert "token_pattern" not in step and "stop_words" not in step
    assert build_document(make_pipeline(CountVectorizer(), LogisticRegression()).fit(TEXTS, INTENTS))[
        "schema_version"] == 1
    export(pipe, tmp_path / f"{analyzer}.lk.json", sample=TEXTS + ["  two   spaces\tand tab ", ""])
    _runtime_checks(tmp_path)


@pytest.mark.parametrize("mode", ["unicode", "ascii"])
def test_strip_accents_is_written_as_schema_5(tmp_path, mode):
    """0.22: strip_accents, written only when set (schema_version 5: an
    older runtime would keep the accents)."""
    from sklearn.feature_extraction.text import CountVectorizer

    texts = TEXTS + ["Remboursé café", "naïve Ångström", "ﬁne 한국어"]
    pipe = make_pipeline(CountVectorizer(strip_accents=mode), LogisticRegression()).fit(texts, INTENTS + ["refund"] * 3)
    doc = build_document(pipe, sample=texts + ["cafe\u0301 remboursé"])
    assert doc["schema_version"] == 5 and doc["steps"][0]["strip_accents"] == mode
    plain = build_document(make_pipeline(CountVectorizer(), LogisticRegression()).fit(TEXTS, INTENTS))
    assert "strip_accents" not in plain["steps"][0]
    export(pipe, tmp_path / f"{mode}.lk.json", sample=texts + ["cafe\u0301 remboursé"])
    _runtime_checks(tmp_path)


def test_token_patterns_match_the_runtime():
    """The exporter takes the token patterns the runtime's TokenPattern runs
    and refuses the others: both read test/text/cases.json's lists."""
    import json

    from learnkit_export._steps.text import token_pattern_problem

    cases = json.loads((ROOT / "test" / "text" / "cases.json").read_text())
    assert len(cases["patterns"]) > 100 and len(cases["refused"]) > 20
    assert [p for p in cases["patterns"] if token_pattern_problem(p)] == []
    assert [p for p in cases["refused"] if not token_pattern_problem(p)] == []


def test_other_token_patterns_keep_the_schema(tmp_path):
    """A token pattern an older runtime doesn't know is refused by it by
    name, so it needs no new schema_version; the runtime reproduces the
    sample."""
    from sklearn.feature_extraction.text import CountVectorizer

    pipe = make_pipeline(CountVectorizer(token_pattern=r"[#@]?\w+|[!?]"), LogisticRegression()).fit(TEXTS, INTENTS)
    doc = build_document(pipe, sample=TEXTS + ["#refund now!!", "where?"])
    assert doc["schema_version"] == 1 and doc["steps"][0]["token_pattern"] == r"[#@]?\w+|[!?]"
    export(pipe, tmp_path / "pattern.lk.json", sample=TEXTS + ["#refund now!!", "where?"])
    _runtime_checks(tmp_path)


def test_refuses_a_python_with_an_unknown_unicode_version(monkeypatch):
    import unicodedata

    from sklearn.feature_extraction.text import CountVectorizer

    pipe = make_pipeline(CountVectorizer(), LogisticRegression()).fit(TEXTS, INTENTS)
    monkeypatch.setattr(unicodedata, "unidata_version", "17.0.0")
    with pytest.raises(ExportError, match=r"this Python has Unicode 17.0.0, but the runtime splits text by Unicode 13"):
        build_document(pipe)


def test_text_column_beside_others():
    from sklearn.compose import ColumnTransformer
    from sklearn.feature_extraction.text import CountVectorizer

    X = pd.DataFrame({"message": TEXTS, "spend": np.arange(6.0)})
    good = make_pipeline(
        ColumnTransformer([("text", CountVectorizer(), "message"), ("num", StandardScaler(), ["spend"])]),
        LogisticRegression(),
    ).fit(X, INTENTS)
    doc = build_document(good, sample=X)
    assert [f["type"] for f in doc["input"]["features"]] == ["text", "number"]


def test_tfidf_is_written_with_its_weights():
    from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer, TfidfVectorizer

    pipe = make_pipeline(TfidfVectorizer(sublinear_tf=True, norm="l1"), LogisticRegression()).fit(TEXTS, INTENTS)
    step = build_document(pipe)["steps"][0]
    assert step["type"] == "TfidfVectorizer" and step["norm"] == "l1" and step["sublinear_tf"] is True
    assert step["idf"] == list(pipe[0].idf_)
    plain = make_pipeline(TfidfVectorizer(use_idf=False, norm=None), LogisticRegression()).fit(TEXTS, INTENTS)
    assert build_document(plain)["steps"][0]["idf"] is None
    counts = make_pipeline(CountVectorizer(), TfidfTransformer(), LogisticRegression()).fit(TEXTS, INTENTS)
    assert [s["type"] for s in build_document(counts)["steps"]] == [
        "CountVectorizer", "TfidfTransformer", "LogisticRegression"]


def test_hashing_vectorizer_is_written_with_its_settings():
    from sklearn.feature_extraction.text import HashingVectorizer

    pipe = make_pipeline(HashingVectorizer(n_features=2**10, alternate_sign=False, norm="l1"),
                         LogisticRegression()).fit(TEXTS, INTENTS)
    step = build_document(pipe)["steps"][0]
    assert step["type"] == "HashingVectorizer"
    assert (step["n_features"], step["alternate_sign"], step["norm"]) == (1024, False, "l1")
    assert "vocabulary" not in step


@pytest.mark.parametrize("settings, message", [
    ({"n_features": 2**21}, "n_features=2097152"),
    ({"dtype": np.float32}, "dtype=float32"),
])
def test_hashing_vectorizer_refusals(settings, message):
    from sklearn.feature_extraction.text import HashingVectorizer

    # HashingVectorizer keeps nothing from fit: fit small, then change it.
    pipe = make_pipeline(HashingVectorizer(n_features=16), LogisticRegression()).fit(TEXTS, INTENTS)
    pipe[0].set_params(**settings)
    with pytest.raises(ExportError, match=re.escape(message)):
        build_document(pipe)


def test_count_sketch_noise_that_later_steps_read_is_refused(tmp_path):
    # With 4 features and 12 components some columns are never reached:
    # scikit-learn's FFT leaves about 1e-16 there, and a scaler fitted on
    # that divides by it.
    from sklearn.kernel_approximation import PolynomialCountSketch
    from sklearn.preprocessing import MinMaxScaler
    from learnkit_export._export import _count_sketch_dead_columns

    X, y = iris_frame()
    sketch = lambda: PolynomialCountSketch(n_components=12, random_state=0)  # noqa: E731
    dead = _count_sketch_dead_columns(sketch().fit(X))
    assert dead and np.abs(sketch().fit(X).transform(X)[:, dead]).max() < 1e-12
    for scaler in (StandardScaler(), MinMaxScaler()):
        with pytest.raises(ExportError, match="rounding noise"):
            build_document(make_pipeline(sketch(), scaler).fit(X), sample=X.iloc[::10])
    # Steps that don't magnify the noise, the sketch alone, and no sample.
    export(make_pipeline(sketch(), LogisticRegression(max_iter=2000)).fit(X, y), tmp_path / "logistic.lk.json",
           sample=X.iloc[::10])
    export(sketch().fit(X), tmp_path / "alone.lk.json", sample=X.iloc[::10])
    build_document(make_pipeline(sketch(), StandardScaler()).fit(X))
    wide = load_breast_cancer(as_frame=True).data
    assert _count_sketch_dead_columns(PolynomialCountSketch(n_components=12, random_state=0).fit(wide)) == []
    _runtime_checks(tmp_path)


def test_feature_hasher_rows():
    """0.20: FeatureHasher's samples go in the file as given, under
    hashed_feature when it comes first; inside a ColumnTransformer, its
    column is hashed."""
    from sklearn.compose import ColumnTransformer
    from sklearn.feature_extraction import FeatureHasher

    rows = [{"city": "paris", "visits": 3}, {"dog": 1.5}, {}] * 10
    y = np.arange(30) % 2
    doc = build_document(
        make_pipeline(FeatureHasher(n_features=16), LogisticRegression()).fit(rows, y),
        sample=rows[:3],
        hashed_feature="tags",
    )
    assert doc["input"] == {"features": [{"name": "tags", "type": "hashed"}]}
    assert doc["steps"][0] == {"type": "FeatureHasher", "n_features": 16, "input_type": "dict", "alternate_sign": True}
    assert doc["sample"]["inputs"][:2] == [{"tags": {"city": "paris", "visits": 3}}, {"tags": {"dog": 1.5}}]
    frame = pd.DataFrame({"n": np.arange(30.0), "words": [["a", "b"], ["c"], []] * 10})
    ct = ColumnTransformer([("h", FeatureHasher(n_features=8, input_type="string"), "words")], remainder="passthrough")
    doc = build_document(make_pipeline(ct, LinearRegression()).fit(frame, np.arange(30.0)), sample=frame.iloc[:2])
    assert doc["input"]["features"] == [{"name": "n", "type": "number"}, {"name": "words", "type": "hashed"}]
    assert doc["sample"]["inputs"][0] == {"n": 0.0, "words": ["a", "b"]}
    with pytest.raises(ExportError, match="FeatureHasher\\(dtype=float32\\) is not supported"):
        build_document(make_pipeline(FeatureHasher(dtype=np.float32), LogisticRegression()).fit(rows, y))
