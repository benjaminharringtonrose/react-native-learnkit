"""Text vectorizers and FeatureHasher (cpp/Vectorizers.cpp, cpp/Text.cpp)."""

import unicodedata
import numpy as np
from .._format import UNICODE_VERSIONS
from ..errors import ExportError
from ._base import _floats, register


# ---------------------------------------------------------------------------
# Text
# ---------------------------------------------------------------------------

VECTORIZERS = ("CountVectorizer", "TfidfVectorizer", "HashingVectorizer")

# The most columns the runtime gives a HashingVectorizer: sklearn's default.
MAX_HASH_FEATURES = 2**20

# The token patterns the runtime splits text with: scikit-learn's default and
# its one-letter variant. In Python 3 a str pattern is Unicode with or without (?u).
TOKEN_PATTERNS = (r"(?u)\b\w\w+\b", r"\b\w\w+\b", r"(?u)\b\w+\b", r"\b\w+\b")


def _unicode_version():
    """This Python's Unicode version, which the runtime must split text by."""
    version = unicodedata.unidata_version
    if version not in UNICODE_VERSIONS:
        raise ExportError(
            f"this Python has Unicode {version}, but the runtime splits text by Unicode {UNICODE_VERSIONS[0]} to "
            f"{UNICODE_VERSIONS[-1]} (Python 3.10 to 3.14); export with one of those Pythons, the one the model "
            "was trained with, or with a newer learnkit-export"
        )
    return version


# The analyzers the runtime repeats. "char" and "char_wb" from 0.22: a file
# with one, or with strip_accents, is written as schema_version 5, which older
# runtimes refuse (they would read it as "word", or keep the accents).
ANALYZERS = ("word", "char", "char_wb")


def _word_analyzer(step):
    """The analyzer settings of a text vectorizer, refusing what the runtime
    can't repeat."""
    name = type(step).__name__
    if callable(step.analyzer):
        raise ExportError(f"{name}(analyzer=...) is Python code, which the runtime can't run: use 'word', 'char' or "
                          "'char_wb'")
    if step.analyzer not in ANALYZERS:
        raise ExportError(f"{name}(analyzer={step.analyzer!r}) is not supported: use 'word', 'char' or 'char_wb'")
    # scikit-learn's character analyzers use neither the tokenizer, the token
    # pattern nor the stop words.
    words = step.analyzer == "word"
    for param in ("preprocessor", "tokenizer") if words else ("preprocessor",):
        if getattr(step, param) is not None:
            raise ExportError(
                f"{name}({param}=...) is Python code, which the runtime can't run: use the default {param}"
            )
    if callable(step.strip_accents):
        raise ExportError(f"{name}(strip_accents=...) is Python code, which the runtime can't run: use 'unicode' or "
                          "'ascii'")
    if step.strip_accents not in (None, "unicode", "ascii"):
        raise ExportError(f"{name}(strip_accents={step.strip_accents!r}) is not supported: use 'unicode' or 'ascii'")
    # From 0.22 (schema_version 5); written only when set, so other files
    # still load in older runtimes.
    accents = {"strip_accents": step.strip_accents} if step.strip_accents else {}
    if step.input != "content":
        raise ExportError(f"{name}(input={step.input!r}) is not supported: the app passes the text itself")
    if words and step.token_pattern not in TOKEN_PATTERNS:
        raise ExportError(
            f"{name}(token_pattern={step.token_pattern!r}) is not supported: the runtime splits text only with "
            r"the default r'(?u)\b\w\w+\b' or r'(?u)\b\w+\b'"
        )
    lo, hi = step.ngram_range
    if not 1 <= lo <= hi <= 32:
        unit = "words" if words else "characters"
        raise ExportError(f"{name}(ngram_range={step.ngram_range!r}): the runtime takes n-grams of 1 to 32 {unit}")
    if not words:
        return {
            "analyzer": step.analyzer,
            "lowercase": bool(step.lowercase),
            **accents,
            "ngram_range": [int(lo), int(hi)],
            "unicode_version": _unicode_version(),
        }
    stop = step.get_stop_words()
    return {
        "lowercase": bool(step.lowercase),
        **accents,
        "token_pattern": step.token_pattern,
        "ngram_range": [int(lo), int(hi)],
        "stop_words": sorted(str(w) for w in stop) if stop is not None else None,
        "unicode_version": _unicode_version(),
    }


def _vocabulary(step):
    """The vocabulary's terms in output column order."""
    terms = [None] * len(step.vocabulary_)
    for term, index in step.vocabulary_.items():
        terms[int(index)] = str(term)
    if any(t is None for t in terms):
        raise ExportError(f"{type(step).__name__}.vocabulary_ has gaps in its indices")
    return terms


def _vectorizer_dtype(step):
    """Refuses a float dtype other than float64: the counts or weights would
    be rounded to it, which the runtime (float64) doesn't do."""
    dtype = np.dtype(step.dtype)
    if np.issubdtype(dtype, np.floating) and dtype != np.float64:
        raise ExportError(f"{type(step).__name__}(dtype={dtype.name}) is not supported: use float64")


@register("CountVectorizer")
def _count_vectorizer(step):
    _vectorizer_dtype(step)
    return {
        "type": "CountVectorizer",
        **_word_analyzer(step),
        "binary": bool(step.binary),
        "vocabulary": _vocabulary(step),
    }


def _tfidf_weights(step, name):
    """TfidfTransformer's settings: idf_ (with use_idf), norm, sublinear_tf."""
    if step.norm not in (None, "l1", "l2"):
        raise ExportError(f"{name}(norm={step.norm!r}) is not supported: use 'l1', 'l2' or None")
    return {
        "idf": _floats(step.idf_, f"{name}.idf_") if step.use_idf else None,
        "norm": step.norm,
        "sublinear_tf": bool(step.sublinear_tf),
    }


@register("HashingVectorizer")
def _hashing_vectorizer(step):
    if np.dtype(step.dtype) != np.float64:
        raise ExportError(f"HashingVectorizer(dtype={np.dtype(step.dtype).name}) is not supported: use float64")
    if step.n_features > MAX_HASH_FEATURES:
        raise ExportError(
            f"HashingVectorizer(n_features={step.n_features}) is not supported: the runtime takes at most "
            f"{MAX_HASH_FEATURES} (2**20)")
    if step.norm not in (None, "l1", "l2"):
        raise ExportError(f"HashingVectorizer(norm={step.norm!r}) is not supported: use 'l1', 'l2' or None")
    return {
        "type": "HashingVectorizer",
        **_word_analyzer(step),
        "n_features": int(step.n_features),
        "alternate_sign": bool(step.alternate_sign),
        "binary": bool(step.binary),
        "norm": step.norm,
    }


@register("FeatureHasher")
def _feature_hasher(step):
    # 0.20. Its input column is a "hashed" feature: what FeatureHasher takes
    # per row, which the runtime hashes as _hashing_fast does.
    if np.dtype(step.dtype) != np.float64:
        raise ExportError(f"FeatureHasher(dtype={np.dtype(step.dtype).name}) is not supported: use float64")
    if step.n_features > MAX_HASH_FEATURES:
        raise ExportError(
            f"FeatureHasher(n_features={step.n_features}) is not supported: the runtime takes at most "
            f"{MAX_HASH_FEATURES} (2**20)"
        )
    if step.input_type not in ("dict", "pair", "string"):
        raise ExportError(f"FeatureHasher(input_type={step.input_type!r}) is not supported")
    return {
        "type": "FeatureHasher",
        "n_features": int(step.n_features),
        "input_type": step.input_type,
        "alternate_sign": bool(step.alternate_sign),
    }


@register("TfidfVectorizer")
def _tfidf_vectorizer(step):
    _vectorizer_dtype(step)
    return {
        "type": "TfidfVectorizer",
        **_word_analyzer(step),
        "binary": bool(step.binary),
        "vocabulary": _vocabulary(step),
        **_tfidf_weights(step, "TfidfVectorizer"),
    }


@register("TfidfTransformer")
def _tfidf_transformer(step):
    return {"type": "TfidfTransformer", **_tfidf_weights(step, "TfidfTransformer")}
