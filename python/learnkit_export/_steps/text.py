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


def _word_analyzer(step):
    """The analyzer settings of a text vectorizer, refusing what the runtime
    can't repeat."""
    name = type(step).__name__
    if callable(step.analyzer) or step.analyzer != "word":
        raise ExportError(
            f"{name}(analyzer={step.analyzer!r}) is not supported: the runtime splits text into words "
            "(analyzer='word'), not characters or a custom function"
        )
    for param in ("preprocessor", "tokenizer"):
        if getattr(step, param) is not None:
            raise ExportError(
                f"{name}({param}=...) is Python code, which the runtime can't run: use the default {param}"
            )
    if step.strip_accents:
        raise ExportError(f"{name}(strip_accents={step.strip_accents!r}) is not supported yet")
    if step.input != "content":
        raise ExportError(f"{name}(input={step.input!r}) is not supported: the app passes the text itself")
    if step.token_pattern not in TOKEN_PATTERNS:
        raise ExportError(
            f"{name}(token_pattern={step.token_pattern!r}) is not supported: the runtime splits text only with "
            r"the default r'(?u)\b\w\w+\b' or r'(?u)\b\w+\b'"
        )
    lo, hi = step.ngram_range
    if not 1 <= lo <= hi <= 32:
        raise ExportError(f"{name}(ngram_range={step.ngram_range!r}): the runtime takes n-grams of 1 to 32 words")
    stop = step.get_stop_words()
    return {
        "lowercase": bool(step.lowercase),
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
