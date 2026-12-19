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

# Limits on a token pattern, as TokenPattern in cpp/Text.h has them.
_PATTERN_MAX_LENGTH = 512
_PATTERN_MAX_ITEMS = 32
_PATTERN_MAX_COUNT = 1000


def token_pattern_problem(pattern):
    """Why the runtime can't run a token pattern, or None when it can.

    The runtime runs a subset of re (TokenPattern in cpp/Text.h, which
    documents it): an optional leading (?u); alternatives; \\b; literal
    characters, `.`, \\w \\W \\d \\D \\s \\S, escaped punctuation, \\t \\n \\r
    \\f \\v and sets of them with ranges, each with a greedy repeat. This is
    the same reading, rule for rule (test/text/cases.json lists patterns both
    must take and refuse)."""
    if len(pattern) > _PATTERN_MAX_LENGTH:
        return f"it is longer than {_PATTERN_MAX_LENGTH} characters"
    p, i = pattern, 4 if pattern.startswith("(?u)") else 0
    items, least = 0, 0
    quantifiers = "*+?{"

    def escape(i, in_set):
        """(index after it, is a literal) for the escape whose backslash is before i."""
        if i >= len(p):
            raise _Refused("it ends with a backslash")
        e = p[i]
        if e in "wWdDsS":
            return i + 1, False
        if e in "tnrfv" or e == " " or (" " < e < "\x7f" and not e.isalnum()):
            return i + 1, True
        raise _Refused(f"the escape \\{e}{' in a set' if in_set else ''} isn't supported")

    def charset(i):
        if i < len(p) and p[i] == "^":
            i += 1
        if i < len(p) and p[i] == "]":
            raise _Refused("a set can't start with ]; escape it")
        first = True
        while True:
            if i >= len(p):
                raise _Refused("a set has no closing ]")
            c = p[i]
            i += 1
            if c == "]":
                return i
            if c == "[":
                raise _Refused("a [ inside a set must be escaped")
            if c in "-&~|" and i < len(p) and p[i] == c:
                raise _Refused(f"a set can't hold {c}{c}")
            if c == "-" and not first and not (i < len(p) and p[i] == "]"):
                raise _Refused("a - inside a set must be first, last or a range")
            first = False
            low = c
            if c == "\\":
                if i < len(p) and p[i] == "b":
                    raise _Refused("\\b in a set isn't supported")
                low = p[i] if i < len(p) else ""
                i, literal = escape(i, True)
                if not literal:
                    if i + 1 < len(p) and p[i] == "-" and p[i + 1] != "]":
                        raise _Refused("a range can't start at a class")
                    continue
                low = {"t": "\t", "n": "\n", "r": "\r", "f": "\f", "v": "\v"}.get(low, low)
            if i + 1 < len(p) and p[i] == "-" and p[i + 1] != "]":
                high = p[i + 1]
                i += 2
                if high == "[":
                    raise _Refused("a [ inside a set must be escaped")
                if high == "-":  # a future Python may read it as set difference
                    raise _Refused("a set can't hold --")
                if high == "\\":
                    if i < len(p) and p[i] == "b":
                        raise _Refused("\\b in a set isn't supported")
                    high = p[i] if i < len(p) else ""
                    i, literal = escape(i, True)
                    if not literal:
                        raise _Refused("a range can't end at a class")
                    high = {"t": "\t", "n": "\n", "r": "\r", "f": "\f", "v": "\v"}.get(high, high)
                if high < low:
                    raise _Refused(f"the range {low}-{high} is backwards")
                if i + 1 < len(p) and p[i] == "-" and p[i + 1] != "]":
                    raise _Refused("a - after a range must be escaped")

    def number(i):
        start = i
        while i < len(p) and "0" <= p[i] <= "9":
            i += 1
            if i - start > 4 or int(p[start:i]) > _PATTERN_MAX_COUNT:
                raise _Refused(f"a repeat count is over {_PATTERN_MAX_COUNT}")
        return i, (int(p[start:i]) if i > start else None)

    def quantifier(i):
        """(index after it, the repeat's least count)."""
        if i >= len(p) or p[i] not in quantifiers:
            return i, 1
        q = p[i]
        if q == "{":
            i, low = number(i + 1)
            high = low
            if i < len(p) and p[i] == ",":
                i, high = number(i + 1)
                if low is None and high is None:
                    raise _Refused("a repeat needs a bound: {m,}, {,n} or {m,n}")
            elif low is None:
                raise _Refused("a { must be escaped unless it starts a repeat")
            if i >= len(p) or p[i] != "}":
                raise _Refused("a { must be escaped unless it starts a repeat")
            least = low or 0
            if high is not None and high < least:
                raise _Refused("a repeat's bounds are backwards")
        else:
            least = 1 if q == "+" else 0
        i += 1
        if i < len(p) and p[i] in quantifiers:
            raise _Refused("lazy, possessive or repeated repeats aren't supported")
        return i, least

    try:
        while i < len(p):
            c = p[i]
            i += 1
            if c == "|":
                if least == 0:
                    raise _Refused("an alternative can match an empty string")
                least = 0
                continue
            if c == "\\" and i < len(p) and p[i] == "b":
                i += 1
                if i < len(p) and p[i] in quantifiers:
                    raise _Refused("\\b can't be repeated")
            else:
                if c == "[":
                    i = charset(i)
                elif c == "\\":
                    i, _ = escape(i, False)
                elif c == "(":
                    raise _Refused("groups and inline flags aren't supported (only a leading (?u))")
                elif c in "^$":
                    raise _Refused("anchors (^, $) aren't supported")
                elif c in quantifiers:
                    raise _Refused(f"a repeat ({c}) must follow something to repeat")
                elif c in ")}]":
                    raise _Refused(f"a lone {c} must be escaped")
                i, n = quantifier(i)
                least += n
            items += 1
            if items > _PATTERN_MAX_ITEMS:
                raise _Refused(f"it has more than {_PATTERN_MAX_ITEMS} parts")
        if least == 0:
            raise _Refused("an alternative can match an empty string")
    except _Refused as e:
        return str(e)
    return None


class _Refused(Exception):
    pass


def _unicode_version():
    """This Python's Unicode version, which the runtime must split text by."""
    version = unicodedata.unidata_version
    if version not in UNICODE_VERSIONS:
        raise ExportError(
            f"this Python has Unicode {version}, but the runtime splits text by Unicode {UNICODE_VERSIONS[0]} to "
            f"{UNICODE_VERSIONS[-1]} (Python 3.10 to 3.14); export with one of those Pythons, the one the model "
            "was trained with, or with a newer learnkit-export", reason="limit"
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
                          "'char_wb'", reason="python_code")
    if step.analyzer not in ANALYZERS:
        raise ExportError(
            f"{name}(analyzer={step.analyzer!r}) is not supported: use 'word', 'char' or 'char_wb'",
            reason="invalid",
        )
    # scikit-learn's character analyzers use neither the tokenizer, the token
    # pattern nor the stop words.
    words = step.analyzer == "word"
    for param in ("preprocessor", "tokenizer") if words else ("preprocessor",):
        if getattr(step, param) is not None:
            raise ExportError(
                f"{name}({param}=...) is Python code, which the runtime can't run: use the default {param}",
                reason="python_code",
            )
    if callable(step.strip_accents):
        raise ExportError(f"{name}(strip_accents=...) is Python code, which the runtime can't run: use 'unicode' or "
                          "'ascii'", reason="python_code")
    if step.strip_accents not in (None, "unicode", "ascii"):
        raise ExportError(
            f"{name}(strip_accents={step.strip_accents!r}) is not supported: use 'unicode' or 'ascii'",
            reason="invalid",
        )
    # From 0.22 (schema_version 5); written only when set, so other files
    # still load in older runtimes.
    accents = {"strip_accents": step.strip_accents} if step.strip_accents else {}
    if step.input != "content":
        raise ExportError(
            f"{name}(input={step.input!r}) is not supported: the app passes the text itself",
            reason="limit",
        )
    problem = token_pattern_problem(step.token_pattern) if words else None
    if problem:
        raise ExportError(
            f"{name}(token_pattern={step.token_pattern!r}) is not supported: {problem}. The runtime runs a subset "
            "of re: \\b, literals, ., \\w \\d \\s and their negations, sets [...] and greedy repeats, in "
            "alternatives", reason="not_yet"
        )
    lo, hi = step.ngram_range
    if not 1 <= lo <= hi <= 32:
        unit = "words" if words else "characters"
        raise ExportError(
            f"{name}(ngram_range={step.ngram_range!r}): the runtime takes n-grams of 1 to 32 {unit}",
            reason="limit",
        )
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
        raise ExportError(f"{type(step).__name__}.vocabulary_ has gaps in its indices", reason="invalid")
    return terms


def _vectorizer_dtype(step):
    """Refuses a float dtype other than float64: the counts or weights would
    be rounded to it, which the runtime (float64) doesn't do."""
    dtype = np.dtype(step.dtype)
    if np.issubdtype(dtype, np.floating) and dtype != np.float64:
        raise ExportError(f"{type(step).__name__}(dtype={dtype.name}) is not supported: use float64", reason="not_yet")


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
        raise ExportError(f"{name}(norm={step.norm!r}) is not supported: use 'l1', 'l2' or None", reason="invalid")
    return {
        "idf": _floats(step.idf_, f"{name}.idf_") if step.use_idf else None,
        "norm": step.norm,
        "sublinear_tf": bool(step.sublinear_tf),
    }


@register("HashingVectorizer")
def _hashing_vectorizer(step):
    if np.dtype(step.dtype) != np.float64:
        raise ExportError(
            f"HashingVectorizer(dtype={np.dtype(step.dtype).name}) is not supported: use float64",
            reason="not_yet",
        )
    if step.n_features > MAX_HASH_FEATURES:
        raise ExportError(
            f"HashingVectorizer(n_features={step.n_features}) is not supported: the runtime takes at most "
            f"{MAX_HASH_FEATURES} (2**20)", reason="limit")
    if step.norm not in (None, "l1", "l2"):
        raise ExportError(
            f"HashingVectorizer(norm={step.norm!r}) is not supported: use 'l1', 'l2' or None",
            reason="invalid",
        )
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
        raise ExportError(
            f"FeatureHasher(dtype={np.dtype(step.dtype).name}) is not supported: use float64",
            reason="not_yet",
        )
    if step.n_features > MAX_HASH_FEATURES:
        raise ExportError(
            f"FeatureHasher(n_features={step.n_features}) is not supported: the runtime takes at most "
            f"{MAX_HASH_FEATURES} (2**20)", reason="limit"
        )
    if step.input_type not in ("dict", "pair", "string"):
        raise ExportError(f"FeatureHasher(input_type={step.input_type!r}) is not supported", reason="invalid")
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
