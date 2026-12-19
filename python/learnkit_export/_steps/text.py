"""Text vectorizers and FeatureHasher (cpp/Vectorizers.cpp, cpp/Text.cpp)."""

import unicodedata
import numpy as np
from .._format import UNICODE_VERSIONS
from ..errors import ExportError
from ._base import _floats, output_dtype, register


# ---------------------------------------------------------------------------
# Text
# ---------------------------------------------------------------------------

VECTORIZERS = ("CountVectorizer", "TfidfVectorizer", "HashingVectorizer")

# The most columns the runtime gives a HashingVectorizer: sklearn's default.
MAX_HASH_FEATURES = 2**20

# Limits on a token pattern, as TokenPattern in cpp/Text.h has them.
_PATTERN_MAX_LENGTH = 512
_PATTERN_MAX_ITEMS = 32
_PATTERN_MAX_EXPANDED = 64
_PATTERN_MAX_COUNT = 1000


def token_pattern_problem(pattern):
    """Why the runtime can't run a token pattern, or None when it can.

    The runtime runs a subset of re (TokenPattern in cpp/Text.h, which
    documents it): an optional leading (?u); alternatives; literal
    characters, `.`, \\w \\W \\d \\D \\s \\S, escaped punctuation, \\t \\n \\r
    \\f \\v and sets of them with ranges, each with a greedy or lazy repeat;
    from 0.22 groups (at most one capturing), lookarounds and the assertions
    \\b \\B ^ $ \\A \\Z. This is the same reading, rule for rule
    (test/text/cases.json lists patterns both must take and refuse)."""
    refusal = token_pattern_refusal(pattern)
    return None if refusal is None else refusal[0]


def token_pattern_refusal(pattern):
    """(why, reason) for a token pattern the runtime can't run, or None.
    The reason is "invalid" where Python or scikit-learn refuse the pattern
    themselves, else "limit" (outside the runtime's subset of re)."""
    try:
        _PatternChecker(pattern).check()
    except _Refused as e:
        return str(e), e.reason
    return None


class _Refused(Exception):
    def __init__(self, message, reason="limit"):
        super().__init__(message)
        self.reason = reason


_NONE = None  # an unbounded repeat


class _PatternChecker:
    """TokenPattern's parser (cpp/Text.cpp), as a checker: each node is
    (kind, least, fixed width or None, expanded parts)."""

    def __init__(self, pattern):
        self.p = pattern
        self.i = 4 if pattern.startswith("(?u)") else 0
        self.parts = self.captures = self.looks = 0

    def check(self):
        if len(self.p) > _PATTERN_MAX_LENGTH:
            raise _Refused(f"it is longer than {_PATTERN_MAX_LENGTH} characters")
        alternatives = self.alternation(False)
        if self.i < len(self.p):
            raise _Refused("a lone ) must be escaped")
        if any(a[0] == 0 for a in alternatives):
            raise _Refused("an alternative can match an empty string")
        if sum(a[2] for a in alternatives) > _PATTERN_MAX_EXPANDED:
            raise _Refused(f"its repeated groups make more than {_PATTERN_MAX_EXPANDED} parts")

    # A sequence is (least, width or None, expanded); an alternation a list of them.
    def alternation(self, in_group):
        p, out, seq = self.p, [], [0, 0, 0]
        while self.i < len(p):
            c = p[self.i]
            if c == ")":
                if not in_group:
                    raise _Refused("a lone ) must be escaped")
                break
            self.i += 1
            if c == "|":
                out.append(tuple(seq))
                seq = [0, 0, 0]
                continue
            least, width, expanded = self.term(c)
            seq[0] += least
            seq[1] = None if seq[1] is None or width is None else seq[1] + width
            seq[2] += expanded
        out.append(tuple(seq))
        return out

    @staticmethod
    def summary(alternatives):
        least = min(a[0] for a in alternatives)
        widths = {a[1] for a in alternatives}
        width = widths.pop() if len(widths) == 1 else None
        return least, width, sum(a[2] for a in alternatives)

    def count(self):
        self.parts += 1
        if self.parts > _PATTERN_MAX_ITEMS:
            raise _Refused(f"it has more than {_PATTERN_MAX_ITEMS} parts")

    def assertion(self, name):
        self.count()
        if self.i < len(self.p) and self.p[self.i] in "*+?{":
            raise _Refused(f"{name} can't be repeated")
        return 0, 0, 1

    def term(self, c):
        p = self.p
        if c == "\\" and self.i < len(p) and p[self.i] in "bBAZ":
            self.i += 1
            return self.assertion("\\" + p[self.i - 1])
        if c in "^$":
            return self.assertion(c)
        if c == "(":
            return self.group()
        self.count()
        self.atom(c)
        low, high = self.quantifier()
        return low, (low if low == high else None), 1

    def group(self):
        p = self.p
        capture = look = behind = False
        if self.i < len(p) and p[self.i] == "?":
            self.i += 1
            k = p[self.i] if self.i < len(p) else ""
            if k == ":":
                self.i += 1
            elif k in ("=", "!") and k:
                self.i += 1
                look = True
            elif k == "<" and self.i + 1 < len(p) and p[self.i + 1] in "=!":
                look = behind = True
                self.i += 2
            elif k == "P" and self.i + 1 < len(p) and p[self.i + 1] == "<":
                self.i += 2
                start = self.i
                while self.i < len(p) and p[self.i] != ">":
                    ch = p[self.i]
                    ok = ch == "_" or "a" <= ch <= "z" or "A" <= ch <= "Z" or (self.i > start and "0" <= ch <= "9")
                    if not ok:
                        raise _Refused("a group name must be ASCII letters, digits and _, not starting with a digit")
                    self.i += 1
                if self.i >= len(p) or self.i == start:
                    raise _Refused("a named group needs a name and a >")
                self.i += 1
                capture = True
            else:
                raise _Refused("inline flags, backreferences, comments, atomic and conditional groups aren't "
                               "supported (only (?:...), (?P<name>...), lookarounds and a leading (?u))")
        else:
            capture = True
        if capture:
            if self.looks:
                raise _Refused("a capturing group inside a lookaround isn't supported")
            self.captures += 1
            if self.captures > 1:
                raise _Refused("it has more than one capturing group, which scikit-learn refuses", "invalid")
        if look:
            self.looks += 1
        least, width, expanded = self.summary(self.alternation(True))
        if look:
            self.looks -= 1
        if self.i >= len(p):
            raise _Refused("a group has no closing )")
        self.i += 1
        if look:
            if self.i < len(p) and p[self.i] in "*+?{":
                raise _Refused("a lookaround can't be repeated")
            if behind and width is None:
                raise _Refused("a lookbehind must match a fixed number of characters (as Python requires)", "invalid")
            return 0, 0, expanded
        if self.i < len(p) and p[self.i] in "*+?{" and least == 0:
            raise _Refused("a repeated group can match an empty string")
        low, high = self.quantifier()
        fixed = None if width is None or low != high else width * low
        return least * low, fixed, expanded * (low + 1 if high is _NONE else high)

    def escape(self, in_set):
        """True for a literal escape, False for a class."""
        p = self.p
        if self.i >= len(p):
            raise _Refused("it ends with a backslash")
        e = p[self.i]
        self.i += 1
        if e in "wWdDsS":
            return False
        if e in "tnrfv" or e == " " or (" " < e < "\x7f" and not e.isalnum()):
            return True
        raise _Refused(f"the escape \\{e}{' in a set' if in_set else ''} isn't supported")

    def atom(self, c):
        if c == ".":
            return
        if c == "[":
            return self.charset()
        if c == "\\":
            self.escape(False)
            return
        if c in "*+?{":
            raise _Refused(f"a repeat ({c}) must follow something to repeat")
        if c in "}]":
            raise _Refused(f"a lone {c} must be escaped")

    def charset(self):
        p, i = self.p, self.i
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
                self.i = i
                return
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
                self.i = i
                literal = self.escape(True)
                i = self.i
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
                    self.i = i
                    if not self.escape(True):
                        raise _Refused("a range can't end at a class")
                    i = self.i
                    high = {"t": "\t", "n": "\n", "r": "\r", "f": "\f", "v": "\v"}.get(high, high)
                if high < low:
                    raise _Refused(f"the range {low}-{high} is backwards")
                if i + 1 < len(p) and p[i] == "-" and p[i + 1] != "]":
                    raise _Refused("a - after a range must be escaped")

    def number(self):
        p, start = self.p, self.i
        while self.i < len(p) and "0" <= p[self.i] <= "9":
            self.i += 1
            if self.i - start > 4 or int(p[start:self.i]) > _PATTERN_MAX_COUNT:
                raise _Refused(f"a repeat count is over {_PATTERN_MAX_COUNT}")
        return int(p[start:self.i]) if self.i > start else None

    def quantifier(self):
        """(low, high), high None when unbounded."""
        p = self.p
        if self.i >= len(p) or p[self.i] not in "*+?{":
            return 1, 1
        q = p[self.i]
        if q == "{":
            self.i += 1
            low = self.number()
            high = low
            if self.i < len(p) and p[self.i] == ",":
                self.i += 1
                high = self.number()
                if low is None and high is None:
                    raise _Refused("a repeat needs a bound: {m,}, {,n} or {m,n}")
            elif low is None:
                raise _Refused("a { must be escaped unless it starts a repeat")
            if self.i >= len(p) or p[self.i] != "}":
                raise _Refused("a { must be escaped unless it starts a repeat")
            low = low or 0
            if high is not None and high < low:
                raise _Refused("a repeat's bounds are backwards")
        else:
            low, high = {"*": (0, None), "+": (1, None), "?": (0, 1)}[q]
        self.i += 1
        lazy = self.i < len(p) and p[self.i] == "?"
        if lazy:
            self.i += 1
        if self.i < len(p) and p[self.i] in "*+?{":
            raise _Refused("possessive or repeated repeats aren't supported")
        return low, high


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
    refusal = token_pattern_refusal(step.token_pattern) if words else None
    if refusal:
        problem, reason = refusal
        raise ExportError(
            f"{name}(token_pattern={step.token_pattern!r}) is not supported: {problem}. The runtime runs a subset "
            "of re: literals, ., \\w \\d \\s and their negations, sets [...], groups (one capturing), "
            "lookarounds, \\b \\B ^ $ \\A \\Z, greedy and lazy repeats, in alternatives",
            reason="invalid" if reason == "invalid" else "limit",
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


@register("CountVectorizer")
def _count_vectorizer(step):
    return {
        "type": "CountVectorizer",
        **_word_analyzer(step),
        "binary": bool(step.binary),
        "vocabulary": _vocabulary(step),
        **output_dtype(step, "CountVectorizer"),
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
        **output_dtype(step, "HashingVectorizer"),
    }


@register("FeatureHasher")
def _feature_hasher(step):
    # 0.20. Its input column is a "hashed" feature: what FeatureHasher takes
    # per row, which the runtime hashes as _hashing_fast does.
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
        **output_dtype(step, "FeatureHasher"),
    }


@register("TfidfVectorizer")
def _tfidf_vectorizer(step):
    return {
        "type": "TfidfVectorizer",
        **_word_analyzer(step),
        "binary": bool(step.binary),
        "vocabulary": _vocabulary(step),
        **_tfidf_weights(step, "TfidfVectorizer"),
        **output_dtype(step, "TfidfVectorizer"),
    }


@register("TfidfTransformer")
def _tfidf_transformer(step):
    # 0.22: float32 counts (a CountVectorizer with dtype=np.float32) leave idf_
    # in float32, and scikit-learn weighs them in float32.
    idf = getattr(step, "idf_", None)
    float32 = {"fit_dtype": "float32"} if getattr(idf, "dtype", None) == np.float32 else {}
    return {"type": "TfidfTransformer", **_tfidf_weights(step, "TfidfTransformer"), **float32}
