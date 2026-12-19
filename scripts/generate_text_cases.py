"""Writes test/text/cases.json: strings with what each Python makes of them,
for the C++ text tests (cpp/Text.cpp): str.lower(), and re.findall with
scikit-learn's default token_pattern `(?u)\\b\\w\\w+\\b` and with
`(?u)\\b\\w+\\b`, both on the lowered text; and the character analyzers'
n-grams of the lowered text (scikit-learn's `_char_ngrams` with n from 1 to 3
and `_char_wb_ngrams` with n from 2 to 4, copied here: the Pythons uv runs
have no scikit-learn, and the parity fixtures check them against it); and
`strip_accents_unicode` and `strip_accents_ascii` of the lowered text (also
copied). For the first cases, also `re.findall` of each of PATTERNS (common
token patterns, and random ones from the subset `TokenPattern` in
cpp/Text.h runs) on the text as it is; and REFUSED, patterns the runtime and
the exporter refuse.

Hand-picked strings cover the known traps; random ones draw from many
scripts and from every plane. Each case holds the newest Python's answers,
and under "older" the answers of each older Unicode version that differ.
Needs uv, like scripts/generate_unicode_tables.py (the same Pythons). Run
from the repository root:

    python scripts/generate_text_cases.py
"""

import json
import random
import subprocess
import sys
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "test" / "text" / "cases.json"
PYTHONS = ["3.10", "3.11", "3.12", "3.13", "3.14"]  # as in generate_unicode_tables.py

# Run inside each Python: reads the strings from stdin, writes its answers.
ANSWER = r'''
import json, re, sys, unicodedata
_white_spaces = re.compile(r"\s\s+")

def char_ngrams(text_document, ngram_range):  # scikit-learn's _char_ngrams
    text_document = _white_spaces.sub(" ", text_document)
    text_len = len(text_document)
    min_n, max_n = ngram_range
    if min_n == 1:
        ngrams = list(text_document)
        min_n += 1
    else:
        ngrams = []
    for n in range(min_n, min(max_n + 1, text_len + 1)):
        for i in range(text_len - n + 1):
            ngrams.append(text_document[i : i + n])
    return ngrams

def char_wb_ngrams(text_document, ngram_range):  # scikit-learn's _char_wb_ngrams
    text_document = _white_spaces.sub(" ", text_document)
    min_n, max_n = ngram_range
    ngrams = []
    for w in text_document.split():
        w = " " + w + " "
        w_len = len(w)
        for n in range(min_n, max_n + 1):
            offset = 0
            ngrams.append(w[offset : offset + n])
            while offset + n < w_len:
                offset += 1
                ngrams.append(w[offset : offset + n])
            if offset == 0:
                break
    return ngrams

def strip_accents_unicode(s):  # scikit-learn's
    try:
        s.encode("ASCII", errors="strict")
        return s
    except UnicodeEncodeError:
        normalized = unicodedata.normalize("NFKD", s)
        return "".join([c for c in normalized if not unicodedata.combining(c)])

def strip_accents_ascii(s):  # scikit-learn's
    nkfd_form = unicodedata.normalize("NFKD", s)
    return nkfd_form.encode("ASCII", "ignore").decode("ASCII")

job = json.load(sys.stdin)
texts, patterns, with_tokens = job["texts"], [re.compile(p) for p in job["patterns"]], job["with_tokens"]
out = []
for i, t in enumerate(texts):
    low = t.lower()
    out.append({"lower": low, "words2": re.findall(r"(?u)\b\w\w+\b", low),
                "words1": re.findall(r"(?u)\b\w+\b", low),
                "char13": char_ngrams(low, (1, 3)), "charwb24": char_wb_ngrams(low, (2, 4)),
                "unicode": strip_accents_unicode(low), "ascii": strip_accents_ascii(low)})
    if i < with_tokens:
        out[-1]["tokens"] = [p.findall(t) for p in patterns]
json.dump({"unicode": unicodedata.unidata_version, "answers": out}, sys.stdout)
'''

CRAFTED = [
    "", "a", "ab", "Hello, World!", "don't stop-believing", "snake_case and kebab-case", "x1 2y 33 4",
    "Café crème brûlée", "naïve résumé", "é café",  # combining acute
    "ΣΊΣΥΦΟΣ", "ΌΣΟΣ ΣΑΣ", "ΑΣ.", "Σ", "ΑΣ'Β", "aΣ", "Σa", "ʰΣ", "AʰΣ", "ΑΣ́", "ΑΣ́Β",
    "İstanbul İzmir", "ẞtraße", "ǅemal ǄEMAL", "ﬁne ﬂow",
    "中文分词测试 日本語のテキスト", "한국어 텍스트", "ไทยภาษา", "हिन्दी पाठ", "العربية ١٢٣ نص", "עברית",
    "Ⅷ Ⅻ ² ³ ½ ①", "ＡＢＣ ｆｕｌｌ", "𝐀𝐁𝐂 𝒳𝒴", "𐐀𐐁 Deseret", "😀 smile 😀😀 👍🏽 👨‍👩‍👧",
    "zero​width", "zw‌nj", "nb sp", "ideo　space", "tab\tnew\nline", "a_b __ _",
    "ﾊﾝｶｸ", "ⓐⓑⓒ", "ᎠᎡᎢ cherokee ꭰꭱ", "Ꙁ ꙁ", "ⰀⰁ glagolitic",
    # Whitespace for the character analyzers: a run of two or more becomes
    # one space, a lone tab or newline stays; leading, trailing, only spaces.
    "a  b\t\tc\n d", " lead", "trail ", "   ", "\n", "x\u3000\u3000y", "p\u2028q\u2029\u2029r",
    "\x1c\x1d\x1e\x1f", "abc", "a b c",
    # Accent stripping: precomposed and combining accents, compatibility forms,
    # Hangul syllables, a decomposition into several characters, marks alone.
    "Ångström Ærøskøbing", "ǅ ǈ ǋ ﬀ ﬃ ﬅ", "x\u0301\u0327y\u0308", "\u0301\u0302", "한국어 강", "\ufdfa \u2474 \u33a1",
    "\u1e9b\u0323 \u0344 \u0f73 ᾅ", "Ⅻ ⅷ ① ⒜ ﹏ ｶ ㌀", "𝔄𝔅 𝟘𝟙 \U0001F130",
    # Changed between Unicode versions: U+1734 stopped being case-ignorable
    # in 14.0; Vithkuqi letters (14.0) are new word characters with case;
    # CJK Extension H (15.0) and Garay (16.0) are new word characters.
    "ΑΣ\u1734", "ΑΣ\u1734Β", "\U00010570\U00010571 vithkuqi", "\U00031350\U00031351 ext-h",
    "\U00010D50\U00010D51 garay \U00010D70",
]


# Token patterns people give vectorizers, then random ones (random_patterns).
COMMON_PATTERNS = [
    r"\S+", r"[^\s]+", r"\w+", r"(?u)\b\w\w\w+\b", r"\b\w{3,}\b", r"\w{2,}", r"[a-zA-Z]+", r"[a-zA-Z]{2,}",
    r"(?u)\b[^\d\W]+\b", r"\b[^\d\W]{2,}\b", r"[A-Za-z0-9]+", r"\d+", r"[#@]?\w+", r"\w+|[^\w\s]",
    r"(?u)\b\w\w+\b|[!?.]", r"[\w']+", r"\w+'?\w*", r"[a-zà-ÿ]+", r"\b\w\b", r".", r"\s+", r"[^a-z ]+",
    r"\w+[-_]\w+|\w+", "[\U0001F300-\U0001F64F]", r"\d{1,3}", r"\b\d{2,4}\b", r"Σ+|σ+",
    # 0.22: groups (one capturing: its text is the token), anchors, lookarounds, lazy repeats.
    r"(\w+)", r"(?:\w+)", r"^\w+", r"\w+$", r"\w+?", r"\B\w+", r"(?u)\b(\w\w+)\b", r"(?:\w+[-'])*\w+",
    r"#(\w+)", r"(?:#|@)?\w+", r"\w+(?=[.!?])", r"(?<=#)\w+", r"(?<![#@])\b\w+", r"\b\w+(?!')\b",
    r"\$?\d+(?:\.\d+)?", r"(?P<word>\w+)'s", r"(\w)\w*", r"\w+?\b", r"(?:ab)+|\w", r"\A\w+|\w+\Z",
    r"[a-z]+(?:-[a-z]+){0,2}", r"(?:\w{2}){1,3}?", r"(a|ab)(?:c|bcd)?", r"(?=\w*\d)\w+", r".+?(?:\s|$)",
    r"\w+(?<!s)\b",
]

# Patterns outside the subset: both sides refuse them by name.
REFUSED = [
    r"(?i)\w+", r"\w*", r"\b", r"a|", r"", r"\w{,}", r"a{2", r"\w{3,2}", r"[]a]", r"[a--]", r"[z-a]", r"[\w-z]",
    r"[a", r"\x41", r"\1", r"\b+", r"]", r"\w{1001}", r"[[a]]", r"[,--z]", r"\Z", r"\p{L}", r"a**",
    # 0.22's groups and lookarounds: what stays outside.
    r"(a)(b)", r"(?=(a))a", r"(?<=a+)b", r"(?<=a|bc)d", r"(?:a*)+", r"(a?)*b", r"(?P<x>a)(?P=x)", r"(?>a)b",
    r"a*+", r"a+?+", r"(?#note)a", r"(?i:a)b", r"(?<name>a)", r"(?P<1>a)", r"(a", r"a)", r"(?=a)", r"\b(?!x)",
    r"(?=a)+b", r"^*a", r"(?:\b)+a", "(?:" * 9 + "ab" + "){2}" * 9, r"(?u)a(?u)",
]


def random_patterns(rng, n):
    """Patterns from the subset's grammar, each alternative taking a character at least."""
    literals = ["a", "b", "e", "Σ", "σ", "é", "1", " ", "-", "'", "_", "\\.", "\\-", "\\'", "\\t", "\\n", "😀"]
    classes = ["\\w", "\\W", "\\d", "\\D", "\\s", "\\S"]

    def atom():
        r = rng.random()
        if r < 0.3:
            return rng.choice(literals)
        if r < 0.55:
            return rng.choice(classes)
        if r < 0.6:
            return "."
        parts = []
        for _ in range(rng.randint(1, 3)):
            k = rng.random()
            if k < 0.35:
                parts.append(rng.choice(classes))
            elif k < 0.7:
                lo = rng.choice("adkA0α")
                parts.append(lo + "-" + chr(ord(lo) + rng.randint(0, 12)))
            else:
                parts.append(rng.choice(["x", "é", "_", "\\-", "\\]", "'", "Σ"]))
        return "[" + ("^" if rng.random() < 0.3 else "") + "".join(parts) + "]"

    def quantifier():
        return rng.choice(["", "", "", "+", "+", "*", "?", "{2}", "{1,3}", "{2,}", "{,2}", "{0,1}"])

    out = []
    while len(out) < n:
        alternatives = []
        for _ in range(rng.choice([1, 1, 1, 2, 3])):
            items, least = [], 0
            if rng.random() < 0.3:
                items.append("\\b")
            for _ in range(rng.randint(1, 3)):
                q = quantifier()
                items.append(atom() + q)
                least += 0 if q in ("*", "?", "{,2}", "{0,1}") else 1
            if rng.random() < 0.3:
                items.append("\\b")
            if least == 0:
                break
            alternatives.append("".join(items))
        else:
            out.append(("(?u)" if rng.random() < 0.2 else "") + "|".join(alternatives))
    return out


def random_group_patterns(rng, n):
    """0.22: patterns with groups (at most one capturing), lookarounds,
    anchors and lazy repeats; each alternative takes a character at least,
    and a repeated group's body does too. Inside a group, repeats are
    bounded, and a group repeated without bound has a body of fixed width,
    so Python's own backtracking stays quick."""
    atoms = [r"\w", r"\d", r"\s", r"\S", r"\W", "a", "b", "e", "'", "-", "[a-e]", r"[^\s]", ".", "σ"]
    quants = ["", "", "+", "*", "?", "{1,2}", "+?", "*?", "??", "{2}"]
    bounded = ["", "", "?", "{1,2}", "??", "{2}"]
    asserts = [r"\b", r"\B", "^", "$", r"\A", r"\Z"]

    def piece(depth, captured, fixed):
        """(text, the least it consumes)."""
        r = rng.random()
        if depth < 2 and r < 0.25:
            q = rng.choice(["", "", "+", "?", "*", "{1,2}", "+?"] if depth == 0 and not fixed else ["", "?"])
            inner, least = seq(depth + 1, captured, fixed or q in ("+", "*", "+?") or q == "?" and fixed)
            if fixed:
                q = ""
            capture = not captured[0] and rng.random() < 0.4
            captured[0] = captured[0] or capture
            k = {"": 1, "+": 1, "{1,2}": 1, "+?": 1}.get(q, 0) * least
            return ("(" if capture else "(?:") + inner + ")" + q, k
        if depth < 2 and r < 0.35:
            kind = rng.choice(["?=", "?!", "?<=", "?<!"])
            return "(" + kind + rng.choice(atoms) * rng.choice([1, 1, 2]) + ")", 0
        if r < 0.42:
            return rng.choice(asserts), 0
        q = "" if fixed else rng.choice(quants if depth == 0 else bounded)
        return rng.choice(atoms) + q, 0 if q in ("*", "?", "*?", "??") else 1

    def seq(depth, captured, fixed=False):
        parts, least = [], 0
        for _ in range(rng.randint(1, 3)):
            text, k = piece(depth, captured, fixed)
            parts.append(text)
            least += k
        if least == 0:
            parts.append(rng.choice(atoms))
            least = 1
        return "".join(parts), least

    out = []
    while len(out) < n:
        captured = [False]
        out.append("|".join(seq(0, captured)[0] for _ in range(rng.choice([1, 1, 2]))))
    return out


def pool():
    blocks = [
        (0x20, 0x7E), (0xA0, 0x24F), (0x300, 0x36F), (0x370, 0x3FF), (0x400, 0x52F), (0x530, 0x58F),
        (0x590, 0x6FF), (0x900, 0x97F), (0xE00, 0xE7F), (0x1E00, 0x1FFF), (0x2000, 0x206F), (0x2070, 0x218F),
        (0x2460, 0x24FF), (0x2C00, 0x2C5F), (0x3000, 0x30FF), (0x4E00, 0x4E80), (0xAC00, 0xAC80), (0xFB00, 0xFB06),
        (0xFF00, 0xFFEF), (0x10400, 0x1044F), (0x1D400, 0x1D4FF), (0x1E900, 0x1E95F), (0x1F300, 0x1F64F),
    ]
    chars = [chr(c) for a, b in blocks for c in range(a, b + 1) if not 0xD800 <= c <= 0xDFFF]
    return chars + ["Σ", "Σ", "Σ", "İ", " ", " ", "'"] * 20


def random_strings(rng, n):
    chars = pool()
    out = []
    for i in range(n):
        if i % 10 == 0:  # any code point at all, assigned or not
            s = "".join(chr(rng.choice([rng.randrange(0, 0xD800), rng.randrange(0xE000, sys.maxunicode + 1)]))
                        for _ in range(rng.randint(1, 20)))
        else:
            s = "".join(rng.choice(chars) for _ in range(rng.randint(1, 30)))
        out.append(s)
    return out


def answers(version, job):
    run = subprocess.run(["uv", "run", "-q", "--python", version, "--no-project", "python", "-W", "error", "-c",
                          ANSWER], input=json.dumps(job), check=True, capture_output=True, text=True)
    return json.loads(run.stdout)


def main():
    rng = random.Random(20261217)
    texts = CRAFTED + random_strings(rng, 3000)
    patterns = COMMON_PATTERNS + random_patterns(random.Random(20261219), 120)
    patterns += random_group_patterns(random.Random(20261220), 120)
    job = {"texts": texts, "patterns": patterns, "with_tokens": len(CRAFTED) + 400}
    found = [answers(v, job) for v in PYTHONS]
    newest = found[-1]
    cases = []
    differ = 0
    for i, text in enumerate(texts):
        case = {"text": text, **newest["answers"][i]}
        older = {}
        for f in found[:-1]:
            a = f["answers"][i]
            diff = {k: v for k, v in a.items() if v != case[k]}
            if diff:
                older[f["unicode"]] = diff
        if older:
            case["older"] = older
            differ += 1
        cases.append(case)
    doc = {"unicode": [f["unicode"] for f in found], "patterns": patterns, "refused": REFUSED, "cases": cases}
    OUT.write_text(json.dumps(doc, ensure_ascii=True, separators=(",", ":")) + "\n")
    print(f"wrote {len(cases)} cases to {OUT}; {differ} differ in an older Unicode version")


if __name__ == "__main__":
    main()
