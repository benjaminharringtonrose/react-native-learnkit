"""Writes cpp/UnicodeTables.h: the Unicode rules scikit-learn's text
vectorizers depend on, as each Python that can run them applies them.

- Word characters: what `\\w` matches in Python's `re` (the default
  token_pattern is `(?u)\\b\\w\\w+\\b`).
- Digits: what `\\d` matches in Python's `re` (token patterns, 0.22).
- Whitespace: what `\\s` matches in Python's `re`, which is also what
  `str.isspace()` and `str.split()` take (the probe checks they agree): the
  character analyzers collapse runs of it (`\\s\\s+`) and `char_wb` splits
  words at it.
- Accent stripping (`strip_accents`): scikit-learn's `'unicode'` keeps the
  characters of NFKD that aren't combining (`unicodedata.combining`), and
  `'ascii'` the ASCII ones. Canonical reordering only moves combining
  characters among themselves, so both are the same character by character:
  the tables hold each code point's NFKD without its combining characters
  (when that isn't the code point itself; Hangul syllables are computed),
  and the combining set. The probe checks every code point both ways.
- Lowercasing: `str.lower()` of each code point, and the two sets its
  Greek final sigma rule reads (CPython's handle_capital_sigma): a capital
  sigma lowercases to final `ς` when the nearest character before it that
  isn't case-ignorable is cased, and the nearest after it isn't.

Every value comes from asking Python itself, code point by code point, not
from the Unicode data files. Python's Unicode version follows its own
version (3.9 and 3.10 have 13.0, 3.14 has 16.0), so the same text can split
differently. Between those versions Unicode almost only adds (new word characters,
new lowercase mappings), so each entry records the versions it holds for,
and the runtime applies the rules of the Python that exported the model.
Lowercase mappings must only be added, never changed or removed; the
script checks that and stops if a new Python breaks it.

Needs uv (it runs each Python). Run from the repository root:

    python scripts/generate_unicode_tables.py > cpp/UnicodeTables.h
"""

import json
import subprocess
import sys

# One Python per Unicode version, oldest first: 3.9 and 3.10 share 13.0.0.
PYTHONS = ["3.10", "3.11", "3.12", "3.13", "3.14"]

# Run inside each Python: its Unicode version and its answers for every code point.
PROBE = r'''
import json, re, sys, unicodedata
W = re.compile(r"\w")
S = re.compile(r"\s")
D = re.compile(r"\d")
def cased(c):
    return (c + "Σ").lower()[-1] == "ς"
def ignorable(c):
    return not cased(c) and ("A" + c + "Σ").lower()[-1] == "ς"
out = {"unicode": unicodedata.unidata_version, "word": [], "digit": [], "space": [], "cased": [], "ignorable": [], "lower": {},
       "combining": [], "strip": {}}
for cp in range(sys.maxunicode + 1):
    if 0xD800 <= cp <= 0xDFFF:
        continue
    c = chr(cp)
    if W.match(c): out["word"].append(cp)
    if D.match(c): out["digit"].append(cp)
    if bool(S.match(c)) != c.isspace() or c.isspace() != (len(("a" + c + "b").split()) == 2):
        raise SystemExit(f"U+{cp:04X}: re's \\s, str.isspace() and str.split() disagree")
    if S.match(c): out["space"].append(cp)
    if cased(c): out["cased"].append(cp)
    elif ignorable(c): out["ignorable"].append(cp)
    comb = unicodedata.combining(c) != 0
    if comb: out["combining"].append(cp)
    nfkd = unicodedata.normalize("NFKD", c)
    kept = "".join(x for x in nfkd if not unicodedata.combining(x))
    if comb and kept:
        raise SystemExit(f"U+{cp:04X}: a combining character whose NFKD keeps {kept!r}")
    if kept.encode("ascii", "ignore") != nfkd.encode("ascii", "ignore"):
        raise SystemExit(f"U+{cp:04X}: its NFKD's ASCII characters aren't its non-combining ones' ")
    if not comb and kept != c and not 0xAC00 <= cp <= 0xD7A3:
        out["strip"][cp] = [ord(x) for x in kept]
    low = c.lower()
    if low != c: out["lower"][cp] = [ord(x) for x in low]
json.dump(out, sys.stdout)
'''


def probe(version):
    run = subprocess.run(["uv", "run", "-q", "--python", version, "--no-project", "python", "-c", PROBE],
                         check=True, capture_output=True, text=True)
    return json.loads(run.stdout)


def spans(sets, name):
    """{code point: (first version index that has it, first after it that doesn't)}.

    Unicode almost only adds, but a character can leave a set (U+1734 stopped
    being case-ignorable in 14.0, when it became a spacing mark). A code point
    that leaves and comes back can't be written as one span, so it stops the
    script."""
    span = {}
    for i, s in enumerate(sets):
        for cp in s:
            if cp not in span:
                span[cp] = [i, len(sets)]
            elif span[cp][1] != len(sets):
                raise SystemExit(f"{name}: U+{cp:04X} leaves and comes back")
        if i:
            for cp in sets[i - 1] - s:
                span[cp][1] = i
    return {cp: tuple(v) for cp, v in span.items()}


def ranges(span):
    out = []
    for cp in sorted(span):
        if out and out[-1][1] == cp - 1 and tuple(out[-1][2:]) == span[cp]:
            out[-1][1] = cp
        else:
            out.append([cp, cp, *span[cp]])
    return out


def emit_ranges(name, rs, n):
    print(f"// {len(rs)} ranges: {{first, last, since, until}} (version indexes; until {n} means current), sorted.")
    print(f"constexpr uint32_t {name}[][4] = {{")
    for i in range(0, len(rs), 4):
        print("    " + " ".join(f"{{0x{a:X}, 0x{b:X}, {f}, {u}}}," for a, b, f, u in rs[i : i + 4]))
    print("};")
    print()


def main():
    found = [probe(v) for v in PYTHONS]
    versions = [f["unicode"] for f in found]
    if len(set(versions)) != len(versions):
        raise SystemExit(f"two Pythons share a Unicode version: {versions}")

    word = ranges(spans([set(f["word"]) for f in found], "word"))
    space = ranges(spans([set(f["space"]) for f in found], "space"))
    digit = ranges(spans([set(f["digit"]) for f in found], "digit"))
    cased = ranges(spans([set(f["cased"]) for f in found], "cased"))
    ignorable = ranges(spans([set(f["ignorable"]) for f in found], "case-ignorable"))

    combining = ranges(spans([set(f["combining"]) for f in found], "combining"))
    strips = [{int(k): tuple(v) for k, v in f["strip"].items()} for f in found]
    strip = {}
    for i, mapping in enumerate(strips):
        for cp, kept in mapping.items():
            if cp in strip and strip[cp][0] != kept:
                raise SystemExit(f"U+{cp:04X} strips differently in Unicode {versions[i]}")
            strip.setdefault(cp, (kept, i))
        if i and set(strips[i - 1]) - set(mapping):
            raise SystemExit(f"Unicode {versions[i]} drops a decomposition")

    lowers = [{int(k): tuple(v) for k, v in f["lower"].items()} for f in found]
    lower = {}
    for i, mapping in enumerate(lowers):
        for cp, low in mapping.items():
            if cp in lower and lower[cp][0] != low:
                raise SystemExit(f"U+{cp:04X} lowercases differently in Unicode {versions[i]}")
            lower.setdefault(cp, (low, i))
        if i and set(lowers[i - 1]) - set(mapping):
            raise SystemExit(f"Unicode {versions[i]} drops a lowercase mapping")
    for cp, (low, _) in lower.items():
        if len(low) > 2:
            raise SystemExit(f"U+{cp:04X} lowercases to {len(low)} characters; the table holds 2")

    print(f"// Generated by scripts/generate_unicode_tables.py from Python {', '.join(PYTHONS)}. Do not edit.")
    print("//")
    print("// Core file: C++17.")
    print("// clang-format off")
    print("#pragma once")
    print()
    print("#include <cstdint>")
    print()
    print("namespace learnkit {")
    print("namespace unicode {")
    print()
    print("// The Unicode versions the tables cover, oldest first. An entry holds")
    print("// for version indexes since <= v < until.")
    print("constexpr const char* kVersions[] = {" + ", ".join(f'"{v}"' for v in versions) + "};")
    print()
    print("// What \\w matches in Python's re.")
    emit_ranges("kWord", word, len(versions))
    print("// What \\d matches in Python's re.")
    emit_ranges("kDigit", digit, len(versions))
    print("// What \\s matches in Python's re (also str.isspace() and str.split()).")
    emit_ranges("kSpace", space, len(versions))
    print("// Case-ignorable (skipped by the final sigma rule).")
    emit_ranges("kCaseIgnorable", ignorable, len(versions))
    print("// Cased and not case-ignorable.")
    emit_ranges("kCased", cased, len(versions))
    print("// str.lower() of each code point it changes: {code point, first, second or 0, version index}; "
          f"{len(lower)} entries.")
    print("constexpr uint32_t kLower[][4] = {")
    items = sorted(lower.items())
    for i in range(0, len(items), 4):
        print("    " + " ".join(f"{{0x{cp:X}, 0x{low[0]:X}, 0x{low[1] if len(low) > 1 else 0:X}, {v}}},"
                                for cp, (low, v) in items[i : i + 4]))
    print("};")
    print()
    print("// What unicodedata.combining() says is combining (strip_accents drops it).")
    emit_ranges("kCombining", combining, len(versions))
    data, entries = [], []
    for cp, (kept, v) in sorted(strip.items()):
        entries.append((cp, len(data), len(kept), v))
        data.extend(kept)
    if len(data) >= 1 << 16 or max(e[2] for e in entries) >= 1 << 8:
        raise SystemExit("the strip table outgrew its 16-bit offsets or 8-bit lengths")
    print("// Each code point's NFKD without its combining characters, where that isn't the code point")
    print(f"// itself (Hangul syllables aside): {{code point, offset into kStripData, length, version index}}; "
          f"{len(entries)} entries.")
    print("struct StripEntry {")
    print("  uint32_t cp;")
    print("  uint16_t offset;")
    print("  uint8_t length;")
    print("  uint8_t since;")
    print("};")
    print("constexpr StripEntry kStrip[] = {")
    for i in range(0, len(entries), 4):
        print("    " + " ".join(f"{{0x{cp:X}, {o}, {n}, {v}}}," for cp, o, n, v in entries[i : i + 4]))
    print("};")
    print("constexpr uint32_t kStripData[] = {")
    for i in range(0, len(data), 12):
        print("    " + " ".join(f"0x{c:X}," for c in data[i : i + 12]))
    print("};")
    print()
    print("}  // namespace unicode")
    print("}  // namespace learnkit")
    print(f"wrote tables for Unicode {', '.join(versions)}", file=sys.stderr)


if __name__ == "__main__":
    main()
