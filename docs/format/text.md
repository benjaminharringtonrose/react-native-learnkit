---
title: Text vectorizers
group: Model format
---

# Text vectorizers

`CountVectorizer`, `TfidfVectorizer`, `TfidfTransformer`, `HashingVectorizer` and `FeatureHasher`.
Each step lists its fields, then what the runtime computes from them; the rules every step follows
are under [Steps](../model-format.md#steps).

## Text vectorizers

### `CountVectorizer`

| Field | Meaning |
| --- | --- |
| `vocabulary` | The terms, in output column order: `vocabulary_` by index |
| `analyzer` | Optional (0.22, `schema_version` 5): `"word"` (when absent), `"char"` or `"char_wb"` |
| `lowercase` | — |
| `strip_accents` | Optional (0.22, `schema_version` 5): `null` (when absent), `"unicode"` or `"ascii"` |
| `token_pattern` | The pattern as scikit-learn has it, from the subset under [Token patterns](#token-patterns); words only |
| `ngram_range` | `[min_n, max_n]`, 1 to 32 |
| `stop_words` | The list `get_stop_words()` gives, or `null`; words only (absent or `null` for characters) |
| `binary` | — |
| `unicode_version` | [Text](../model-format.md#text) |

**Transform:** The text is lowercased (if `lowercase`), split into words of at least two characters
(one, for `\\w+`), and the stop words are dropped. The terms are then the words (for `min_n` = 1)
and every run of 2 to `max_n` words joined by a space, as `_word_ngrams` makes them. Each term in
the vocabulary adds 1 to its column; `binary` sets every count above 0 to 1. Counts are exact.

`strip_accents` applies after lowercasing and before either analyzer, by the file's
`unicode_version`: `"unicode"` keeps the characters of the text's NFKD that aren't combining
(`unicodedata.combining`), `"ascii"` keeps its ASCII characters, as `strip_accents_unicode` and
`strip_accents_ascii` do.

#### Token patterns

The default `"(?u)\\b\\w\\w+\\b"` and `"(?u)\\b\\w+\\b"` (with or without `(?u)`) run in every
version. From 0.22 a pattern may be anything in this subset of Python's `re`, matched as
`re.findall` does (alternatives in order at each position, each repeat longest first and
backtracking), by the file's `unicode_version`:

- an optional leading `(?u)` (Python 3's default for a text pattern);
- alternatives separated by `|`, each a sequence of `\b` and atoms;
- an atom: a literal character, `.` (anything but a newline), `\w`, `\W`, `\d`, `\D`, `\s`, `\S`,
  an escaped ASCII punctuation character or space, `\t`, `\n`, `\r`, `\f`, `\v`, or a set `[...]` or
  `[^...]` of those (but `.`) and ranges `a-z`;
- each atom optionally repeated, greedily: `*`, `+`, `?`, `{m}`, `{m,}`, `{,n}`, `{m,n}`, with
  counts up to 1000.

Anything else is refused: groups, inline flags but a leading `(?u)`, anchors, lazy or possessive
repeats, other escapes, an alternative that can match the empty string, a set that starts with
`]`, holds `[` or a doubled `-`, `&`, `~` or `|`, or has a `-` that is neither first, last nor a
range. A pattern is at most 512 characters and 32 atoms and `\b`s. A runtime before 0.22 refuses
such a pattern by name, so the file keeps its `schema_version`.

With `"char"` or `"char_wb"` the text is lowercased (if `lowercase`), then each run of two or more
whitespace characters (`\s`, by the file's `unicode_version`) becomes one space; a lone tab or
newline stays. `"char"`: the terms are every run of `n` code points for each `n` from `min_n` to
`max_n`, shortest first, as `_char_ngrams` makes them. `"char_wb"`: per word (`str.split()`),
padded with a space on each side, its runs of `n` code points for each `n` in turn; a padded word
shorter than `n` gives itself once and ends that word's terms (`_char_wb_ngrams`).

### `TfidfVectorizer`

- `CountVectorizer`'s parameters, then `TfidfTransformer`'s

**Transform:** The counts, then `TfidfTransformer`.

### `HashingVectorizer`

- `CountVectorizer`'s parameters but `vocabulary`
- plus `n_features` (1 to 2²⁰), `alternate_sign`, `binary`
- `norm` (`"l1"`, `"l2"` or `null`)

**Transform:** Each term's MurmurHash3 (`sklearn.utils.murmurhash3_32` of its UTF-8, seed 0), `h`,
picks column `abs(h) % n_features` (for `h` = -2³¹, `(2³¹ - 1 - (n_features - 1)) % n_features`) and
adds 1 to it, or -1 for `h < 0` with `alternate_sign`. Equal columns are then summed, keeping a sum
of 0 as a stored value, as scipy's `sum_duplicates` does; `binary` sets every stored value to 1, a
stored 0 included, as scikit-learn's `X.data.fill(1)` does. Then the norm, as in `TfidfTransformer`.
Exact but for `"l2"`. Output columns are named `hash0`, `hash1`, ...

### `FeatureHasher`

- `n_features` (1 to 2²⁰)
- `input_type` (`"dict"`, `"pair"` or `"string"`), `alternate_sign`. Reads one [hashed
  feature](../model-format.md#hashed-features)

**Transform:** As `_hashing_fast.transform`, per feature in the row's order: a string value `v`
makes the name `name=v` with value 1 (a `"string"` input's names each have value 1, a boolean is 0
or 1); a value of 0 is skipped; the name's MurmurHash3 `h` picks the column as `HashingVectorizer`'s
does, and the value is negated for `h < 0` with `alternate_sign`. Equal columns are then summed in
the row's order, as `sum_duplicates` does. A sparse row. NaN and infinite values pass through.
Bit-identical. Output columns are named `hash0`, `hash1`, ... A value that isn't a number, boolean,
string or `null` (NaN), or a row of the wrong shape for `input_type`, is a `ValueError`.

### `TfidfTransformer`

| Field | Meaning |
| --- | --- |
| `idf` | `idf_`, one per column; `null` without `use_idf` |
| `norm` | `"l1"`, `"l2"` or `null` |
| `sublinear_tf` | — |

**Transform:** On the row's nonzero values, in column order: `x = log(x); x += 1` (with
`sublinear_tf`), then `x *= idf[j]`, then each value divided by the row's norm (`sum |x|` for
`"l1"`, `sqrt(sum x * x)` for `"l2"`, each summed in column order); a row whose sum is 0 is left as
it is. Exact without `sublinear_tf` and with `"l1"` or `null`.


The exporter refuses what the runtime can't repeat: a custom `analyzer`,
`preprocessor`, `tokenizer` or `strip_accents` function, and token
patterns outside the subset above. `max_df`, `min_df` and `max_features` only shape the
vocabulary at fit time, so they need nothing at run time.
