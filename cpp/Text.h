// Text as scikit-learn's vectorizers see it: Python's str.lower() and the
// words its `re` finds, from tables generated from Python itself
// (cpp/UnicodeTables.h). Python's Unicode version depends on the Python
// (3.10 has 13.0, 3.14 has 16.0), so each function takes the index of the
// version to follow: the one the exporting Python had.
//
// Core file: C++17.
#pragma once

#include <cstddef>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace learnkit {
namespace text {

// UTF-8 to code points; a byte that isn't valid UTF-8 becomes U+FFFD (not a
// word character). Python never sees such text, so it has no rule to match.
std::u32string decodeUtf8(std::string_view s);
std::string encodeUtf8(std::u32string_view s);

// The index of a Unicode version ("15.1.0") in the tables, or -1 if they
// don't have it.
int unicodeIndex(std::string_view version);
// The Unicode versions the tables cover, oldest first.
std::vector<std::string> unicodeVersions();

// What Python's re matches with \w.
bool isWord(char32_t c, int unicode);

// Python's str.lower(): each character's full lowercase mapping, and Greek
// capital sigma to final ς where CPython's rule says so.
std::u32string lower(std::u32string_view s, int unicode);

// The words of `s` as `re.findall` gives them for `\b\w\w+\b` (minLength 2,
// scikit-learn's default token_pattern) or `\b\w+\b` (minLength 1): the
// maximal runs of word characters at least that long.
std::vector<std::u32string> words(std::u32string_view s, size_t minLength, int unicode);

// A token_pattern outside the two above (0.22): a small subset of Python's
// re, matched as `re.findall` does, by the Unicode version passed to
// `findall`. The subset, enough for the patterns vectorizers are given:
//   - an optional "(?u)" first (Python 3's default for str patterns);
//   - alternatives separated by `|`, tried in order at each position;
//   - in each, a sequence of `\b` and atoms, each atom optionally followed
//     by a greedy `*`, `+`, `?`, `{m}`, `{m,}`, `{,n}` or `{m,n}` (n <= 1000);
//   - an atom: a literal character, `.` (anything but a newline), `\w \W
//     \d \D \s \S`, an escaped punctuation character, `\t \n \r \f \v`, or
//     a set `[...]` / `[^...]` of those (but `.`) and ranges `a-z`.
// Refused: groups, anchors, lazy or possessive quantifiers, other escapes
// and flags, and any alternative that can match the empty string (re's
// rules for empty matches don't arise then). Each match is found by
// backtracking in re's order, with the states that failed remembered, so the
// time stays polynomial in the text's length whatever the pattern.
class TokenPattern {
 public:
  // Throws std::runtime_error saying what the runtime doesn't run.
  explicit TokenPattern(std::string_view pattern);
  std::vector<std::u32string> findall(std::u32string_view s, int unicode) const;

  // Limits, so a pattern from a file stays small.
  static constexpr size_t kMaxLength = 512;  // code points
  static constexpr size_t kMaxItems = 32;    // `\b`s and atoms, over all alternatives
  static constexpr size_t kMaxCount = 1000;  // a counted repeat's bounds

  struct Item {
    bool boundary = false;  // `\b`; otherwise a set of characters
    bool any = false;       // `.`
    bool negate = false;
    unsigned categories = 0;  // \w \W \d \D \s \S, a bit each (Text.cpp)
    std::vector<std::pair<char32_t, char32_t>> ranges;
    size_t min = 1, max = 1;
  };

 private:
  std::vector<Item> items_;
  std::vector<std::pair<size_t, size_t>> alternatives_;  // [begin, end) in items_
};

// What Python's re matches with \d.
bool isDigit(char32_t c, int unicode);

// What Python's re matches with \s; also str.isspace() and what str.split()
// splits at.
bool isSpace(char32_t c, int unicode);

// scikit-learn's strip_accents, after lowercasing (0.22): "unicode"
// (strip_accents_unicode) keeps the characters of NFKD that aren't combining,
// "ascii" (strip_accents_ascii) its ASCII ones.
enum class Accents { Keep, Unicode, Ascii };
std::u32string stripAccents(std::u32string_view s, Accents mode, int unicode);

// scikit-learn's character analyzers, on text already preprocessed (lowered):
// first each run of two or more whitespace characters becomes one space (a
// lone one stays as it is), as `_white_spaces.sub(" ", text)` does.
// `charNgrams` is `_char_ngrams`: every n-gram of n code points for n in
// [minN, maxN], shortest first, each n left to right. `charWbNgrams` is
// `_char_wb_ngrams`: per word of `str.split()`, padded with a space on each
// side, its n-grams for each n in turn; a padded word shorter than n gives
// itself once and ends that word's n-grams.
std::vector<std::u32string> charNgrams(std::u32string_view s, size_t minN, size_t maxN, int unicode);
std::vector<std::u32string> charWbNgrams(std::u32string_view s, size_t minN, size_t maxN, int unicode);

}  // namespace text
}  // namespace learnkit
