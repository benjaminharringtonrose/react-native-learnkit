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

}  // namespace text
}  // namespace learnkit
