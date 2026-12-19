// Core file: C++17.
#include "Text.h"

#include <algorithm>
#include <cstdint>
#include <iterator>

#include "UnicodeTables.h"

namespace learnkit {
namespace text {

namespace {

// Whether c is in a range that holds for version index u. A range is
// {first, last, since, until}: it holds for since <= u < until.
template <size_t N>
bool inRanges(const uint32_t (&ranges)[N][4], char32_t c, int u) {
  // The first range whose end is >= c.
  const auto* it = std::lower_bound(std::begin(ranges), std::end(ranges), c,
                                    [](const uint32_t (&r)[4], char32_t v) { return r[1] < v; });
  if (it == std::end(ranges) || (*it)[0] > c) return false;
  const auto v = static_cast<uint32_t>(u);
  return (*it)[2] <= v && v < (*it)[3];
}

bool caseIgnorable(char32_t c, int u) {
  return inRanges(unicode::kCaseIgnorable, c, u);
}
bool cased(char32_t c, int u) {
  return inRanges(unicode::kCased, c, u);
}

constexpr char32_t kCapitalSigma = 0x3A3;
constexpr char32_t kSmallSigma = 0x3C3;
constexpr char32_t kFinalSigma = 0x3C2;

// CPython's handle_capital_sigma: final when the nearest character before
// that isn't case-ignorable is cased, and the nearest after isn't (or there
// is none).
bool finalSigma(std::u32string_view s, size_t i, int u) {
  size_t j = i;
  char32_t c = 0;
  bool found = false;
  while (j > 0) {
    c = s[--j];
    if (!caseIgnorable(c, u)) {
      found = true;
      break;
    }
  }
  if (!found || !cased(c, u)) return false;
  for (j = i + 1; j < s.size(); ++j) {
    if (!caseIgnorable(s[j], u)) return !cased(s[j], u);
  }
  return true;
}

}  // namespace

std::u32string decodeUtf8(std::string_view s) {
  std::u32string out;
  out.reserve(s.size());
  size_t i = 0;
  while (i < s.size()) {
    const auto b = static_cast<unsigned char>(s[i]);
    char32_t c;
    size_t n;
    if (b < 0x80) {
      c = b;
      n = 1;
    } else if (b >= 0xC2 && b <= 0xDF) {
      c = b & 0x1F;
      n = 2;
    } else if (b >= 0xE0 && b <= 0xEF) {
      c = b & 0x0F;
      n = 3;
    } else if (b >= 0xF0 && b <= 0xF4) {
      c = b & 0x07;
      n = 4;
    } else {
      out.push_back(0xFFFD);
      ++i;
      continue;
    }
    bool ok = i + n <= s.size();
    for (size_t k = 1; ok && k < n; ++k) {
      const auto cb = static_cast<unsigned char>(s[i + k]);
      ok = (cb & 0xC0) == 0x80;
      c = (c << 6) | (cb & 0x3F);
    }
    // Overlong forms, surrogates and values past U+10FFFF are invalid.
    if (ok && ((n == 3 && c < 0x800) || (n == 4 && (c < 0x10000 || c > 0x10FFFF)) || (c >= 0xD800 && c <= 0xDFFF))) {
      ok = false;
    }
    if (!ok) {
      out.push_back(0xFFFD);
      ++i;
      continue;
    }
    out.push_back(c);
    i += n;
  }
  return out;
}

std::string encodeUtf8(std::u32string_view s) {
  std::string out;
  out.reserve(s.size());
  for (char32_t c : s) {
    if (c < 0x80) {
      out += static_cast<char>(c);
    } else if (c < 0x800) {
      out += static_cast<char>(0xC0 | (c >> 6));
      out += static_cast<char>(0x80 | (c & 0x3F));
    } else if (c < 0x10000) {
      out += static_cast<char>(0xE0 | (c >> 12));
      out += static_cast<char>(0x80 | ((c >> 6) & 0x3F));
      out += static_cast<char>(0x80 | (c & 0x3F));
    } else {
      out += static_cast<char>(0xF0 | (c >> 18));
      out += static_cast<char>(0x80 | ((c >> 12) & 0x3F));
      out += static_cast<char>(0x80 | ((c >> 6) & 0x3F));
      out += static_cast<char>(0x80 | (c & 0x3F));
    }
  }
  return out;
}

int unicodeIndex(std::string_view version) {
  for (size_t i = 0; i < std::size(unicode::kVersions); ++i) {
    if (version == unicode::kVersions[i]) return static_cast<int>(i);
  }
  return -1;
}

std::vector<std::string> unicodeVersions() {
  return std::vector<std::string>(std::begin(unicode::kVersions), std::end(unicode::kVersions));
}

bool isWord(char32_t c, int u) {
  return inRanges(unicode::kWord, c, u);
}

std::u32string lower(std::u32string_view s, int u) {
  std::u32string out;
  out.reserve(s.size());
  for (size_t i = 0; i < s.size(); ++i) {
    const char32_t c = s[i];
    if (c == kCapitalSigma) {
      out.push_back(finalSigma(s, i, u) ? kFinalSigma : kSmallSigma);
      continue;
    }
    if (c < 0x80) {  // the common case: ASCII
      out.push_back(c >= 'A' && c <= 'Z' ? c + 32 : c);
      continue;
    }
    const auto* it = std::lower_bound(std::begin(unicode::kLower), std::end(unicode::kLower), c,
                                      [](const uint32_t (&e)[4], char32_t v) { return e[0] < v; });
    // Mappings are only ever added (the generator checks): e[3] is the
    // version index that added this one.
    if (it == std::end(unicode::kLower) || (*it)[0] != c || (*it)[3] > static_cast<uint32_t>(u)) {
      out.push_back(c);
      continue;
    }
    out.push_back((*it)[1]);
    if ((*it)[2]) out.push_back((*it)[2]);
  }
  return out;
}

std::u32string stripAccents(std::u32string_view s, Accents mode, int u) {
  if (mode == Accents::Keep) return std::u32string(s);
  std::u32string out;
  out.reserve(s.size());
  const auto keep = [&](char32_t c) {
    if (mode == Accents::Ascii ? c < 0x80 : !inRanges(unicode::kCombining, c, u)) out.push_back(c);
  };
  for (char32_t c : s) {
    // Hangul syllables decompose to their jamo, none of them combining or ASCII.
    if (c >= 0xAC00 && c <= 0xD7A3) {
      const char32_t index = c - 0xAC00;
      keep(0x1100 + index / 588);
      keep(0x1161 + (index % 588) / 28);
      if (index % 28) keep(0x11A7 + index % 28);
      continue;
    }
    const auto* end = std::end(unicode::kStrip);
    const auto* e = std::lower_bound(std::begin(unicode::kStrip), end, c,
                                     [](const unicode::StripEntry& x, char32_t cp) { return x.cp < cp; });
    if (e != end && e->cp == c && u >= e->since) {
      for (size_t k = 0; k < e->length; ++k) keep(static_cast<char32_t>(unicode::kStripData[e->offset + k]));
    } else {
      keep(c);
    }
  }
  return out;
}

bool isSpace(char32_t c, int u) {
  return inRanges(unicode::kSpace, c, u);
}

namespace {

// re.compile(r"\s\s+").sub(" ", s).
std::u32string collapseSpaces(std::u32string_view s, int u) {
  std::u32string out;
  out.reserve(s.size());
  size_t i = 0;
  while (i < s.size()) {
    if (!isSpace(s[i], u)) {
      out.push_back(s[i++]);
      continue;
    }
    size_t j = i;
    while (j < s.size() && isSpace(s[j], u)) ++j;
    out.push_back(j - i >= 2 ? U' ' : s[i]);
    i = j;
  }
  return out;
}

}  // namespace

std::vector<std::u32string> charNgrams(std::u32string_view s, size_t minN, size_t maxN, int u) {
  const std::u32string t = collapseSpaces(s, u);
  std::vector<std::u32string> out;
  size_t n = minN;
  if (n == 1) {
    for (char32_t c : t) out.emplace_back(1, c);
    n = 2;
  }
  for (; n <= maxN && n <= t.size(); ++n) {
    for (size_t i = 0; i + n <= t.size(); ++i) out.emplace_back(t.substr(i, n));
  }
  return out;
}

std::vector<std::u32string> charWbNgrams(std::u32string_view s, size_t minN, size_t maxN, int u) {
  const std::u32string t = collapseSpaces(s, u);
  std::vector<std::u32string> out;
  size_t i = 0;
  while (i < t.size()) {
    if (isSpace(t[i], u)) {
      ++i;
      continue;
    }
    const size_t start = i;
    while (i < t.size() && !isSpace(t[i], u)) ++i;
    const std::u32string w = U" " + t.substr(start, i - start) + U" ";
    for (size_t n = minN; n <= maxN; ++n) {
      size_t offset = 0;
      out.emplace_back(w.substr(offset, n));
      while (offset + n < w.size()) {
        ++offset;
        out.emplace_back(w.substr(offset, n));
      }
      if (offset == 0) break;  // a short word (shorter than n) counts once
    }
  }
  return out;
}

std::vector<std::u32string> words(std::u32string_view s, size_t minLength, int u) {
  std::vector<std::u32string> out;
  size_t i = 0;
  while (i < s.size()) {
    if (!isWord(s[i], u)) {
      ++i;
      continue;
    }
    const size_t start = i;
    while (i < s.size() && isWord(s[i], u)) ++i;
    if (i - start >= minLength) out.emplace_back(s.substr(start, i - start));
  }
  return out;
}

}  // namespace text
}  // namespace learnkit
