// Core file: C++17.
#include "Text.h"

#include <algorithm>
#include <cstdint>
#include <iterator>
#include <stdexcept>
#include <string>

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

bool isDigit(char32_t c, int u) {
  return inRanges(unicode::kDigit, c, u);
}

namespace {

constexpr unsigned kCatWord = 1, kCatNotWord = 2, kCatDigit = 4, kCatNotDigit = 8, kCatSpace = 16, kCatNotSpace = 32;
constexpr size_t kNone = static_cast<size_t>(-1);

[[noreturn]] void refuse(const std::string& why) { throw std::runtime_error(why); }

std::string shown(char32_t c) { return encodeUtf8(std::u32string(1, c)); }

// Reads a token pattern (TokenPattern in Text.h). Anything outside the
// subset is refused, including what Python reads in a way that is easy to
// get wrong (a `]` or `{` as a literal, `--` in a set).
class PatternParser {
 public:
  explicit PatternParser(std::u32string p) : p_(std::move(p)) {}

  void parse(std::vector<TokenPattern::Item>& items, std::vector<std::pair<size_t, size_t>>& alternatives) {
    if (p_.compare(0, 4, U"(?u)") == 0) i_ = 4;
    size_t begin = items.size();
    size_t least = 0;  // the shortest match of the alternative so far
    const auto close = [&] {
      if (least == 0) refuse("an alternative can match an empty string");
      alternatives.emplace_back(begin, items.size());
      begin = items.size();
      least = 0;
    };
    while (i_ < p_.size()) {
      const char32_t c = p_[i_++];
      if (c == U'|') {
        close();
        continue;
      }
      TokenPattern::Item item;
      if (c == U'\\' && i_ < p_.size() && p_[i_] == U'b') {
        ++i_;
        item.boundary = true;
        item.min = item.max = 0;
        if (i_ < p_.size() && isQuantifier(p_[i_])) refuse("\\b can't be repeated");
      } else {
        atom(c, item);
        quantifier(item);
        least += item.min;
      }
      items.push_back(std::move(item));
      if (items.size() > TokenPattern::kMaxItems) {
        refuse("it has more than " + std::to_string(TokenPattern::kMaxItems) + " parts");
      }
    }
    close();
  }

 private:
  static bool isQuantifier(char32_t c) { return c == U'*' || c == U'+' || c == U'?' || c == U'{'; }

  // An escape after `\`: a category (into `categories`) or a literal.
  // Returns true for a literal, written to `literal`.
  bool escape(bool inSet, unsigned& categories, char32_t& literal) {
    if (i_ >= p_.size()) refuse("it ends with a backslash");
    const char32_t e = p_[i_++];
    switch (e) {
      case U'w': categories |= kCatWord; return false;
      case U'W': categories |= kCatNotWord; return false;
      case U'd': categories |= kCatDigit; return false;
      case U'D': categories |= kCatNotDigit; return false;
      case U's': categories |= kCatSpace; return false;
      case U'S': categories |= kCatNotSpace; return false;
      case U't': literal = U'\t'; return true;
      case U'n': literal = U'\n'; return true;
      case U'r': literal = U'\r'; return true;
      case U'f': literal = U'\f'; return true;
      case U'v': literal = U'\v'; return true;
      default: break;
    }
    const bool asciiPunct = e > 0x20 && e < 0x7F && !(e >= U'0' && e <= U'9') && !(e >= U'a' && e <= U'z') &&
                            !(e >= U'A' && e <= U'Z');
    if (!asciiPunct && e != U' ') {
      refuse("the escape \\" + shown(e) + (inSet ? " in a set" : "") + " isn't supported");
    }
    literal = e;
    return true;
  }

  void atom(char32_t c, TokenPattern::Item& item) {
    switch (c) {
      case U'.': item.any = true; return;
      case U'[': set(item); return;
      case U'\\': {
        char32_t literal = 0;
        if (escape(false, item.categories, literal)) item.ranges.emplace_back(literal, literal);
        return;
      }
      case U'(': refuse("groups and inline flags aren't supported (only a leading (?u))");
      case U'^':
      case U'$': refuse("anchors (^, $) aren't supported");
      case U'*':
      case U'+':
      case U'?':
      case U'{': refuse("a repeat (" + shown(c) + ") must follow something to repeat");
      case U')':
      case U'}':
      case U']': refuse("a lone " + shown(c) + " must be escaped");
      default: item.ranges.emplace_back(c, c); return;
    }
  }

  // A set, after its `[`.
  void set(TokenPattern::Item& item) {
    if (i_ < p_.size() && p_[i_] == U'^') {
      item.negate = true;
      ++i_;
    }
    if (i_ < p_.size() && p_[i_] == U']') refuse("a set can't start with ]; escape it");
    bool first = true;
    for (;;) {
      if (i_ >= p_.size()) refuse("a set has no closing ]");
      char32_t c = p_[i_++];
      if (c == U']') break;
      if (c == U'[') refuse("a [ inside a set must be escaped");
      if ((c == U'-' || c == U'&' || c == U'~' || c == U'|') && i_ < p_.size() && p_[i_] == c) {
        refuse("a set can't hold " + shown(c) + shown(c));
      }
      const bool lastBeforeClose = i_ < p_.size() && p_[i_] == U']';
      if (c == U'-' && !first && !lastBeforeClose) refuse("a - inside a set must be first, last or a range");
      first = false;
      char32_t low = c;
      if (c == U'\\') {
        unsigned categories = 0;
        if (i_ < p_.size() && p_[i_] == U'b') refuse("\\b in a set isn't supported");
        if (!escape(true, categories, low)) {
          item.categories |= categories;
          if (i_ + 1 < p_.size() && p_[i_] == U'-' && p_[i_ + 1] != U']') refuse("a range can't start at a class");
          continue;
        }
      }
      if (i_ + 1 < p_.size() && p_[i_] == U'-' && p_[i_ + 1] != U']') {
        i_ += 1;
        char32_t high = p_[i_++];
        if (high == U'[') refuse("a [ inside a set must be escaped");
        if (high == U'-') refuse("a set can't hold --");  // a future Python may read it as set difference
        if (high == U'\\') {
          unsigned categories = 0;
          if (i_ < p_.size() && p_[i_] == U'b') refuse("\\b in a set isn't supported");
          if (!escape(true, categories, high)) refuse("a range can't end at a class");
        }
        if (high < low) refuse("the range " + shown(low) + "-" + shown(high) + " is backwards");
        if (i_ + 1 < p_.size() && p_[i_] == U'-' && p_[i_ + 1] != U']') refuse("a - after a range must be escaped");
        item.ranges.emplace_back(low, high);
      } else {
        item.ranges.emplace_back(low, low);
      }
    }
  }

  size_t number() {
    size_t n = 0;
    size_t digits = 0;
    while (i_ < p_.size() && p_[i_] >= U'0' && p_[i_] <= U'9') {
      n = n * 10 + (p_[i_++] - U'0');
      if (++digits > 4 || n > TokenPattern::kMaxCount) {
        refuse("a repeat count is over " + std::to_string(TokenPattern::kMaxCount));
      }
    }
    return digits ? n : kNone;
  }

  void quantifier(TokenPattern::Item& item) {
    if (i_ >= p_.size()) return;
    const char32_t q = p_[i_];
    if (q == U'*') {
      item.min = 0, item.max = kNone;
    } else if (q == U'+') {
      item.min = 1, item.max = kNone;
    } else if (q == U'?') {
      item.min = 0, item.max = 1;
    } else if (q == U'{') {
      ++i_;
      const size_t low = number();
      size_t high = low;
      if (i_ < p_.size() && p_[i_] == U',') {
        ++i_;
        high = number();
        if (low == kNone && high == kNone) refuse("a repeat needs a bound: {m,}, {,n} or {m,n}");
      } else if (low == kNone) {
        refuse("a { must be escaped unless it starts a repeat");
      }
      if (i_ >= p_.size() || p_[i_] != U'}') refuse("a { must be escaped unless it starts a repeat");
      item.min = low == kNone ? 0 : low;
      item.max = high;
      if (high != kNone && high < item.min) refuse("a repeat's bounds are backwards");
    } else {
      return;
    }
    ++i_;
    if (i_ < p_.size() && isQuantifier(p_[i_])) refuse("lazy, possessive or repeated repeats aren't supported");
  }

  std::u32string p_;
  size_t i_ = 0;
};

bool inSet(const TokenPattern::Item& it, char32_t c, int u) {
  if (it.any) return c != U'\n';
  bool m = false;
  for (const auto& r : it.ranges) {
    if (c >= r.first && c <= r.second) {
      m = true;
      break;
    }
  }
  if (!m && it.categories) {
    const unsigned k = it.categories;
    if (k & (kCatWord | kCatNotWord)) {
      const bool w = isWord(c, u);
      m = ((k & kCatWord) && w) || ((k & kCatNotWord) && !w);
    }
    if (!m && (k & (kCatDigit | kCatNotDigit))) {
      const bool d = isDigit(c, u);
      m = ((k & kCatDigit) && d) || ((k & kCatNotDigit) && !d);
    }
    if (!m && (k & (kCatSpace | kCatNotSpace))) {
      const bool sp = isSpace(c, u);
      m = ((k & kCatSpace) && sp) || ((k & kCatNotSpace) && !sp);
    }
  }
  return it.negate ? !m : m;
}

// re's backtracking for one text: the end of the first match of items
// [k, end) from p, trying the longest repeat first, or kNone. A state that
// failed fails again (a match depends on nothing but k and p), so it is
// remembered and each fails once.
struct Matcher {
  const std::vector<TokenPattern::Item>& items;
  std::u32string_view s;
  int u;
  std::vector<char> word;
  std::vector<bool> failed;

  bool boundary(size_t p) const {
    const bool before = p > 0 && word[p - 1];
    const bool after = p < s.size() && word[p];
    return before != after;
  }

  size_t run(size_t k, size_t end, size_t p) {
    if (k == end) return p;
    const size_t key = k * (s.size() + 1) + p;
    if (failed[key]) return kNone;
    const TokenPattern::Item& it = items[k];
    size_t r = kNone;
    if (it.boundary) {
      if (boundary(p)) r = run(k + 1, end, p);
    } else {
      size_t count = 0;
      while (count < it.max && p + count < s.size() && inSet(it, s[p + count], u)) ++count;
      if (count >= it.min) {
        for (size_t j = count + 1; j-- > it.min;) {
          r = run(k + 1, end, p + j);
          if (r != kNone) break;
        }
      }
    }
    if (r == kNone) failed[key] = true;
    return r;
  }
};

}  // namespace

TokenPattern::TokenPattern(std::string_view pattern) {
  std::u32string p = decodeUtf8(pattern);
  if (p.size() > kMaxLength) refuse("it is longer than " + std::to_string(kMaxLength) + " characters");
  PatternParser(std::move(p)).parse(items_, alternatives_);
}

std::vector<std::u32string> TokenPattern::findall(std::u32string_view s, int u) const {
  Matcher m{items_, s, u, std::vector<char>(s.size()), std::vector<bool>(items_.size() * (s.size() + 1))};
  for (size_t i = 0; i < s.size(); ++i) m.word[i] = isWord(s[i], u);
  std::vector<std::u32string> out;
  size_t p = 0;
  while (p < s.size()) {
    size_t e = kNone;
    for (const auto& [begin, end] : alternatives_) {
      e = m.run(begin, end, p);
      if (e != kNone) break;
    }
    if (e == kNone) {
      ++p;
      continue;
    }
    out.emplace_back(s.substr(p, e - p));  // every alternative takes a character at least
    p = e;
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
