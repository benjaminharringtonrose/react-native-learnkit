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

// A set of characters: `.`, a literal, a class or [...].
struct CharSet {
  bool any = false;  // `.`
  bool negate = false;
  unsigned categories = 0;  // \w \W \d \D \s \S, a bit each
  std::vector<std::pair<char32_t, char32_t>> ranges;
};

enum class Anchor { Boundary, NotBoundary, Start, End, EndOfText };

// The pattern as a tree.
struct Node {
  enum class Kind { Set, Seq, Alt, Group, Assert, Look } kind = Kind::Seq;
  CharSet set;                  // Set
  std::vector<Node> children;   // Seq, Alt; a Group's or Look's body is children[0]
  bool capture = false;         // Group: a capturing group
  Anchor anchor = Anchor::Boundary;
  bool behind = false, negate = false;  // Look
  size_t min = 1, max = 1;      // Set and Group: the repeat
  bool greedy = true;
};

// The shortest text a node matches.
size_t least(const Node& n) {
  switch (n.kind) {
    case Node::Kind::Set: return n.min;
    case Node::Kind::Seq: {
      size_t s = 0;
      for (const Node& c : n.children) s += least(c);
      return s;
    }
    case Node::Kind::Alt: {
      size_t best = kNone;
      for (const Node& c : n.children) best = std::min(best, least(c));
      return best;
    }
    case Node::Kind::Group: return least(n.children[0]) * n.min;
    default: return 0;
  }
}

// A node's width when every match of it has the same length, else kNone
// (Python's lookbehind takes only those).
size_t fixedWidth(const Node& n) {
  switch (n.kind) {
    case Node::Kind::Set: return n.min == n.max ? n.min : kNone;
    case Node::Kind::Seq: {
      size_t s = 0;
      for (const Node& c : n.children) {
        const size_t w = fixedWidth(c);
        if (w == kNone) return kNone;
        s += w;
      }
      return s;
    }
    case Node::Kind::Alt: {
      size_t w = kNone;
      for (size_t i = 0; i < n.children.size(); ++i) {
        const size_t c = fixedWidth(n.children[i]);
        if (c == kNone || (i > 0 && c != w)) return kNone;
        w = c;
      }
      return w;
    }
    case Node::Kind::Group: {
      if (n.min != n.max) return kNone;
      const size_t w = fixedWidth(n.children[0]);
      return w == kNone ? kNone : w * n.min;
    }
    default: return 0;
  }
}

// The parts a node holds once its repeated groups are written out.
size_t expanded(const Node& n) {
  switch (n.kind) {
    case Node::Kind::Seq:
    case Node::Kind::Alt: {
      size_t s = 0;
      for (const Node& c : n.children) s += expanded(c);
      return s;
    }
    case Node::Kind::Group: return expanded(n.children[0]) * (n.max == kNone ? n.min + 1 : n.max);
    case Node::Kind::Look: return expanded(n.children[0]);
    default: return 1;
  }
}

// Reads a token pattern (TokenPattern in Text.h). Anything outside the
// subset is refused, including what Python reads in a way that is easy to
// get wrong (a `]` or `{` as a literal, `--` in a set). The exporter's
// token_pattern_problem() repeats these rules.
class PatternParser {
 public:
  explicit PatternParser(std::u32string p) : p_(std::move(p)) {}

  Node parse() {
    if (p_.compare(0, 4, U"(?u)") == 0) i_ = 4;
    Node top = alternation(false);
    if (i_ < p_.size()) refuse("a lone ) must be escaped");
    for (const Node& alt : top.children) {
      if (least(alt) == 0) refuse("an alternative can match an empty string");
    }
    if (expanded(top) > TokenPattern::kMaxExpanded) {
      refuse("its repeated groups make more than " + std::to_string(TokenPattern::kMaxExpanded) + " parts");
    }
    return top;
  }

  size_t captures() const { return captures_; }

 private:
  static bool isQuantifier(char32_t c) { return c == U'*' || c == U'+' || c == U'?' || c == U'{'; }

  // Alternatives up to a `)` (inGroup) or the end: always an Alt of Seqs.
  Node alternation(bool inGroup) {
    Node alt;
    alt.kind = Node::Kind::Alt;
    Node seq;
    while (i_ < p_.size()) {
      const char32_t c = p_[i_];
      if (c == U')') {
        if (!inGroup) refuse("a lone ) must be escaped");
        break;
      }
      ++i_;
      if (c == U'|') {
        alt.children.push_back(std::move(seq));
        seq = Node();
        continue;
      }
      seq.children.push_back(term(c));
    }
    alt.children.push_back(std::move(seq));
    return alt;
  }

  void count() {
    if (++parts_ > TokenPattern::kMaxItems) {
      refuse("it has more than " + std::to_string(TokenPattern::kMaxItems) + " parts");
    }
  }

  Node assertion(Anchor a, const char* name) {
    count();
    Node n;
    n.kind = Node::Kind::Assert;
    n.anchor = a;
    if (i_ < p_.size() && isQuantifier(p_[i_])) refuse(std::string(name) + " can't be repeated");
    return n;
  }

  Node term(char32_t c) {
    if (c == U'\\' && i_ < p_.size()) {
      switch (p_[i_]) {
        case U'b': ++i_; return assertion(Anchor::Boundary, "\\b");
        case U'B': ++i_; return assertion(Anchor::NotBoundary, "\\B");
        case U'A': ++i_; return assertion(Anchor::Start, "\\A");
        case U'Z': ++i_; return assertion(Anchor::EndOfText, "\\Z");
        default: break;
      }
    }
    if (c == U'^') return assertion(Anchor::Start, "^");
    if (c == U'$') return assertion(Anchor::End, "$");
    if (c == U'(') return group();
    Node n;
    n.kind = Node::Kind::Set;
    count();
    atom(c, n.set);
    quantifier(n);
    return n;
  }

  // A group, after its `(`.
  Node group() {
    Node n;
    bool look = false;
    if (i_ < p_.size() && p_[i_] == U'?') {
      ++i_;
      const char32_t k = i_ < p_.size() ? p_[i_] : 0;
      if (k == U':') {
        ++i_;
      } else if (k == U'=' || k == U'!') {
        ++i_;
        look = true;
        n.negate = k == U'!';
      } else if (k == U'<' && i_ + 1 < p_.size() && (p_[i_ + 1] == U'=' || p_[i_ + 1] == U'!')) {
        look = true;
        n.behind = true;
        n.negate = p_[i_ + 1] == U'!';
        i_ += 2;
      } else if (k == U'P' && i_ + 1 < p_.size() && p_[i_ + 1] == U'<') {
        i_ += 2;
        const size_t start = i_;
        while (i_ < p_.size() && p_[i_] != U'>') {
          const char32_t ch = p_[i_];
          const bool ok = ch == U'_' || (ch >= U'a' && ch <= U'z') || (ch >= U'A' && ch <= U'Z') ||
                          (i_ > start && ch >= U'0' && ch <= U'9');
          if (!ok) refuse("a group name must be ASCII letters, digits and _, not starting with a digit");
          ++i_;
        }
        if (i_ >= p_.size() || i_ == start) refuse("a named group needs a name and a >");
        ++i_;
        n.capture = true;
      } else {
        refuse("inline flags, backreferences, comments, atomic and conditional groups aren't supported "
               "(only (?:...), (?P<name>...), lookarounds and a leading (?u))");
      }
    } else {
      n.capture = true;
    }
    if (n.capture) {
      if (looks_ > 0) refuse("a capturing group inside a lookaround isn't supported");
      if (++captures_ > 1) refuse("it has more than one capturing group, which scikit-learn refuses");
    }
    if (look) ++looks_;
    n.children.push_back(alternation(true));
    if (look) --looks_;
    if (i_ >= p_.size()) refuse("a group has no closing )");
    ++i_;
    if (look) {
      n.kind = Node::Kind::Look;
      if (i_ < p_.size() && isQuantifier(p_[i_])) refuse("a lookaround can't be repeated");
      if (n.behind && fixedWidth(n.children[0]) == kNone) {
        refuse("a lookbehind must match a fixed number of characters (as Python requires)");
      }
      return n;
    }
    n.kind = Node::Kind::Group;
    if (i_ < p_.size() && isQuantifier(p_[i_]) && least(n.children[0]) == 0) {
      refuse("a repeated group can match an empty string");
    }
    quantifier(n);
    return n;
  }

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

  void atom(char32_t c, CharSet& set) {
    switch (c) {
      case U'.': set.any = true; return;
      case U'[': charset(set); return;
      case U'\\': {
        char32_t literal = 0;
        if (escape(false, set.categories, literal)) set.ranges.emplace_back(literal, literal);
        return;
      }
      case U'*':
      case U'+':
      case U'?':
      case U'{': refuse("a repeat (" + shown(c) + ") must follow something to repeat");
      case U'}':
      case U']': refuse("a lone " + shown(c) + " must be escaped");
      default: set.ranges.emplace_back(c, c); return;
    }
  }

  // A set, after its `[`.
  void charset(CharSet& item) {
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

  // A repeat after a set or a group, greedy or (0.22) lazy (a `?` after it).
  void quantifier(Node& n) {
    if (i_ >= p_.size()) return;
    const char32_t q = p_[i_];
    if (q == U'*') {
      n.min = 0, n.max = kNone;
    } else if (q == U'+') {
      n.min = 1, n.max = kNone;
    } else if (q == U'?') {
      n.min = 0, n.max = 1;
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
      n.min = low == kNone ? 0 : low;
      n.max = high;
      if (high != kNone && high < n.min) refuse("a repeat's bounds are backwards");
    } else {
      return;
    }
    ++i_;
    if (i_ < p_.size() && p_[i_] == U'?') {
      n.greedy = false;
      ++i_;
    }
    if (i_ < p_.size() && isQuantifier(p_[i_])) refuse("possessive or repeated repeats aren't supported");
    if (i_ < p_.size() && p_[i_] == U'+' && !n.greedy) refuse("possessive or repeated repeats aren't supported");
  }

  std::u32string p_;
  size_t i_ = 0;
  size_t parts_ = 0;
  size_t captures_ = 0;
  size_t looks_ = 0;
};

bool inSet(const CharSet& it, char32_t c, int u) {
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

// A compiled pattern: a program per lookaround (the main one first).
enum class Op { Set, Split, Jmp, Save, Assert, Look, Match };
struct Inst {
  Op op = Op::Match;
  size_t a = 0, b = 0;  // Set: the set; Split: the preferred and the other pc; Jmp: a; Save: slot; Look: program, width
  size_t min = 1, max = 1;  // Set
  bool greedy = true;       // Set
  Anchor anchor = Anchor::Boundary;
  bool behind = false, negate = false;  // Look
};

struct Program {
  std::vector<Inst> code;
};

class Compiler {
 public:
  Compiler(std::vector<CharSet>& sets, std::vector<Program>& programs) : sets_(sets), programs_(programs) {}

  size_t program(const Node& n) {
    const size_t index = programs_.size();
    programs_.emplace_back();
    std::vector<Inst> code;
    emit(n, code);
    Inst match;
    match.op = Op::Match;
    code.push_back(match);
    programs_[index].code = std::move(code);
    return index;
  }

 private:
  void emit(const Node& n, std::vector<Inst>& code) {
    switch (n.kind) {
      case Node::Kind::Set: {
        Inst i;
        i.op = Op::Set;
        i.a = sets_.size();
        sets_.push_back(n.set);
        i.min = n.min, i.max = n.max, i.greedy = n.greedy;
        code.push_back(i);
        return;
      }
      case Node::Kind::Seq:
        for (const Node& c : n.children) emit(c, code);
        return;
      case Node::Kind::Alt: {
        // Split(first, next) ... first; Jmp end ... in order, re's.
        std::vector<size_t> jumps;
        for (size_t k = 0; k < n.children.size(); ++k) {
          size_t split = kNone;
          if (k + 1 < n.children.size()) {
            split = code.size();
            code.push_back(Inst{Op::Split});
          }
          if (split != kNone) code[split].a = code.size();
          emit(n.children[k], code);
          if (split != kNone) {
            jumps.push_back(code.size());
            code.push_back(Inst{Op::Jmp});
            code[split].b = code.size();
          }
        }
        for (size_t j : jumps) code[j].a = code.size();
        return;
      }
      case Node::Kind::Group: {
        const Node& body = n.children[0];
        for (size_t k = 0; k < n.min; ++k) once(n, body, code);
        if (n.max == kNone) {
          // L: Split(body, out); body; Jmp L (lazy: prefer out).
          const size_t loop = code.size();
          code.push_back(Inst{Op::Split});
          const size_t start = code.size();
          once(n, body, code);
          Inst jmp{Op::Jmp};
          jmp.a = loop;
          code.push_back(jmp);
          choose(code[loop], start, code.size(), n.greedy);
        } else {
          // Each optional copy: Split(copy, out); the outs all go past the last.
          std::vector<size_t> splits;
          for (size_t k = n.min; k < n.max; ++k) {
            splits.push_back(code.size());
            code.push_back(Inst{Op::Split});
            const size_t start = code.size();
            once(n, body, code);
            code[splits.back()].a = start;  // the copy; set properly below
          }
          for (size_t s : splits) choose(code[s], s + 1, code.size(), n.greedy);
        }
        return;
      }
      case Node::Kind::Assert: {
        Inst i{Op::Assert};
        i.anchor = n.anchor;
        code.push_back(i);
        return;
      }
      case Node::Kind::Look: {
        Inst i{Op::Look};
        i.behind = n.behind;
        i.negate = n.negate;
        i.b = n.behind ? fixedWidth(n.children[0]) : 0;
        const size_t at = code.size();
        code.push_back(i);
        code[at].a = program(n.children[0]);
        return;
      }
    }
  }

  // One copy of a group's body, with Saves for a capturing group.
  void once(const Node& group, const Node& body, std::vector<Inst>& code) {
    if (group.capture) {
      Inst s{Op::Save};
      s.a = 0;
      code.push_back(s);
    }
    emit(body, code);
    if (group.capture) {
      Inst s{Op::Save};
      s.a = 1;
      code.push_back(s);
    }
  }

  static void choose(Inst& split, size_t body, size_t out, bool greedy) {
    split.a = greedy ? body : out;
    split.b = greedy ? out : body;
  }

  std::vector<CharSet>& sets_;
  std::vector<Program>& programs_;
};

// re's backtracking for one text, on a program: the end of the first match
// from position p (each state's choices in re's order: the longest repeat
// first, or the shortest when lazy; an alternative's first branch first), or
// kNone. A state (pc, position) that failed fails again, whatever led to it
// (nothing depends on the path: no backreferences), so it is remembered and
// each fails once; the search uses its own stack, so a long text doesn't
// deepen the call stack.
struct Search {
  const std::vector<CharSet>& sets;
  const std::vector<Program>& programs;
  std::u32string_view s;
  int u;
  std::vector<char> word;
  // Per program: failed states, states on the stack; per lookaround, its
  // result at each position (-1 unknown).
  std::vector<std::vector<bool>> failed, onStack;
  std::vector<std::vector<signed char>> looked;

  struct Frame {
    size_t pc, p, next, count;
  };

  bool boundary(size_t p) const {
    const bool before = p > 0 && word[p - 1];
    const bool after = p < s.size() && word[p];
    return before != after;
  }

  bool holds(Anchor a, size_t p) const {
    switch (a) {
      case Anchor::Boundary: return boundary(p);
      case Anchor::NotBoundary: return !boundary(p);
      case Anchor::Start: return p == 0;
      case Anchor::End: return p == s.size() || (p + 1 == s.size() && s[p] == U'\n');
      case Anchor::EndOfText: return p == s.size();
    }
    return false;
  }

  bool look(const Inst& in, size_t p) {
    std::vector<signed char>& cache = looked[in.a];
    if (cache.empty()) cache.assign(s.size() + 1, -1);
    if (cache[p] < 0) {
      bool found;
      if (in.behind) {
        found = p >= in.b && run(in.a, p - in.b, nullptr) == p;  // every match has the width
      } else {
        found = run(in.a, p, nullptr) != kNone;
      }
      cache[p] = found ? 1 : 0;
    }
    return (cache[p] == 1) != in.negate;
  }

  // The match's end, or kNone; `capture` gets the capturing group's [start,
  // end) on the match's path (kNone when it took no part).
  size_t run(size_t prog, size_t start, std::pair<size_t, size_t>* capture) {
    const std::vector<Inst>& code = programs[prog].code;
    const size_t width = s.size() + 1;
    if (failed[prog].empty()) {
      failed[prog].assign(code.size() * width, false);
      onStack[prog].assign(code.size() * width, false);
    }
    std::vector<bool>& bad = failed[prog];
    std::vector<bool>& busy = onStack[prog];
    std::vector<Frame> stack;
    stack.push_back(Frame{0, start, 0, 0});
    while (!stack.empty()) {
      const size_t top = stack.size() - 1;
      const size_t pc = stack[top].pc, p = stack[top].p;
      const size_t key = pc * width + p;
      const Inst& in = code[pc];
      if (stack[top].next == 0) {
        if (bad[key] || busy[key]) {
          stack.pop_back();
          continue;
        }
        busy[key] = true;
        if (in.op == Op::Match) {
          if (capture) {
            *capture = {kNone, kNone};
            for (const Frame& f : stack) {
              if (code[f.pc].op != Op::Save) continue;
              if (code[f.pc].a == 0) capture->first = f.p;
              else capture->second = f.p;
            }
          }
          for (const Frame& f : stack) busy[f.pc * width + f.p] = false;
          return p;
        }
        if (in.op == Op::Set) {
          size_t c = 0;
          while (c < in.max && p + c < s.size() && inSet(sets[in.a], s[p + c], u)) ++c;
          stack[top].count = c;
        }
      }
      // The state's next choice, in order.
      const size_t k = stack[top].next++;
      size_t npc = kNone, np = p;
      switch (in.op) {
        case Op::Set: {
          const size_t c = stack[top].count;
          if (c >= in.min && k <= c - in.min) {
            npc = pc + 1;
            np = in.greedy ? p + c - k : p + in.min + k;
          }
          break;
        }
        case Op::Split:
          if (k < 2) npc = k == 0 ? in.a : in.b;
          break;
        case Op::Jmp:
          if (k == 0) npc = in.a;
          break;
        case Op::Save:
          if (k == 0) npc = pc + 1;
          break;
        case Op::Assert:
          if (k == 0 && holds(in.anchor, p)) npc = pc + 1;
          break;
        case Op::Look:
          if (k == 0 && look(in, p)) npc = pc + 1;
          break;
        case Op::Match:
          break;
      }
      if (npc != kNone) {
        stack.push_back(Frame{npc, np, 0, 0});
      } else {
        bad[key] = true;
        busy[key] = false;
        stack.pop_back();
      }
    }
    return kNone;
  }
};

}  // namespace

struct TokenPattern::Compiled {
  std::vector<CharSet> sets;
  std::vector<Program> programs;  // the main one first, then the lookarounds'
  bool capture = false;
};

TokenPattern::TokenPattern(std::string_view pattern) {
  std::u32string p = decodeUtf8(pattern);
  if (p.size() > kMaxLength) refuse("it is longer than " + std::to_string(kMaxLength) + " characters");
  PatternParser parser(std::move(p));
  const Node top = parser.parse();
  auto c = std::make_shared<Compiled>();
  c->capture = parser.captures() == 1;
  Compiler(c->sets, c->programs).program(top);
  compiled_ = std::move(c);
}

std::vector<std::u32string> TokenPattern::findall(std::u32string_view s, int u) const {
  const Compiled& c = *compiled_;
  Search m{c.sets, c.programs, s, u, std::vector<char>(s.size()), {}, {}, {}};
  m.failed.resize(c.programs.size());
  m.onStack.resize(c.programs.size());
  m.looked.resize(c.programs.size());
  for (size_t i = 0; i < s.size(); ++i) m.word[i] = isWord(s[i], u);
  std::vector<std::u32string> out;
  size_t p = 0;
  while (p < s.size()) {
    std::pair<size_t, size_t> group{kNone, kNone};
    const size_t e = m.run(0, p, &group);
    if (e == kNone) {
      ++p;
      continue;
    }
    if (!c.capture) {
      out.emplace_back(s.substr(p, e - p));  // every alternative takes a character at least
    } else if (group.first != kNone && group.second != kNone) {
      out.emplace_back(s.substr(group.first, group.second - group.first));  // re.findall's one group
    } else {
      out.emplace_back();  // the group took no part: ""
    }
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
