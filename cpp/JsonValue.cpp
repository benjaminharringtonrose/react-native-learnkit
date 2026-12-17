#include "JsonValue.h"

#include <clocale>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>

#include "Pow5Table.h"

namespace learnkit {

// ---------------------------------------------------------------------------
// Value
// ---------------------------------------------------------------------------

double Value::number() const {
  if (type_ == Type::Number || type_ == Type::Bool) return number_;
  throw std::runtime_error("JSON value is not a number");
}

const std::string& Value::string() const {
  if (type_ != Type::String) throw std::runtime_error("JSON value is not a string");
  return string_;
}

size_t Value::size() const {
  switch (type_) {
    case Type::Array:
      return array_.size();
    case Type::NumberArray:
      return numbers_.size();
    case Type::Object:
      return object_.size();
    default:
      throw std::runtime_error("JSON value is not an array");
  }
}

double Value::numberAt(size_t i) const {
  if (type_ == Type::NumberArray) return numbers_.at(i);
  if (type_ == Type::Array) return array_.at(i).number();
  throw std::runtime_error("JSON value is not an array");
}

const Value& Value::at(size_t i) const {
  if (type_ != Type::Array) throw std::runtime_error("JSON value is not an array of values");
  return array_.at(i);
}

std::vector<double> Value::numbers() const {
  if (type_ == Type::NumberArray) return numbers_;
  if (type_ == Type::Array) {
    std::vector<double> out;
    out.reserve(array_.size());
    for (const auto& v : array_) out.push_back(v.number());
    return out;
  }
  throw std::runtime_error("JSON value is not an array");
}

const Value* Value::find(std::string_view key) const {
  if (type_ != Type::Object) return nullptr;
  for (const auto& kv : object_) {
    if (kv.first == key) return &kv.second;
  }
  return nullptr;
}

const Value& Value::operator[](std::string_view key) const {
  const Value* v = find(key);
  if (!v) throw std::runtime_error("missing JSON key '" + std::string(key) + "'");
  return *v;
}

void Value::convertToGenericArray() {
  if (type_ != Type::NumberArray) return;
  array_.reserve(numbers_.size());
  for (double d : numbers_) array_.emplace_back(d);
  numbers_.clear();
  numbers_.shrink_to_fit();
  type_ = Type::Array;
}

namespace {

constexpr int kMaxDepth = 256;

// Adds a value to an array under construction, keeping the compact numeric
// representation for as long as possible.
void pushArrayElement(Value& arr, Value&& v) {
  if (arr.type() == Value::Type::NumberArray) {
    if (v.type() == Value::Type::Number) {
      arr.mutableNumbers().push_back(v.number());
      return;
    }
    arr.convertToGenericArray();
  }
  arr.mutableArray().push_back(std::move(v));
}

// ---------------------------------------------------------------------------
// JSON
// ---------------------------------------------------------------------------

class JsonParser {
 public:
  JsonParser(const char* data, size_t size) : p_(data), end_(data + size) {
    // strtod reads the decimal point of the C locale; if the app has set
    // another one (e.g. ','), it is swapped in so "0.5" still reads as 0.5.
    const char* point = std::localeconv()->decimal_point;
    if (point && point[0] != '.' && point[0] != '\0' && point[1] == '\0') decimalPoint_ = point[0];
  }

  Value parseDocument() {
    // Skip UTF-8 BOM.
    if (end_ - p_ >= 3 && static_cast<uint8_t>(p_[0]) == 0xEF && static_cast<uint8_t>(p_[1]) == 0xBB &&
        static_cast<uint8_t>(p_[2]) == 0xBF) {
      p_ += 3;
    }
    Value v = parseValue(0);
    skipWs();
    if (p_ != end_) fail("trailing characters after JSON document");
    return v;
  }

 private:
  const char* p_;
  const char* end_;
  char decimalPoint_ = '.';

  [[noreturn]] void fail(const char* msg) { throw std::runtime_error(std::string("JSON parse error: ") + msg); }

  void skipWs() {
    while (p_ < end_ && (*p_ == ' ' || *p_ == '\n' || *p_ == '\r' || *p_ == '\t')) ++p_;
  }

  bool consumeLiteral(const char* lit) {
    size_t n = std::strlen(lit);
    if (static_cast<size_t>(end_ - p_) >= n && std::memcmp(p_, lit, n) == 0) {
      p_ += n;
      return true;
    }
    return false;
  }

  Value parseValue(int depth) {
    if (depth > kMaxDepth) fail("document nested too deeply");
    skipWs();
    if (p_ >= end_) fail("unexpected end of input");
    char c = *p_;
    switch (c) {
      case '{':
        return parseObject(depth);
      case '[':
        return parseArray(depth);
      case '"':
        return Value(parseString());
      case 't':
        if (consumeLiteral("true")) return Value(true);
        break;
      case 'f':
        if (consumeLiteral("false")) return Value(false);
        break;
      case 'n':
        if (consumeLiteral("null")) return Value();
        break;
      case 'N':
        if (consumeLiteral("NaN")) return Value(std::numeric_limits<double>::quiet_NaN());
        break;
      case 'I':
        if (consumeLiteral("Infinity")) return Value(std::numeric_limits<double>::infinity());
        break;
      default:
        if (c == '-' || (c >= '0' && c <= '9')) return Value(parseNumber());
    }
    fail("unexpected character");
  }

  double parseNumber() {
    if (consumeLiteral("-Infinity")) return -std::numeric_limits<double>::infinity();
    if (consumeLiteral("-NaN")) return std::numeric_limits<double>::quiet_NaN();
    // strtod needs a NUL-terminated buffer; copy the token (numbers are short).
    const char* start = p_;
    while (p_ < end_) {
      char c = *p_;
      if ((c >= '0' && c <= '9') || c == '-' || c == '+' || c == '.' || c == 'e' || c == 'E') {
        ++p_;
      } else {
        break;
      }
    }
    size_t len = static_cast<size_t>(p_ - start);
    if (len == 0 || len > 64) fail("invalid number");
    double fast;
    if (exactNumber(start, len, &fast)) return fast;
    char buf[65];
    std::memcpy(buf, start, len);
    buf[len] = '\0';
    if (decimalPoint_ != '.') {
      for (size_t i = 0; i < len; ++i) {
        if (buf[i] == '.') buf[i] = decimalPoint_;
      }
    }
    char* endp = nullptr;
    double d = std::strtod(buf, &endp);
    if (endp != buf + len) fail("invalid number");
    return d;
  }

  // Reads a number in strict JSON form with at most 19 significant digits,
  // giving the double strtod would, bit for bit; returns false to leave the
  // token to strtod. Android's strtod takes about 400 ns on a 17-digit number
  // (most of the thresholds and leaf values Python writes), which made it most
  // of a large model's load time there.
  //
  // - Digits that fit in 2^53 with a power of ten of at most 22 (Clinger's
  //   fast path): both are exact doubles, so one multiply or divide rounds
  //   once. Node indices and short decimals.
  // - Otherwise the Eisel-Lemire algorithm (as in fast_float): the digits
  //   times a 128-bit power of five, rounded once; the rare products too
  //   close to a rounding boundary to decide go to strtod.
  static bool exactNumber(const char* s, size_t len, double* out) {
    static constexpr double kPow10[] = {1e0,  1e1,  1e2,  1e3,  1e4,  1e5,  1e6,  1e7,  1e8,  1e9,  1e10, 1e11,
                                        1e12, 1e13, 1e14, 1e15, 1e16, 1e17, 1e18, 1e19, 1e20, 1e21, 1e22};
    const char* p = s;
    const char* end = s + len;
    const bool negative = *p == '-';
    if (negative) ++p;
    if (p == end || *p < '0' || *p > '9') return false;
    if (*p == '0' && p + 1 < end && p[1] >= '0' && p[1] <= '9') return false;  // a leading zero
    uint64_t digits = 0;
    int count = 0;  // significant digits read into `digits`
    int scale = 0;  // the power of ten applied to `digits`
    auto take = [&](char c) {
      if (digits == 0 && c == '0') return true;  // leading zeros carry no digits
      if (++count > 19) return false;            // 19 digits fit in 64 bits
      digits = digits * 10 + static_cast<uint64_t>(c - '0');
      return true;
    };
    while (p < end && *p >= '0' && *p <= '9') {
      if (!take(*p++)) return false;
    }
    if (p < end && *p == '.') {
      ++p;
      if (p == end || *p < '0' || *p > '9') return false;
      while (p < end && *p >= '0' && *p <= '9') {
        if (!take(*p++)) return false;
        --scale;
      }
    }
    if (p < end && (*p == 'e' || *p == 'E')) {
      ++p;
      bool negativeExponent = false;
      if (p < end && (*p == '+' || *p == '-')) negativeExponent = *p++ == '-';
      if (p == end || *p < '0' || *p > '9') return false;
      int exponent = 0;
      while (p < end && *p >= '0' && *p <= '9') {
        if (exponent > 1000) return false;
        exponent = exponent * 10 + (*p++ - '0');
      }
      scale += negativeExponent ? -exponent : exponent;
    }
    if (p != end) return false;
    double value = 0;
    if (digits == 0) {
      value = 0;
    } else if (digits <= (uint64_t{1} << 53) && scale >= -22 && scale <= 22) {
      value = static_cast<double>(digits);
      value = scale < 0 ? value / kPow10[-scale] : value * kPow10[scale];
    } else if (!eiselLemire(digits, scale, &value)) {
      return false;
    }
    *out = negative ? -value : value;
    return true;
  }

  // digits × 10^q as the nearest double (ties to even), for digits > 0;
  // false when the product is too close to a rounding boundary to decide
  // with 128 bits, or q is outside the table. Lemire, "Number Parsing at a
  // Gigabyte per Second" (2021), as in fast_double_parser.
  // a × b as {high, low} 64-bit halves.
  static void multiply(uint64_t a, uint64_t b, uint64_t* high, uint64_t* low) {
#ifdef __SIZEOF_INT128__
    __extension__ typedef unsigned __int128 uint128;  // not ISO C++: quiet -Wpedantic
    const uint128 product = static_cast<uint128>(a) * b;
    *high = static_cast<uint64_t>(product >> 64);
    *low = static_cast<uint64_t>(product);
#else  // 32-bit targets (armeabi-v7a, x86): four 32 × 32 products
    const uint64_t aLo = a & 0xFFFFFFFF, aHi = a >> 32, bLo = b & 0xFFFFFFFF, bHi = b >> 32;
    const uint64_t ll = aLo * bLo, lh = aLo * bHi, hl = aHi * bLo, hh = aHi * bHi;
    const uint64_t middle = (ll >> 32) + (lh & 0xFFFFFFFF) + (hl & 0xFFFFFFFF);
    *low = (middle << 32) | (ll & 0xFFFFFFFF);
    *high = hh + (lh >> 32) + (hl >> 32) + (middle >> 32);
#endif
  }

  static bool eiselLemire(uint64_t digits, int q, double* out) {
    using detail::kPow5;
    using detail::kPow5Max;
    using detail::kPow5Min;
    if (q < kPow5Min || q > kPow5Max) return false;
    const uint64_t* pow5 = kPow5[q - kPow5Min];
    int lz = 0;
    while (!(digits & (uint64_t{1} << 63))) {
      digits <<= 1;
      ++lz;
    }
    uint64_t upper, lower;
    multiply(digits, pow5[0], &upper, &lower);
    if ((upper & 0x1FF) == 0x1FF && lower + digits < lower) {
      // Too close to call with 64 bits of 5^q: bring in the next 64.
      uint64_t secondHigh, secondLow;
      multiply(digits, pow5[1], &secondHigh, &secondLow);
      const uint64_t middle = lower + secondHigh;
      if (middle < lower) ++upper;
      if (middle + 1 == 0 && (upper & 0x1FF) == 0x1FF && secondLow + digits < secondLow) return false;
      lower = middle;
    }
    const uint64_t upperBit = upper >> 63;
    uint64_t mantissa = upper >> (upperBit + 9);
    lz += static_cast<int>(1 ^ upperBit);
    // Exactly halfway between two doubles, maybe: leave ties to strtod.
    if (lower == 0 && (upper & 0x1FF) == 0 && (mantissa & 3) == 1) return false;
    mantissa += mantissa & 1;
    mantissa >>= 1;
    if (mantissa >= (uint64_t{1} << 53)) {
      mantissa = uint64_t{1} << 52;
      --lz;
    }
    mantissa &= ~(uint64_t{1} << 52);
    // floor(q × log2(10)) + 63, the binary exponent of the product's top bit.
    const int64_t power = ((int64_t{152170 + 65536} * q) >> 16) + 63;
    const int64_t exponent = power + 1024 - lz;
    if (exponent < 1 || exponent > 2046) return false;  // subnormal or overflow
    const uint64_t bits = mantissa | (static_cast<uint64_t>(exponent) << 52);
    std::memcpy(out, &bits, sizeof bits);
    return true;
  }

  static void appendUtf8(std::string& out, uint32_t cp) {
    if (cp < 0x80) {
      out.push_back(static_cast<char>(cp));
    } else if (cp < 0x800) {
      out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
      out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp < 0x10000) {
      out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
      out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
      out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else {
      out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
      out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
      out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
      out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
  }

  uint32_t parseHex4() {
    if (end_ - p_ < 4) fail("truncated unicode escape");
    uint32_t v = 0;
    for (int i = 0; i < 4; ++i) {
      char c = *p_++;
      v <<= 4;
      if (c >= '0' && c <= '9')
        v |= static_cast<uint32_t>(c - '0');
      else if (c >= 'a' && c <= 'f')
        v |= static_cast<uint32_t>(c - 'a' + 10);
      else if (c >= 'A' && c <= 'F')
        v |= static_cast<uint32_t>(c - 'A' + 10);
      else
        fail("invalid unicode escape");
    }
    return v;
  }

  std::string parseString() {
    ++p_;  // opening quote
    std::string out;
    while (true) {
      // Copy the run up to the next quote or backslash at once (memchr is
      // vectorised): a packed array is one string of megabytes.
      const char* quote = static_cast<const char*>(std::memchr(p_, '"', static_cast<size_t>(end_ - p_)));
      if (!quote) fail("unterminated string");
      const char* slash = static_cast<const char*>(std::memchr(p_, '\\', static_cast<size_t>(quote - p_)));
      const char* stop = slash ? slash : quote;
      out.append(p_, static_cast<size_t>(stop - p_));
      p_ = stop + 1;
      if (!slash) break;
      if (p_ >= end_) fail("unterminated string");
      char e = *p_++;
      switch (e) {
        case '"':
          out.push_back('"');
          break;
        case '\\':
          out.push_back('\\');
          break;
        case '/':
          out.push_back('/');
          break;
        case 'b':
          out.push_back('\b');
          break;
        case 'f':
          out.push_back('\f');
          break;
        case 'n':
          out.push_back('\n');
          break;
        case 'r':
          out.push_back('\r');
          break;
        case 't':
          out.push_back('\t');
          break;
        case 'u': {
          uint32_t cp = parseHex4();
          if (cp >= 0xD800 && cp <= 0xDBFF && end_ - p_ >= 6 && p_[0] == '\\' && p_[1] == 'u') {
            p_ += 2;
            uint32_t lo = parseHex4();
            if (lo >= 0xDC00 && lo <= 0xDFFF) cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
          }
          appendUtf8(out, cp);
          break;
        }
        default:
          fail("invalid escape sequence");
      }
    }
    return out;
  }

  Value parseArray(int depth) {
    ++p_;  // [
    Value arr = Value::makeNumberArray({});
    skipWs();
    if (p_ < end_ && *p_ == ']') {
      ++p_;
      return arr;
    }
    while (true) {
      skipWs();
      // A number in an all-number array goes straight into the compact
      // vector, without building a Value for it (most of a model file).
      if (arr.type() == Value::Type::NumberArray && p_ < end_ && (*p_ == '-' || (*p_ >= '0' && *p_ <= '9'))) {
        arr.mutableNumbers().push_back(parseNumber());
      } else {
        pushArrayElement(arr, parseValue(depth + 1));
      }
      skipWs();
      if (p_ >= end_) fail("unterminated array");
      if (*p_ == ',') {
        ++p_;
        continue;
      }
      if (*p_ == ']') {
        ++p_;
        return arr;
      }
      fail("expected ',' or ']'");
    }
  }

  Value parseObject(int depth) {
    ++p_;  // {
    Value obj = Value::makeObject();
    skipWs();
    if (p_ < end_ && *p_ == '}') {
      ++p_;
      return obj;
    }
    while (true) {
      skipWs();
      if (p_ >= end_ || *p_ != '"') fail("expected object key");
      std::string key = parseString();
      skipWs();
      if (p_ >= end_ || *p_ != ':') fail("expected ':'");
      ++p_;
      Value v = parseValue(depth + 1);
      obj.mutableObject().emplace_back(std::move(key), std::move(v));
      skipWs();
      if (p_ >= end_) fail("unterminated object");
      if (*p_ == ',') {
        ++p_;
        continue;
      }
      if (*p_ == '}') {
        ++p_;
        return obj;
      }
      fail("expected ',' or '}'");
    }
  }
};

}  // namespace

Value parseJson(const char* data, size_t size) {
  return JsonParser(data, size).parseDocument();
}

namespace {

// UBJSON (https://ubjson.org), as XGBoost writes it for `.ubj` models.
// Big-endian numbers; containers may declare a type ('$') and a count ('#').
// Every count is checked against the bytes left before anything is sized by it.
class UbjsonParser {
 public:
  UbjsonParser(const uint8_t* data, size_t size) : start_(data), p_(data), end_(data + size) {}

  Value parseDocument() {
    Value v = parseValue(0);
    while (p_ < end_ && *p_ == 'N') ++p_;
    if (p_ != end_) fail("unexpected data after the document");
    return v;
  }

 private:
  const uint8_t* start_;
  const uint8_t* p_;
  const uint8_t* end_;

  [[noreturn]] void fail(const std::string& msg) const {
    throw std::runtime_error("UBJSON parse error at byte " + std::to_string(offset()) + ": " + msg);
  }
  size_t offset() const { return static_cast<size_t>(p_ - start_); }
  size_t left() const { return static_cast<size_t>(end_ - p_); }

  void need(size_t n) const {
    if (left() < n) fail("unexpected end of input");
  }

  uint8_t readByte() {
    need(1);
    return *p_++;
  }

  uint8_t readMarker() {
    uint8_t m = readByte();
    while (m == 'N') m = readByte();  // no-op
    return m;
  }

  template <typename T>
  T readBigEndian() {
    need(sizeof(T));
    uint8_t bytes[sizeof(T)];
    for (size_t i = 0; i < sizeof(T); ++i) bytes[i] = p_[sizeof(T) - 1 - i];
    p_ += sizeof(T);
    T v;
    std::memcpy(&v, bytes, sizeof(T));
    return v;
  }

  static bool isNumericMarker(uint8_t m) {
    return m == 'i' || m == 'U' || m == 'I' || m == 'l' || m == 'L' || m == 'd' || m == 'D';
  }

  static size_t widthOf(uint8_t m) {
    switch (m) {
      case 'i':
      case 'U':
        return 1;
      case 'I':
        return 2;
      case 'l':
      case 'd':
        return 4;
      default:
        return 8;
    }
  }

  double readNumber(uint8_t m) {
    switch (m) {
      case 'i':
        return static_cast<double>(static_cast<int8_t>(readByte()));
      case 'U':
        return static_cast<double>(readByte());
      case 'I':
        return static_cast<double>(readBigEndian<int16_t>());
      case 'l':
        return static_cast<double>(readBigEndian<int32_t>());
      case 'L':
        return static_cast<double>(readBigEndian<int64_t>());
      case 'd':
        return static_cast<double>(readBigEndian<float>());
      case 'D':
        return readBigEndian<double>();
      default:
        fail("expected a number");
    }
  }

  // A length or count: an integer no larger than the bytes left, since
  // every element or character takes at least one byte.
  size_t readLength() {
    const uint8_t m = readMarker();
    if (!isNumericMarker(m) || m == 'd' || m == 'D') fail("a length must be an integer");
    int64_t n = 0;
    switch (m) {
      case 'i':
        n = static_cast<int8_t>(readByte());
        break;
      case 'U':
        n = readByte();
        break;
      case 'I':
        n = readBigEndian<int16_t>();
        break;
      case 'l':
        n = readBigEndian<int32_t>();
        break;
      default:
        n = readBigEndian<int64_t>();
        break;
    }
    if (n < 0) fail("negative length");
    if (static_cast<uint64_t>(n) > left()) fail("a length past the end of the input");
    return static_cast<size_t>(n);
  }

  std::string readStringBody() {
    const size_t len = readLength();
    std::string s(reinterpret_cast<const char*>(p_), len);
    p_ += len;
    return s;
  }

  Value parseValueOfType(uint8_t m, int depth) {
    if (depth > kMaxDepth) fail("document nested too deeply");
    switch (m) {
      case 'Z':
        return Value();
      case 'T':
        return Value(true);
      case 'F':
        return Value(false);
      case 'i':
      case 'U':
      case 'I':
      case 'l':
      case 'L':
      case 'd':
      case 'D':
        return Value(readNumber(m));
      case 'H': {
        const std::string s = readStringBody();
        return Value(parseJson(s.data(), s.size()).number());
      }
      case 'C':
        return Value(std::string(1, static_cast<char>(readByte())));
      case 'S':
        return Value(readStringBody());
      case '[':
        return parseArray(depth);
      case '{':
        return parseObject(depth);
      default:
        fail("unknown type marker");
    }
  }

  Value parseValue(int depth) { return parseValueOfType(readMarker(), depth); }

  // The optional "$type" and "#count" header of a container. A declared
  // type must take bytes of its own, or a count could make values from nothing.
  void readContainerHeader(uint8_t& type, size_t& count, bool& counted) {
    type = 0;
    count = 0;
    counted = false;
    if (p_ < end_ && *p_ == '$') {
      ++p_;
      type = readByte();
      if (type == 'Z' || type == 'T' || type == 'F' || type == 'N') fail("a container typed with no-byte values");
      if (readByte() != '#') fail("a typed container without a count");
      count = readLength();
      counted = true;
    } else if (p_ < end_ && *p_ == '#') {
      ++p_;
      count = readLength();
      counted = true;
    }
  }

  Value parseArray(int depth) {
    uint8_t type;
    size_t count;
    bool counted;
    readContainerHeader(type, count, counted);
    if (type != 0 && isNumericMarker(type)) {
      // A typed numeric array, as XGBoost writes its node arrays.
      if (count > left() / widthOf(type)) fail("a numeric array past the end of the input");
      std::vector<double> nums;
      nums.reserve(count);
      for (size_t i = 0; i < count; ++i) nums.push_back(readNumber(type));
      return Value::makeNumberArray(std::move(nums));
    }
    Value arr = Value::makeNumberArray({});
    if (counted) {
      for (size_t i = 0; i < count; ++i) {
        pushArrayElement(arr, type ? parseValueOfType(type, depth + 1) : parseValue(depth + 1));
      }
      return arr;
    }
    while (true) {
      const uint8_t m = readMarker();
      if (m == ']') return arr;
      pushArrayElement(arr, parseValueOfType(m, depth + 1));
    }
  }

  Value parseObject(int depth) {
    uint8_t type;
    size_t count;
    bool counted;
    readContainerHeader(type, count, counted);
    Value obj = Value::makeObject();
    const auto readEntry = [&]() {
      std::string key = readStringBody();
      Value v = type ? parseValueOfType(type, depth + 1) : parseValue(depth + 1);
      obj.mutableObject().emplace_back(std::move(key), std::move(v));
    };
    if (counted) {
      for (size_t i = 0; i < count; ++i) readEntry();
      return obj;
    }
    while (true) {
      while (p_ < end_ && *p_ == 'N') ++p_;
      need(1);
      if (*p_ == '}') {
        ++p_;
        return obj;
      }
      readEntry();
    }
  }
};

}  // namespace

Value parseUbjson(const uint8_t* data, size_t size) {
  return UbjsonParser(data, size).parseDocument();
}

namespace {

void writeNumber(double d, std::string& out) {
  if (!std::isfinite(d)) {
    out += "null";
    return;
  }
  out += formatDouble(d);
}

// The C locale's decimal point, when it is one character other than '.'.
char localeDecimalPoint() {
  const char* point = std::localeconv()->decimal_point;
  return point && point[0] != '.' && point[0] != '\0' && point[1] == '\0' ? point[0] : '.';
}

void writeString(const std::string& s, std::string& out) {
  out += '"';
  for (char ch : s) {
    const auto c = static_cast<unsigned char>(ch);
    if (c == '"' || c == '\\') {
      out += '\\';
      out += ch;
    } else if (c < 0x20) {
      char esc[8];
      std::snprintf(esc, sizeof esc, "\\u%04x", c);
      out += esc;
    } else {
      out += ch;
    }
  }
  out += '"';
}

void write(const Value& v, std::string& out) {
  switch (v.type()) {
    case Value::Type::Null:
      out += "null";
      return;
    case Value::Type::Bool:
      out += v.number() != 0 ? "true" : "false";
      return;
    case Value::Type::Number:
      writeNumber(v.number(), out);
      return;
    case Value::Type::String:
      writeString(v.string(), out);
      return;
    case Value::Type::NumberArray:
    case Value::Type::Array:
      out += '[';
      for (size_t i = 0; i < v.size(); ++i) {
        if (i) out += ',';
        if (v.type() == Value::Type::NumberArray) {
          writeNumber(v.numberAt(i), out);
        } else {
          write(v.at(i), out);
        }
      }
      out += ']';
      return;
    case Value::Type::Object: {
      out += '{';
      bool first = true;
      for (const auto& [key, member] : v.members()) {
        if (!first) out += ',';
        first = false;
        writeString(key, out);
        out += ':';
        write(member, out);
      }
      out += '}';
      return;
    }
  }
}

}  // namespace

std::string toJson(const Value& v) {
  std::string out;
  write(v, out);
  return out;
}

double parseDouble(const char* p, char** end) {
  const char point = localeDecimalPoint();
  if (point == '.') return std::strtod(p, end);
  // The number's characters, with '.' swapped for the locale's point.
  const char* start = p;
  while (*start == ' ' || *start == '\t' || *start == '\n' || *start == '\r') ++start;
  char buf[96];
  size_t len = 0;
  while (len + 1 < sizeof buf && start[len] && std::strchr("0123456789+-.eEinfatyINFATY", start[len])) {
    buf[len] = start[len] == '.' ? point : start[len];
    ++len;
  }
  buf[len] = '\0';
  char* stop = nullptr;
  const double d = std::strtod(buf, &stop);
  if (end) *end = const_cast<char*>(stop == buf ? p : start + (stop - buf));
  return d;
}

std::string formatDouble(double d) {
  char text[32];
  std::snprintf(text, sizeof text, "%.17g", d);
  const char point = localeDecimalPoint();
  if (point != '.') {
    for (char* c = text; *c; ++c) {
      if (*c == point) *c = '.';
    }
  }
  return text;
}

}  // namespace learnkit
