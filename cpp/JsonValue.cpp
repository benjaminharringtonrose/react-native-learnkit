#include "JsonValue.h"

#include <clocale>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>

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
  JsonParser(const char* data, size_t size) : p_(data), end_(data + size) {}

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
    char buf[65];
    std::memcpy(buf, start, len);
    buf[len] = '\0';
    // strtod reads the decimal point of the C locale; if the app has set
    // another one (e.g. ','), swap it in so "0.5" still reads as 0.5.
    const char* point = std::localeconv()->decimal_point;
    if (point && point[0] != '.' && point[0] != '\0' && point[1] == '\0') {
      for (size_t i = 0; i < len; ++i) {
        if (buf[i] == '.') buf[i] = point[0];
      }
    }
    char* endp = nullptr;
    double d = std::strtod(buf, &endp);
    if (endp != buf + len) fail("invalid number");
    return d;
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
      if (p_ >= end_) fail("unterminated string");
      char c = *p_++;
      if (c == '"') break;
      if (c != '\\') {
        out.push_back(c);
        continue;
      }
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
      pushArrayElement(arr, parseValue(depth + 1));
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

}  // namespace learnkit
