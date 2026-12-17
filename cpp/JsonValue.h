// Minimal JSON DOM used to read .lk.json model files.
//
// Arrays that contain only numbers are stored compactly as std::vector<double>
// (model files are mostly large numeric arrays: coefficients, tree nodes),
// everything else as a tree of Values. No external dependencies.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace learnkit {

class Value {
 public:
  enum class Type : uint8_t { Null, Bool, Number, String, Array, NumberArray, Object };

  Value() = default;
  explicit Value(bool b) : type_(Type::Bool), number_(b ? 1 : 0) {}
  explicit Value(double d) : type_(Type::Number), number_(d) {}
  explicit Value(std::string s) : type_(Type::String), string_(std::move(s)) {}

  static Value makeArray() {
    Value v;
    v.type_ = Type::Array;
    return v;
  }
  static Value makeNumberArray(std::vector<double> nums) {
    Value v;
    v.type_ = Type::NumberArray;
    v.numbers_ = std::move(nums);
    return v;
  }
  static Value makeObject() {
    Value v;
    v.type_ = Type::Object;
    return v;
  }

  Type type() const { return type_; }
  bool isNull() const { return type_ == Type::Null; }
  bool isNumber() const { return type_ == Type::Number || type_ == Type::Bool; }
  bool isString() const { return type_ == Type::String; }
  bool isObject() const { return type_ == Type::Object; }
  bool isArray() const { return type_ == Type::Array || type_ == Type::NumberArray; }

  double number() const;
  const std::string& string() const;

  // Array access (works for both array representations).
  size_t size() const;
  // Element i of a NumberArray, or element i of an Array that is a number.
  double numberAt(size_t i) const;
  const Value& at(size_t i) const;  // only for Type::Array
  // Returns the array as doubles. Throws if any element is not a number.
  std::vector<double> numbers() const;

  // Object access.
  const Value* find(std::string_view key) const;
  const Value& operator[](std::string_view key) const;  // throws if missing
  const std::vector<std::pair<std::string, Value>>& members() const { return object_; }

  // Builders (used by the parsers).
  std::vector<Value>& mutableArray() { return array_; }
  std::vector<double>& mutableNumbers() { return numbers_; }
  // A NumberArray's numbers, without a copy.
  const std::vector<double>& numberArray() const { return numbers_; }
  std::vector<std::pair<std::string, Value>>& mutableObject() { return object_; }
  void convertToGenericArray();

 private:
  Type type_ = Type::Null;
  double number_ = 0;
  std::string string_;
  std::vector<Value> array_;
  std::vector<double> numbers_;
  std::vector<std::pair<std::string, Value>> object_;
};

// Parses a JSON document. Accepts the non-standard tokens NaN, Infinity and
// -Infinity, which Python's json module writes for non-finite floats.
// Throws std::runtime_error.
Value parseJson(const char* data, size_t size);

// Parses a UBJSON document (XGBoost's `.ubj` models): numbers big-endian,
// typed and counted containers. Throws std::runtime_error.
Value parseUbjson(const uint8_t* data, size_t size);

// Writes `v` as strict JSON: NaN and infinities as null, numbers so they read
// back to the same double, strings with only the escapes JSON requires.
std::string toJson(const Value& v);

// strtod and snprintf's "%.17g", with '.' as the decimal point whatever the
// C locale says (an app may set one with a decimal comma).
double parseDouble(const char* p, char** end);
std::string formatDouble(double d);

}  // namespace learnkit
