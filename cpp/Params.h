// Readers for step parameters, shared by the step files (Steps.cpp,
// Trees.cpp, Encoders.cpp, NaiveBayes.cpp). Each throws std::runtime_error
// naming the field at fault; `path` is the step's location, e.g. "steps[1].".
//
// Core file: C++17.
#pragma once

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "JsonValue.h"

namespace learnkit {
namespace params {

[[noreturn]] inline void fail(const std::string& msg) {
  throw std::runtime_error(msg);
}

inline const Value& member(const Value& obj, const char* key, const std::string& path) {
  const Value* v = obj.find(key);
  if (!v) fail("model file is missing '" + path + key + "'");
  return *v;
}

// A number, or null for NaN (the file is strict JSON, which has no NaN).
inline bool readNumber(const Value& v, double* out) {
  if (v.type() == Value::Type::Number) {
    *out = v.number();
    return true;
  }
  if (v.isNull()) {
    *out = std::nan("");
    return true;
  }
  return false;
}

inline double number(const Value& obj, const char* key, const std::string& path) {
  double d = 0;
  if (!readNumber(member(obj, key, path), &d)) fail("'" + path + key + "' must be a number or null");
  return d;
}

inline bool boolean(const Value& obj, const char* key, const std::string& path) {
  const Value& v = member(obj, key, path);
  if (v.type() != Value::Type::Bool) fail("'" + path + key + "' must be true or false");
  return v.number() != 0;
}

inline const std::string& string(const Value& obj, const char* key, const std::string& path) {
  const Value& v = member(obj, key, path);
  if (!v.isString()) fail("'" + path + key + "' must be a string");
  return v.string();
}

// The numbers of array `v` (any length), named `name` in messages.
inline std::vector<double> numberArray(const Value& v, const std::string& name) {
  if (!v.isArray()) fail("'" + name + "' must be an array of numbers");
  std::vector<double> out(v.size());
  for (size_t i = 0; i < out.size(); ++i) {
    if (v.type() == Value::Type::NumberArray) {
      out[i] = v.numberAt(i);
    } else if (!readNumber(v.at(i), &out[i])) {
      fail("'" + name + "[" + std::to_string(i) + "]' must be a number or null");
    }
  }
  return out;
}

// An array of `n` numbers; `what` describes n for the message.
inline std::vector<double> numbersOf(const Value& v, const std::string& name, size_t n, const char* what) {
  if (v.isArray() && v.size() != n) {
    fail("'" + name + "' has " + std::to_string(v.size()) + " values but " + what + " " + std::to_string(n));
  }
  return numberArray(v, name);
}

// One number per input column.
inline std::vector<double> columns(const Value& obj, const char* key, const std::string& path, size_t width) {
  return numbersOf(member(obj, key, path), path + key, width, "the step receives columns:");
}

// Like columns(), or empty when the value is null (sklearn's None).
inline std::vector<double> optionalColumns(const Value& obj, const char* key, const std::string& path, size_t width) {
  const Value& v = member(obj, key, path);
  if (v.isNull()) return {};
  return numbersOf(v, path + key, width, "the step receives columns:");
}

// `n` numbers (n = 0: any length).
inline std::vector<double> numbers(const Value& obj, const char* key, const std::string& path, size_t n) {
  const Value& v = member(obj, key, path);
  if (!v.isArray()) fail("'" + path + key + "' must be an array of numbers");
  if (n != 0 && v.size() != n) {
    fail("'" + path + key + "' has " + std::to_string(v.size()) + " values; expected " + std::to_string(n));
  }
  return numberArray(v, path + key);
}

// A whole number in [lo, hi]; `name` names it in messages.
inline int64_t wholeNumber(double d, const std::string& name, int64_t lo, int64_t hi) {
  if (!(d >= static_cast<double>(lo) && d <= static_cast<double>(hi)) || d != std::floor(d)) {
    fail("'" + name + "' must be a whole number from " + std::to_string(lo) + " to " + std::to_string(hi));
  }
  return static_cast<int64_t>(d);
}

// `n` whole numbers in [lo, hi] (n = 0: any length).
inline std::vector<int64_t> integers(const Value& obj, const char* key, const std::string& path, size_t n, int64_t lo,
                                     int64_t hi) {
  const std::vector<double> d = numbers(obj, key, path, n);
  std::vector<int64_t> out(d.size());
  for (size_t i = 0; i < d.size(); ++i) {
    // The name is built only for the message: most files have none to show.
    const double x = d[i];
    if (x >= static_cast<double>(lo) && x <= static_cast<double>(hi) && x == std::floor(x)) {
      out[i] = static_cast<int64_t>(x);
    } else {
      out[i] = wholeNumber(x, path + key + "[" + std::to_string(i) + "]", lo, hi);
    }
  }
  return out;
}

// An array of objects or arrays (an empty array parses as a compact array of
// numbers, so any empty array passes).
inline const Value& array(const Value& obj, const char* key, const std::string& path) {
  const Value& v = member(obj, key, path);
  if (!v.isArray() || (v.size() > 0 && v.type() != Value::Type::Array)) {
    fail("'" + path + key + "' must be an array of objects or arrays");
  }
  return v;
}

// A matrix of `rows` rows of `cols` numbers, row-major.
inline std::vector<double> matrix(const Value& obj, const char* key, const std::string& path, size_t rows,
                                  size_t cols) {
  const Value& v = member(obj, key, path);
  if (!v.isArray() || v.type() != Value::Type::Array || v.size() != rows) {
    fail("'" + path + key + "' must be an array of " + std::to_string(rows) + " rows");
  }
  std::vector<double> out;
  out.reserve(rows * cols);
  for (size_t r = 0; r < rows; ++r) {
    const Value& row = v.at(r);
    // The common case, copied straight in: a matrix can have 100,000 rows.
    if (row.type() == Value::Type::NumberArray && row.size() == cols) {
      const std::vector<double>& nums = row.numberArray();
      out.insert(out.end(), nums.begin(), nums.end());
      continue;
    }
    const std::vector<double> checked =
        numbersOf(row, path + key + "[" + std::to_string(r) + "]", cols, "the step receives columns:");
    out.insert(out.end(), checked.begin(), checked.end());
  }
  return out;
}

}  // namespace params
}  // namespace learnkit
