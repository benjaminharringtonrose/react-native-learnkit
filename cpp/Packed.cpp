// Core file: C++17.
#include "Packed.h"

#include <cstdint>
#include <cstring>
#include <stdexcept>

#include "Params.h"

namespace learnkit {

namespace {

// Values of the base64 alphabet; -1 for anything else.
struct Base64Table {
  signed char value[256];
  constexpr Base64Table() : value() {
    for (int i = 0; i < 256; ++i) value[i] = -1;
    const char* alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    for (int i = 0; i < 64; ++i) value[static_cast<unsigned char>(alphabet[i])] = static_cast<signed char>(i);
  }
};
constexpr Base64Table kBase64{};

enum class Element { F64, F32, I32 };

size_t sizeOf(Element e) {
  return e == Element::F64 ? 8 : 4;
}

// Element i of little-endian `bytes`, built from bytes so the host's byte
// order doesn't matter.
double element(const unsigned char* bytes, size_t i, Element e) {
  if (e == Element::F64) {
    const unsigned char* p = bytes + i * 8;
    uint64_t u = 0;
    for (int k = 7; k >= 0; --k) u = (u << 8) | p[k];
    double d;
    std::memcpy(&d, &u, sizeof d);
    return d;
  }
  const unsigned char* p = bytes + i * 4;
  const uint32_t u = static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
                     (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
  if (e == Element::F32) {
    float f;
    std::memcpy(&f, &u, sizeof f);
    return static_cast<double>(f);
  }
  int32_t s;
  std::memcpy(&s, &u, sizeof s);
  return static_cast<double>(s);
}

// The array a packed object stands for.
Value unpack(const Value& obj, const std::string& path) {
  for (const auto& [key, value] : obj.members()) {
    if (key != "packed" && key != "shape" && key != "base64") {
      params::fail("'" + path + "' is a packed array, which has only 'packed', 'shape' and 'base64' (found '" + key +
                   "')");
    }
  }
  const std::string& kind = params::string(obj, "packed", path + ".");
  Element e;
  if (kind == "f64") {
    e = Element::F64;
  } else if (kind == "f32") {
    e = Element::F32;
  } else if (kind == "i32") {
    e = Element::I32;
  } else {
    params::fail("'" + path + ".packed' must be 'f64', 'f32' or 'i32' (got '" + kind + "')");
  }

  std::vector<unsigned char> bytes;
  try {
    bytes = decodeBase64(params::string(obj, "base64", path + "."));
  } catch (const std::invalid_argument& err) {
    params::fail("'" + path + ".base64' is not base64: " + err.what());
  }
  if (bytes.size() % sizeOf(e) != 0) {
    params::fail("'" + path + ".base64' holds " + std::to_string(bytes.size()) + " bytes, not a whole number of " +
                 kind + " values");
  }
  const size_t count = bytes.size() / sizeOf(e);

  // Every dimension is at least 1 and their product is the decoded count, so
  // the shape can't ask for more than the data holds.
  const Value& shape = params::member(obj, "shape", path + ".");
  if (!shape.isArray() || shape.size() < 1 || shape.size() > 2) {
    params::fail("'" + path + ".shape' must be [length] or [rows, columns]");
  }
  const std::vector<double> sizes = params::numberArray(shape, path + ".shape");
  size_t dims[2] = {0, 1};
  size_t product = 1;
  for (size_t k = 0; k < sizes.size(); ++k) {
    const std::string name = path + ".shape[" + std::to_string(k) + "]";
    dims[k] = static_cast<size_t>(params::wholeNumber(sizes[k], name, 1, static_cast<int64_t>(count == 0 ? 1 : count)));
    product *= dims[k];
    if (product > count) break;
  }
  if (product != count) {
    params::fail(
        "'" + path + "' has " + std::to_string(count) + " values but its shape asks for " +
        (shape.size() == 1 ? std::to_string(dims[0]) : std::to_string(dims[0]) + " x " + std::to_string(dims[1])));
  }

  if (shape.size() == 1) {
    std::vector<double> values(count);
    for (size_t i = 0; i < count; ++i) values[i] = element(bytes.data(), i, e);
    return Value::makeNumberArray(std::move(values));
  }
  Value rows = Value::makeArray();
  rows.mutableArray().reserve(dims[0]);
  for (size_t r = 0; r < dims[0]; ++r) {
    std::vector<double> row(dims[1]);
    for (size_t c = 0; c < dims[1]; ++c) row[c] = element(bytes.data(), r * dims[1] + c, e);
    rows.mutableArray().push_back(Value::makeNumberArray(std::move(row)));
  }
  return rows;
}

}  // namespace

std::vector<unsigned char> decodeBase64(const std::string& text) {
  if (text.size() % 4 != 0) throw std::invalid_argument("its length is not a multiple of 4");
  size_t padding = 0;
  if (!text.empty() && text[text.size() - 1] == '=') ++padding;
  if (text.size() >= 2 && text[text.size() - 2] == '=') ++padding;
  std::vector<unsigned char> out;
  out.reserve(text.size() / 4 * 3);
  for (size_t i = 0; i < text.size(); i += 4) {
    const bool last = i + 4 == text.size();
    const size_t pad = last ? padding : 0;
    uint32_t group = 0;
    for (size_t k = 0; k < 4; ++k) {
      const unsigned char c = static_cast<unsigned char>(text[i + k]);
      int v;
      if (k >= 4 - pad) {
        v = 0;  // '=' padding
      } else {
        v = kBase64.value[c];
        if (v < 0) throw std::invalid_argument("unexpected character at " + std::to_string(i + k));
      }
      group = (group << 6) | static_cast<uint32_t>(v);
    }
    out.push_back(static_cast<unsigned char>(group >> 16));
    if (pad < 2) out.push_back(static_cast<unsigned char>(group >> 8));
    if (pad < 1) out.push_back(static_cast<unsigned char>(group));
  }
  return out;
}

namespace {

// Whether a value can hold a packed array: an object, or an array that isn't
// all numbers. Checked before building a name, so a long list of strings
// (a vocabulary) costs a type check per item.
bool canHold(const Value& v) {
  return v.isObject() || v.type() == Value::Type::Array;
}

}  // namespace

void unpackArrays(Value& v, const std::string& path) {
  if (v.isObject()) {
    for (auto& [key, member] : v.mutableObject()) {
      if (!canHold(member)) continue;
      const std::string name = path + "." + key;
      if (member.isObject() && member.find("packed")) {
        member = unpack(member, name);
      } else {
        unpackArrays(member, name);
      }
    }
  } else if (v.type() == Value::Type::Array) {
    auto& items = v.mutableArray();
    for (size_t i = 0; i < items.size(); ++i) {
      if (!canHold(items[i])) continue;
      const std::string name = path + "[" + std::to_string(i) + "]";
      if (items[i].isObject() && items[i].find("packed")) {
        items[i] = unpack(items[i], name);
      } else {
        unpackArrays(items[i], name);
      }
    }
  }
}

}  // namespace learnkit
