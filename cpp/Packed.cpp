// Core file: C++17.
#include "Packed.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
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

enum class Element { F64, F32, I32, I16, I8 };

size_t sizeOf(Element e) {
  switch (e) {
    case Element::F64:
      return 8;
    case Element::F32:
    case Element::I32:
      return 4;
    case Element::I16:
      return 2;
    case Element::I8:
      return 1;
  }
  return 8;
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
  if (e == Element::I8) return static_cast<double>(static_cast<int8_t>(bytes[i]));
  if (e == Element::I16) {
    const unsigned char* p = bytes + i * 2;
    const uint16_t u = static_cast<uint16_t>(p[0] | (p[1] << 8));
    int16_t s;
    std::memcpy(&s, &u, sizeof s);
    return static_cast<double>(s);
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

// The array's dimensions (1 or 2, each from 1 to `dimLimit`) in `dims`, and
// their product, or `limit + 1` when that is past `limit`.
size_t shapeOf(const Value& obj, const std::string& path, size_t limit, int64_t dimLimit, size_t dims[2]) {
  const Value& shape = params::member(obj, "shape", path + ".");
  if (!shape.isArray() || shape.size() < 1 || shape.size() > 2) {
    params::fail("'" + path + ".shape' must be [length] or [rows, columns]");
  }
  const std::vector<double> sizes = params::numberArray(shape, path + ".shape");
  dims[0] = 0;
  dims[1] = 1;
  size_t product = 1;
  for (size_t k = 0; k < sizes.size(); ++k) {
    const std::string name = path + ".shape[" + std::to_string(k) + "]";
    dims[k] = static_cast<size_t>(params::wholeNumber(sizes[k], name, 1, dimLimit));
    if (dims[k] > limit / product) return limit + 1;  // checked before multiplying: no overflow
    product *= dims[k];
  }
  return product;
}

std::string shapeText(const Value& obj, const size_t dims[2]) {
  return obj["shape"].size() == 1 ? std::to_string(dims[0]) : std::to_string(dims[0]) + " x " + std::to_string(dims[1]);
}

// What parsing the plain JSON would have given: an array of numbers, or an
// array of rows.
Value build(const unsigned char* data, const size_t dims[2], const Value& obj, Element e) {
  if (obj["shape"].size() == 1) {
    std::vector<double> values(dims[0]);
    for (size_t i = 0; i < dims[0]; ++i) values[i] = element(data, i, e);
    return Value::makeNumberArray(std::move(values));
  }
  Value rows = Value::makeArray();
  rows.mutableArray().reserve(dims[0]);
  for (size_t r = 0; r < dims[0]; ++r) {
    std::vector<double> row(dims[1]);
    for (size_t c = 0; c < dims[1]; ++c) row[c] = element(data, r * dims[1] + c, e);
    rows.mutableArray().push_back(Value::makeNumberArray(std::move(row)));
  }
  return rows;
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

  size_t dims[2] = {0, 1};
  // A dimension past the count can't fit.
  const size_t product = shapeOf(obj, path, count, static_cast<int64_t>(count == 0 ? 1 : count), dims);
  if (product != count) {
    params::fail("'" + path + "' has " + std::to_string(count) + " values but its shape asks for " +
                 shapeText(obj, dims));
  }
  return build(bytes.data(), dims, obj, e);
}

// The array a binary file's raw array stands for: `{"raw", "shape",
// "offset"}`, its values in the buffer from `offset`.
// `claimed` counts the buffer's bytes that raw arrays have taken so far:
// together they may take each byte once, so what a file unpacks to is
// bounded by its size (many arrays over the same bytes would not be).
Value unpackRaw(const Value& obj, const std::string& path, const BinaryFile* binary, size_t& claimed) {
  if (!binary) {
    params::fail("'" + path + "' is a binary array ('raw'), which only a binary model file (.lkb) can hold");
  }
  for (const auto& [key, value] : obj.members()) {
    if (key != "raw" && key != "shape" && key != "offset") {
      params::fail("'" + path + "' is a binary array, which has only 'raw', 'shape' and 'offset' (found '" + key +
                   "')");
    }
  }
  const std::string& kind = params::string(obj, "raw", path + ".");
  Element e;
  if (kind == "f64") {
    e = Element::F64;
  } else if (kind == "f32") {
    e = Element::F32;
  } else if (kind == "i32") {
    e = Element::I32;
  } else if (kind == "i16") {
    e = Element::I16;
  } else if (kind == "i8") {
    e = Element::I8;
  } else {
    params::fail("'" + path + ".raw' must be 'f64', 'f32', 'i32', 'i16' or 'i8' (got '" + kind + "')");
  }
  const size_t size = sizeOf(e);
  const size_t offset = static_cast<size_t>(params::wholeNumber(
      params::number(obj, "offset", path + "."), path + ".offset", 0, static_cast<int64_t>(binary->bufferSize)));
  if (offset % size != 0) {
    params::fail("'" + path + ".offset' must be a multiple of " + std::to_string(size) + " (the size of " + kind + ")");
  }
  const size_t available = (binary->bufferSize - offset) / size;
  size_t dims[2] = {0, 1};
  // Any dimension a size_t holds (32 bits in WebAssembly); the product is
  // checked against the buffer.
  const int64_t anyDim =
      static_cast<int64_t>(std::min<uint64_t>(uint64_t(1) << 53, std::numeric_limits<size_t>::max()));
  if (shapeOf(obj, path, available, anyDim, dims) > available) {
    params::fail("'" + path + "' asks for more values than the buffer holds from offset " + std::to_string(offset) +
                 " (" + std::to_string(available) + " " + kind + ")");
  }
  const size_t bytes = dims[0] * dims[1] * size;  // at most the buffer: no overflow
  if (bytes > binary->bufferSize - claimed) {
    params::fail("'" + path + "' and the binary arrays before it ask for more bytes than the buffer holds (" +
                 std::to_string(binary->bufferSize) + "): each array has bytes of its own");
  }
  claimed += bytes;
  return build(binary->buffer + offset, dims, obj, e);
}
}  // namespace

std::vector<unsigned char> decodeBase64(const std::string& text) {
  if (text.size() % 4 != 0) throw std::invalid_argument("its length is not a multiple of 4");
  size_t padding = 0;
  if (!text.empty() && text[text.size() - 1] == '=') ++padding;
  if (text.size() >= 2 && text[text.size() - 2] == '=') ++padding;
  std::vector<unsigned char> out;
  out.reserve(text.size() / 4 * 3);
  // The groups before the last, which have no padding: four table reads and
  // three bytes written in place, with one test for all four characters. A
  // group with a character outside the alphabet is left to the loop below,
  // which names it.
  size_t i = 0;
  if (text.size() > 4) {
    const size_t whole = text.size() - 4;
    out.resize(whole / 4 * 3);
    const auto* in = reinterpret_cast<const unsigned char*>(text.data());
    unsigned char* o = out.data();
    for (; i < whole; i += 4) {
      const int a = kBase64.value[in[i]], b = kBase64.value[in[i + 1]];
      const int c = kBase64.value[in[i + 2]], d = kBase64.value[in[i + 3]];
      if ((a | b | c | d) < 0) break;
      const uint32_t group = (static_cast<uint32_t>(a) << 18) | (static_cast<uint32_t>(b) << 12) |
                             (static_cast<uint32_t>(c) << 6) | static_cast<uint32_t>(d);
      o[0] = static_cast<unsigned char>(group >> 16);
      o[1] = static_cast<unsigned char>(group >> 8);
      o[2] = static_cast<unsigned char>(group);
      o += 3;
    }
    out.resize(i / 4 * 3);
  }
  for (; i < text.size(); i += 4) {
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

void unpackInto(Value& v, const std::string& path, const BinaryFile* binary, size_t& claimed) {
  const auto replace = [&](Value& item, const std::string& name) {
    if (item.isObject() && item.find("packed")) {
      item = unpack(item, name);
    } else if (item.isObject() && item.find("raw")) {
      item = unpackRaw(item, name, binary, claimed);
    } else {
      unpackInto(item, name, binary, claimed);
    }
  };
  if (v.isObject()) {
    for (auto& [key, member] : v.mutableObject()) {
      if (canHold(member)) replace(member, path + "." + key);
    }
  } else if (v.type() == Value::Type::Array) {
    auto& items = v.mutableArray();
    for (size_t i = 0; i < items.size(); ++i) {
      if (canHold(items[i])) replace(items[i], path + "[" + std::to_string(i) + "]");
    }
  }
}

}  // namespace

void unpackArrays(Value& v, const std::string& path, const BinaryFile* binary) {
  size_t claimed = 0;
  unpackInto(v, path, binary, claimed);
}

bool readBinaryFile(const char* data, size_t size, BinaryFile* out) {
  if (size < 3 || std::memcmp(data, "LKB", 3) != 0) return false;
  if (size < 8) params::fail("binary model file is " + std::to_string(size) + " bytes, shorter than its 8-byte start");
  if (data[3] != '1') {
    const unsigned char v = static_cast<unsigned char>(data[3]);
    params::fail(std::string("binary model file version '") + (v >= 0x20 && v < 0x7f ? std::string(1, data[3]) : "?") +
                 "' isn't one this runtime reads (1): upgrade react-native-learnkit");
  }
  const auto* b = reinterpret_cast<const unsigned char*>(data);
  const size_t headerSize = static_cast<size_t>(b[4]) | (static_cast<size_t>(b[5]) << 8) |
                            (static_cast<size_t>(b[6]) << 16) | (static_cast<size_t>(b[7]) << 24);
  if (headerSize > size - 8) {
    params::fail("binary model file's header is " + std::to_string(headerSize) + " bytes, but only " +
                 std::to_string(size - 8) + " follow");
  }
  const size_t end = 8 + headerSize;  // at most size: no overflow
  const size_t padding = (8 - end % 8) % 8;
  if (padding > size - end) params::fail("binary model file ends inside the padding after its header");
  const size_t start = end + padding;
  out->header = data + 8;
  out->headerSize = headerSize;
  out->buffer = b + start;
  out->bufferSize = size - start;
  return true;
}

}  // namespace learnkit
