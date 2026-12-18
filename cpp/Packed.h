// Packed arrays (schema_version 2): a large numeric array written as base64
// of little-endian values inside the JSON, so the file stays strict JSON at
// about half the size, and loads without parsing each number:
//
//   {"packed": "f64", "shape": [3], "base64": "..."}         a list
//   {"packed": "f32", "shape": [2, 4], "base64": "..."}      a matrix, row-major
//
// "packed" is the element type: f64 (float64), f32 (float32) or i32 (int32).
// unpackArrays() replaces each one with what parsing the plain JSON would
// have given (an array of numbers, or an array of rows), so the steps read
// both forms the same way.
//
// Core file: C++17.
#pragma once

#include <string>
#include <vector>

#include "JsonValue.h"

namespace learnkit {

// A binary model file (.lkb, 0.19): "LKB1", the JSON header's length in
// bytes (uint32, little-endian), the header (a learnkit document), zeros to
// a multiple of 8 bytes from the start of the file, then the buffer, to the
// end of the file. In the header's steps, a raw array
//
//   {"raw": "i16", "shape": [rows, columns], "offset": 4096}
//
// stands for the little-endian values in the buffer from `offset` (bytes, a
// multiple of the element size): "raw" is f64, f32, i32, i16 or i8.
struct BinaryFile {
  const char* header = nullptr;
  size_t headerSize = 0;
  const unsigned char* buffer = nullptr;
  size_t bufferSize = 0;
};

// Whether `data` is a binary model file (starts "LKB"); if so, its parts in
// `out`, pointing into `data`. Throws when it starts so but is malformed.
bool readBinaryFile(const char* data, size_t size, BinaryFile* out);

// Replaces every packed array under `v` (objects and arrays, recursively),
// and every raw array with its values from `binary`'s buffer (a raw array
// without one is an error). `path` names `v` in messages ("steps"). Throws
// std::runtime_error naming the field when an array is malformed or its data
// doesn't match its shape.
void unpackArrays(Value& v, const std::string& path, const BinaryFile* binary = nullptr);

// Standard base64 (RFC 4648, with padding). Throws std::invalid_argument on
// anything else.
std::vector<unsigned char> decodeBase64(const std::string& text);

}  // namespace learnkit
