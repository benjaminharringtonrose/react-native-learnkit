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

// Replaces every packed array under `v` (objects and arrays, recursively).
// `path` names `v` in messages ("steps"). Throws std::runtime_error naming
// the field when a packed array is malformed or its data doesn't match its
// shape.
void unpackArrays(Value& v, const std::string& path);

// Standard base64 (RFC 4648, with padding). Throws std::invalid_argument on
// anything else.
std::vector<unsigned char> decodeBase64(const std::string& text);

}  // namespace learnkit
