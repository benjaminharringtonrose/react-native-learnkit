// SHA-256 (FIPS 180-4), for checking that a model file is the one the app
// expects.
//
// Core file: C++17.
#pragma once

#include <cstddef>
#include <string>

namespace learnkit {

// The SHA-256 of `size` bytes at `data`, as 64 lowercase hex digits.
std::string sha256Hex(const char* data, size_t size);

// Throws std::runtime_error unless `expected` (64 hex digits, either case)
// is the SHA-256 of the bytes. Does nothing when `expected` is empty.
void checkSha256(const char* data, size_t size, const std::string& expected);

}  // namespace learnkit
