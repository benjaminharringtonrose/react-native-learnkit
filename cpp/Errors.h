// The errors the core throws, by kind, and the stable code each one reaches
// an app with (`error.code` in JS). Every error is a std::runtime_error; the
// subclasses say what an app can do about it. Messages are for people and
// may change; the codes are API.
#pragma once

#include <new>
#include <stdexcept>
#include <string>

namespace learnkit {

// An input value scikit-learn would refuse too (its ValueError): a category
// the encoder never saw, a NaN where the step takes none. Thrown by the step,
// naming the column and the step; the runtime adds the row.
class ValueError : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

// The file names something this runtime doesn't know: a step, a method, a
// task, a feature type, a newer schema_version, a booster objective. A newer
// runtime may read it.
class UnsupportedError : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

// The file's SHA-256 is not the one the app expects.
class HashError : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

// The file could not be opened or read.
class FileError : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

// What the caller passed is wrong whatever the model: thrown while loading,
// where any other error is about the file.
class ArgumentError : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

// Where an error arose: reading a file (load, inspect), or calling a model.
enum class ErrorPhase { Load, Call };

// The code for an error caught in that phase. While loading, an error that
// is none of the kinds above is about the file's contents ("bad_file");
// during a call it is about the call's input ("bad_input").
inline const char* errorCode(const std::exception& e, ErrorPhase phase) {
  if (dynamic_cast<const ValueError*>(&e)) return "value_error";
  if (dynamic_cast<const UnsupportedError*>(&e)) return "unsupported";
  if (dynamic_cast<const HashError*>(&e)) return "hash_mismatch";
  if (dynamic_cast<const FileError*>(&e)) return "io";
  if (dynamic_cast<const ArgumentError*>(&e)) return "bad_input";
  if (!dynamic_cast<const std::runtime_error*>(&e)) return "internal";  // bad_alloc, a logic error
  return phase == ErrorPhase::Load ? "bad_file" : "bad_input";
}

// Throws `e` again with `prefix` in front of its message, as the same kind
// of error, so a message can gain context ("row 3: ", the file's path)
// without losing its code.
[[noreturn]] inline void rethrowWith(const std::string& prefix, const std::exception& e) {
  const std::string message = prefix + e.what();
  if (dynamic_cast<const ValueError*>(&e)) throw ValueError(message);
  if (dynamic_cast<const UnsupportedError*>(&e)) throw UnsupportedError(message);
  if (dynamic_cast<const HashError*>(&e)) throw HashError(message);
  if (dynamic_cast<const FileError*>(&e)) throw FileError(message);
  if (dynamic_cast<const ArgumentError*>(&e)) throw ArgumentError(message);
  throw std::runtime_error(message);
}

}  // namespace learnkit
