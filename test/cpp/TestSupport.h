// Shared by the core's tests: the counters and check(), loading documents built in the test,
// running rows, comparing outputs. Each test file defines some of the test functions declared
// below; learnkit_test.cpp's main() runs them.
#pragma once

#include <dirent.h>
#include <algorithm>
#include <cctype>
#include <cfloat>
#include <clocale>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "Inference.h"
#include "Inspect.h"
#include "JsonValue.h"
#include "Model.h"
#include "Packed.h"
#include "Sha256.h"
#include "Text.h"

namespace lktest {

using namespace learnkit;

inline int failures = 0;

// `--shard I/N`: this process checks every Nth file from the I-th (fixtures,
// library models, compat files), and only shard 0 runs the other tests. CI
// runs the shards side by side.
inline size_t shardIndex = 0;
inline size_t shardCount = 1;

template <typename T>
std::vector<T> inShard(const std::vector<T>& all) {
  std::vector<T> mine;
  for (size_t i = shardIndex; i < all.size(); i += shardCount) mine.push_back(all[i]);
  return mine;
}

inline int checks = 0;

inline void check(bool cond, const std::string& msg) {
  ++checks;
  if (!cond) {
    ++failures;
    std::printf("  FAIL: %s\n", msg.c_str());
  }
}

inline std::string readFile(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) throw std::runtime_error("cannot read " + path);
  std::stringstream ss;
  ss << in.rdbuf();
  return ss.str();
}

inline std::shared_ptr<Model> load(const std::string& text) {
  return loadModel(text.data(), text.size());
}

// Expects `fn` to throw a std::runtime_error whose message contains `needle`.
inline void throwsWith(const std::function<void()>& fn, const std::string& needle, const std::string& name) {
  try {
    fn();
  } catch (const std::runtime_error& e) {
    const std::string msg = e.what();
    check(msg.find(needle) != std::string::npos, name + ": message '" + msg + "' lacks '" + needle + "'");
    return;
  }
  check(false, name + ": did not throw");
}

// Expects `fn` to throw an error whose stable code (errorCode(), Errors.h)
// in `phase` is `code`.
inline void throwsCode(const std::function<void()>& fn, ErrorPhase phase, const std::string& code,
                       const std::string& name) {
  try {
    fn();
  } catch (const std::exception& e) {
    const std::string got = errorCode(e, phase);
    check(got == code, name + ": code '" + got + "', not '" + code + "' (" + e.what() + ")");
    return;
  }
  check(false, name + ": did not throw");
}

// A valid document with one part swapped out, for the error tests.
inline std::string doc(const std::string& header = "\"format\": \"learnkit\", \"schema_version\": 1",
                const std::string& features = "[{\"name\": \"x\", \"type\": \"number\"}]",
                const std::string& steps = "[{\"type\": \"LinearRegression\", \"coef\": [2], \"intercept\": 1}]",
                const std::string& output = "{\"task\": \"regression\", \"methods\": [\"predict\"]}",
                const std::string& extra = "") {
  return "{" + header +
         ", \"exporter_version\": \"0.0.1\", \"sklearn_version\": \"1.10.0\", \"input\": {\"features\": " + features +
         "}, \"steps\": " + steps + ", \"output\": " + output + extra + "}";
}

inline const std::string kHeader = "\"format\": \"learnkit\", \"schema_version\": 1";

// A model of one or more steps over features x0..x{n-1}.
inline std::shared_ptr<Model> pipeline(size_t numFeatures, const std::string& steps, const std::string& output) {
  std::string features = "[";
  for (size_t i = 0; i < numFeatures; ++i) {
    features += std::string(i ? ", " : "") + "{\"name\": \"x" + std::to_string(i) + "\", \"type\": \"number\"}";
  }
  return load(doc(kHeader, features + "]", steps, output));
}

inline std::vector<double> runRows(const Model& m, Method method, const std::vector<double>& X) {
  const size_t rows = X.size() / inputWidth(m, method);
  std::vector<double> out(rows * outputWidth(m, method));
  run(m, method, X.data(), rows, out.data());
  return out;
}

inline bool sameBits(const std::vector<double>& a, const std::vector<double>& b) {
  return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(double)) == 0);
}

inline bool sameValues(const std::vector<double>& a, const std::vector<double>& b) {
  if (a.size() != b.size()) return false;
  for (size_t i = 0; i < a.size(); ++i) {
    if (!(a[i] == b[i] || (std::isnan(a[i]) && std::isnan(b[i])))) return false;
  }
  return true;
}

inline const double nan = std::nan("");

inline bool same(const std::vector<std::string>& a, const std::vector<std::string>& b) {
  return a == b;
}

inline const std::string kTransform = "{\"task\": \"transform\", \"methods\": [\"transform\"]}";

// A model over features given as {"name", "type"} pairs.
inline std::shared_ptr<Model> withFeatures(const std::vector<std::pair<std::string, std::string>>& features,
                                    const std::string& steps, const std::string& output) {
  std::string f = "[";
  for (size_t i = 0; i < features.size(); ++i) {
    f += std::string(i ? ", " : "") + "{\"name\": \"" + features[i].first + "\", \"type\": \"" + features[i].second +
         "\"}";
  }
  return load(doc(kHeader, f + "]", steps, output));
}

inline bool nearValues(const std::vector<double>& a, const std::vector<double>& b, double tol = 1e-12) {
  if (a.size() != b.size()) return false;
  for (size_t i = 0; i < a.size(); ++i) {
    if (!(std::fabs(a[i] - b[i]) <= tol * (1 + std::fabs(b[i])))) return false;
  }
  return true;
}

// The test functions, one area per file.
// format_test.cpp
void testJson();
void testValidFiles(const std::string& dir);
void testFiles(const std::string& dir);
void testErrors();
void testIntegrity();
void testInspect();
void testPacked();
void testBinaryFiles();
// steps_test.cpp
void testSteps();
void testInverse();
void testCategories();
void testRunErrors();
void testV014Steps();
void testMultilabel();
void testOutputCode();
void testPreprocessing16();
void testScore20();
// trees_test.cpp
void testTrees();
// ensembles_test.cpp
void testMultiOutputClassifier();
void testChains();
// projections_test.cpp
void testProjections17();
void testKernels17();
void testSolvers18();
void testProbabilistic19();
void testGaussianProcess19();
// text_test.cpp
void testText(const std::string& formatDir);
void testFeatureHasher();
void testHashing();
void testVectorizer();
void testTfidf();
// neighbors_test.cpp
void testNeighbors();
void testLocalOutlierFactor();
// svm_mlp_test.cpp
void testSvm();
void testMlp();
// boosters_test.cpp
void testBoosters();
void testCatBoost();
void testBoosters20();
void testNativeModels();
void testXGBoostLinear();
// fixtures_test.cpp
void testFixtures(const std::string& dir, bool generated);
void testLibrary(const std::string& dir, bool otherPlatform);
void testCompat(const std::string& dir);

}  // namespace lktest
