// The WebAssembly build's interface: a few C functions over the core, which
// src/web/ (the package's web entry) wraps into the same NativeLearnkit and
// NativeLearnkitModel objects the JSI bindings install on iOS and Android.
//
// Plain C types only. Models are numbered handles; strings come back as
// pointers to NUL-terminated UTF-8 that stays valid until the next call; a
// function that fails returns 0 (or a null pointer) and lk_error() says why,
// without the "[react-native-learnkit] " prefix, which the TypeScript adds.
// Everything here runs on one thread: a Web Worker has a module of its own.
//
// Built only by scripts/build-wasm.sh (Emscripten), so it lives outside cpp/,
// which the iOS and Android builds compile whole. C++17.
#include <emscripten/emscripten.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <map>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "../cpp/Inference.h"
#include "../cpp/Inspect.h"
#include "../cpp/Model.h"

#pragma clang fp contract(off)

namespace {

using namespace learnkit;

// package.json's "version", passed in by scripts/build-wasm.sh.
#ifndef LEARNKIT_VERSION
#error "build with scripts/build-wasm.sh, which defines LEARNKIT_VERSION"
#endif
constexpr const char* kVersion = LEARNKIT_VERSION;

std::string g_error;
const char* g_code = "internal";  // the stable code of g_error (docs/errors.md)

void setError(const std::string& message, const char* code) {
  g_error = message;
  g_code = code;
}

void setError(const std::exception& e, ErrorPhase phase) {
  setError(e.what(), errorCode(e, phase));
}
std::string g_text;  // the last string handed out
std::vector<double> g_packed;  // a ragged method's rows from the last lk_run
std::map<int, std::shared_ptr<Model>> g_models;
int g_next = 1;

// The methods, numbered as src/web/ numbers them.
constexpr Method kMethods[] = {Method::Predict,      Method::PredictProba, Method::DecisionFunction, Method::Transform,
                               Method::ScoreSamples, Method::Apply,        Method::PredictLogProba,
                               Method::InverseTransform, Method::DecisionPath,
                               Method::KNeighbors, Method::RadiusNeighbors, Method::StagedPredict,
                               Method::StagedPredictProba, Method::StagedDecisionFunction, Method::PredictJointLogProba,
                               Method::PredictStd, Method::PredictCov, Method::Mahalanobis};

const char* give(std::string s) {
  g_text = std::move(s);
  return g_text.c_str();
}

// JSON text for a string, a number (null for NaN; the TypeScript reads it
// back as NaN) and arrays of strings.
std::string quote(const std::string& s) {
  std::string out = "\"";
  for (unsigned char c : s) {
    switch (c) {
      case '"':
        out += "\\\"";
        break;
      case '\\':
        out += "\\\\";
        break;
      case '\n':
        out += "\\n";
        break;
      case '\r':
        out += "\\r";
        break;
      case '\t':
        out += "\\t";
        break;
      default:
        if (c < 0x20) {
          char buf[8];
          std::snprintf(buf, sizeof buf, "\\u%04x", c);
          out += buf;
        } else {
          out += static_cast<char>(c);
        }
    }
  }
  return out + "\"";
}

std::string number(double v) {
  if (std::isnan(v) || std::isinf(v)) return "null";
  char buf[32];
  std::snprintf(buf, sizeof buf, "%.17g", v);
  return buf;
}

std::string strings(const std::vector<std::string>& items) {
  std::string out = "[";
  for (size_t i = 0; i < items.size(); ++i) out += (i ? "," : "") + quote(items[i]);
  return out + "]";
}

std::string label(const Label& c) {
  if (c.isBool) return c.number != 0 ? "true" : "false";
  return c.isNumber ? number(c.number) : quote(c.text);
}

Model* model(int handle) {
  auto it = g_models.find(handle);
  return it == g_models.end() ? nullptr : it->second.get();
}

// What the JSI host object's properties give, as one JSON object.
std::string info(const Model& m) {
  std::vector<std::string> names, types, optional;
  std::string categories = "{";
  bool first = true;
  for (const auto& f : m.features) {
    names.push_back(f.name);
    types.push_back(featureTypeName(f.type));
    if (f.optional) optional.push_back(f.name);
    if (f.type == FeatureType::Category) {
      categories += (first ? "" : ",") + quote(f.name) + ":" + strings(f.categories);
      first = false;
    }
  }
  categories += "}";
  std::vector<std::string> steps;
  for (const auto& s : m.steps) steps.push_back(s.type);
  std::string o = "{";
  o += "\"schemaVersion\":" + std::to_string(m.schemaVersion);
  o += ",\"exporterVersion\":" + quote(m.exporterVersion);
  o += ",\"sklearnVersion\":" + quote(m.sklearnVersion);
  o += ",\"task\":" + quote(taskName(m.task));
  o += ",\"hasSample\":" + std::string(m.hasSample ? "true" : "false");
  if (!m.metadata.empty()) o += ",\"metadata\":" + m.metadata;
  o += ",\"targets\":" + std::to_string(m.targets);
  o += ",\"methods\":" + strings(m.methods);
  o += ",\"featureNames\":" + strings(names);
  o += ",\"featureTypes\":" + strings(types);
  o += ",\"featureCategories\":" + categories;
  o += ",\"optionalFeatures\":" + strings(optional);
  if (supports(m, Method::Transform)) {
    std::vector<std::string> kinds;
    for (ColumnKind k : transformKinds(m)) {
      kinds.push_back(k == ColumnKind::String   ? "category"
                      : k == ColumnKind::Text   ? "text"
                      : k == ColumnKind::Hashed ? "hashed"
                                                : "number");
    }
    o += ",\"featureNamesOut\":" + strings(transformNames(m));
    o += ",\"featureTypesOut\":" + strings(kinds);
  }
  o += ",\"steps\":" + strings(steps);
  if (m.task == Task::Classification) {
    auto labels = [](const std::vector<Label>& classes) {
      std::string s = "[";
      for (size_t i = 0; i < classes.size(); ++i) s += (i ? "," : "") + label(classes[i]);
      return s + "]";
    };
    if (m.outputClasses.empty()) {
      o += ",\"classes\":" + labels(m.classes);
    } else {  // a classifier with several outputs: an array of classes per output
      o += ",\"outputClasses\":[";
      for (size_t k = 0; k < m.outputClasses.size(); ++k) o += (k ? "," : "") + labels(m.outputClasses[k]);
      o += "]";
    }
  }
  if (!m.outputNames.empty()) {
    std::string names = "[";
    for (size_t k = 0; k < m.outputNames.size(); ++k) names += (k ? "," : "") + label(m.outputNames[k]);
    o += ",\"outputNames\":" + names + "]";
  }
  return o + "}";
}

// A classifier's predict reports class indices; selfTest shows the labels.
std::string selfTestValue(const Model& m, const SelfTestFailure& f, double v) {
  if (f.method == "predict" && m.task == Task::Classification) {
    const auto i = static_cast<size_t>(v);
    const auto& classes = m.outputClasses.empty() ? m.classes : m.outputClasses[f.column];
    if (i < classes.size()) return label(classes[i]);
  }
  return number(v);
}

std::string selfTestJson(const Model& m, const SelfTestResult& r) {
  std::string o = "{\"passed\":" + std::string(r.passed ? "true" : "false");
  o += ",\"rows\":" + std::to_string(r.rows);
  o += ",\"values\":" + std::to_string(r.values);
  o += ",\"methods\":" + strings(r.methods);
  o += ",\"failureCount\":" + std::to_string(r.failureCount);
  o += ",\"failures\":[";
  for (size_t i = 0; i < r.failures.size(); ++i) {
    const SelfTestFailure& f = r.failures[i];
    o += (i ? ",{" : "{") + std::string("\"method\":") + quote(f.method);
    o += ",\"row\":" + std::to_string(f.row) + ",\"column\":" + std::to_string(f.column);
    o += ",\"expected\":" + selfTestValue(m, f, f.expected);
    o += ",\"actual\":" + selfTestValue(m, f, f.actual) + "}";
  }
  return o + "]}";
}

std::string infoJson(const ModelInfo& info) {
  std::string o = "{\"bytes\":" + std::to_string(info.bytes);
  o += ",\"schemaVersion\":" + std::to_string(info.schemaVersion);
  o += ",\"exporterVersion\":" + quote(info.exporterVersion);
  o += ",\"sklearnVersion\":" + quote(info.sklearnVersion);
  o += ",\"task\":" + quote(info.task);
  o += ",\"methods\":" + strings(info.methods);
  o += ",\"steps\":" + strings(info.steps);
  o += ",\"unsupportedSteps\":" + strings(info.unsupportedSteps);
  o += ",\"numFeatures\":" + std::to_string(info.numFeatures);
  o += ",\"hasSample\":" + std::string(info.hasSample ? "true" : "false");
  if (!info.metadata.empty()) o += ",\"metadata\":" + info.metadata;
  o += ",\"supported\":" + std::string(info.supported() ? "true" : "false");
  o += ",\"problems\":" + strings(info.problems);
  return o + "}";
}

}  // namespace

extern "C" {

EMSCRIPTEN_KEEPALIVE const char* lk_error() { return g_error.c_str(); }

// The last error's code ("bad_file", "value_error", ...).
EMSCRIPTEN_KEEPALIVE const char* lk_error_code() { return g_code; }

EMSCRIPTEN_KEEPALIVE const char* lk_version() { return kVersion; }

EMSCRIPTEN_KEEPALIVE int lk_schema_version() { return kSchemaVersion; }

EMSCRIPTEN_KEEPALIVE const char* lk_supported_steps() { return give(strings(supportedSteps())); }

// Loads a model from its bytes. `sha256` is empty for none; `ranged` says
// whether [begin, end] is an iterationRange. Returns a handle, or 0.
EMSCRIPTEN_KEEPALIVE int lk_load(const char* data, size_t size, const char* sha256, int ranged, double begin,
                                 double end) {
  try {
    std::shared_ptr<Model> m = loadModel(data, size, sha256 ? sha256 : "");
    if (ranged) keepIterations(*m, begin, end);
    const int handle = g_next++;
    g_models[handle] = std::move(m);
    return handle;
  } catch (const std::exception& e) {
    setError(e, ErrorPhase::Load);
    return 0;
  }
}

EMSCRIPTEN_KEEPALIVE void lk_free(int handle) { g_models.erase(handle); }

// The model's properties as JSON, or null.
EMSCRIPTEN_KEEPALIVE const char* lk_info(int handle) {
  const Model* m = model(handle);
  if (!m) {
    setError("model has been disposed", "disposed");
    return nullptr;
  }
  return give(info(*m));
}

// Values per row `method` writes, or -1 (and lk_error) when the model
// doesn't have it.
EMSCRIPTEN_KEEPALIVE int lk_width(int handle, int method) {
  const Model* m = model(handle);
  if (!m) {
    setError("model has been disposed", "disposed");
    return -1;
  }
  if (method < 0 || method >= static_cast<int>(sizeof kMethods / sizeof kMethods[0])) {
    setError("no such method", "no_method");
    return -1;
  }
  const Method which = kMethods[method];
  if (!supports(*m, which)) {
    std::string list;
    for (const auto& name : m->methods) list += (list.empty() ? "" : ", ") + name;
    setError(std::string("this model has no ") + methodName(which) + " (it supports: " + list + ")", "no_method");
    return -1;
  }
  return static_cast<int>(outputWidth(*m, which));
}

// Whether `method`'s rows have lengths of their own (radius_neighbors) or
// pair the rows (predict_cov): lk_run then leaves them for lk_packed()
// rather than writing `out`.
EMSCRIPTEN_KEEPALIVE int lk_ragged(int method) {
  return method >= 0 && method < static_cast<int>(sizeof kMethods / sizeof kMethods[0]) && isPacked(kMethods[method])
             ? 1
             : 0;
}

// A packed method's output from the last lk_run: radius_neighbors' rows,
// one after another, each [count, distances, indices]; predict_cov's
// rows x rows x targets. Valid until the next lk_run.
EMSCRIPTEN_KEEPALIVE const double* lk_packed() { return g_packed.data(); }
EMSCRIPTEN_KEEPALIVE size_t lk_packed_size() { return g_packed.size(); }

// Runs `method` over `rows` rows of X into `out` (rows * lk_width values).
// In X, a category or text feature's cell holds an index into the call's
// strings (`count` of them, `lengths[i]` bytes each, one after another in
// `text`), NaN for missing, or -1 where a row leaves out an optional
// feature (a string the model doesn't know); X is rewritten in place. inverse_transform's
// X holds transform's output columns (numbers). A transform or
// inverse_transform with category columns writes, in those columns, an
// index into the strings lk_result_strings() then gives. Returns 1, or 0
// (and lk_error).
EMSCRIPTEN_KEEPALIVE int lk_run(int handle, int method, double* X, size_t rows, const char* text,
                                const uint32_t* lengths, size_t count, double* out) {
  g_text = "[]";
  try {
    if (lk_width(handle, method) < 0) return 0;
    const Model& m = *model(handle);
    const Method which = kMethods[method];
    RowStrings rowStrings(m.strings);
    if (count > 0 && which != Method::InverseTransform) {
      std::vector<double> ids(count);
      size_t at = 0;
      for (size_t i = 0; i < count; ++i) {
        ids[i] = rowStrings.id(std::string(text + at, lengths[i]));
        at += lengths[i];
      }
      const size_t nf = m.numFeatures();
      for (size_t j = 0; j < nf; ++j) {
        if (m.features[j].type == FeatureType::Number) continue;
        for (size_t r = 0; r < rows; ++r) {
          double& v = X[r * nf + j];
          if (std::isnan(v)) continue;
          if (v == kUnknownString && m.features[j].optional) continue;
          const auto i = static_cast<size_t>(v);
          if (!(v >= 0) || i >= count) throw std::runtime_error("bad string index");
          v = ids[i];
        }
      }
    }
    if (isPacked(which)) {
      // Rows of their own lengths, or pairs of rows: lk_packed() and
      // lk_packed_size() give them; `out` isn't written.
      g_packed = rows > 0 ? runPacked(m, which, X, rows, &rowStrings) : std::vector<double>();
      return 1;
    }
    if (rows > 0) run(m, which, X, rows, out, &rowStrings);
    if (which == Method::Transform || which == Method::InverseTransform) {
      std::vector<ColumnKind> kinds;
      if (which == Method::Transform) {
        kinds = transformKinds(m);
      } else {
        for (const auto& f : m.features) {
          kinds.push_back(f.type == FeatureType::Number ? ColumnKind::Number : ColumnKind::String);
        }
      }
      const size_t width = kinds.size();
      std::vector<std::string> outStrings;
      std::unordered_map<double, double> index;
      for (size_t r = 0; r < rows; ++r) {
        for (size_t j = 0; j < width; ++j) {
          if (kinds[j] == ColumnKind::Number) continue;
          double& v = out[r * width + j];
          if (std::isnan(v)) continue;
          auto it = index.find(v);
          if (it == index.end()) {
            const std::string* s = rowStrings.text(v);
            it = index.emplace(v, static_cast<double>(outStrings.size())).first;
            outStrings.push_back(s ? *s : std::string());
          }
          v = it->second;
        }
      }
      g_text = strings(outStrings);
    }
    return 1;
  } catch (const std::exception& e) {
    setError(e, ErrorPhase::Call);
    return 0;
  }
}

// score (0.20) over `rows` rows of X (strings as lk_run takes them), with
// y (rows * targets values; a classifier's class indices, -1 for a label it
// doesn't know) and weights (rows values), either null. Writes the score to
// `out` and returns 1, or 0 (and lk_error).
EMSCRIPTEN_KEEPALIVE int lk_score(int handle, double* X, size_t rows, const char* text, const uint32_t* lengths,
                                  size_t count, const double* y, const double* weights, double* out) {
  try {
    const Model* m = model(handle);
    if (!m) throw std::runtime_error("model has been disposed");
    RowStrings rowStrings(m->strings);
    if (count > 0) {
      std::vector<double> ids(count);
      size_t at = 0;
      for (size_t i = 0; i < count; ++i) {
        ids[i] = rowStrings.id(std::string(text + at, lengths[i]));
        at += lengths[i];
      }
      const size_t nf = m->numFeatures();
      for (size_t j = 0; j < nf; ++j) {
        if (m->features[j].type == FeatureType::Number) continue;
        for (size_t r = 0; r < rows; ++r) {
          double& v = X[r * nf + j];
          if (std::isnan(v)) continue;
          if (v == kUnknownString && m->features[j].optional) continue;
          const auto i = static_cast<size_t>(v);
          if (!(v >= 0) || i >= count) throw std::runtime_error("bad string index");
          v = ids[i];
        }
      }
    }
    *out = score(*m, X, rows, y, weights, &rowStrings);
    return 1;
  } catch (const std::exception& e) {
    setError(e, ErrorPhase::Call);
    return 0;
  }
}

// Whether score takes y (1), and sample weights (2): a bit each; -1 (and
// lk_error) when the model has no score.
EMSCRIPTEN_KEEPALIVE int lk_score_takes(int handle) {
  const Model* m = model(handle);
  if (!m) {
    setError("model has been disposed", "disposed");
    return -1;
  }
  if (m->score == ScoreKind::None) {
    std::string list;
    for (const auto& name : m->methods) list += (list.empty() ? "" : ", ") + name;
    setError("this model has no score (it supports: " + list + ")", "no_method");
    return -1;
  }
  return (scoreTakesTargets(*m) ? 1 : 0) | (scoreTakesWeights(*m) ? 2 : 0);
}

// The strings a transform's (or inverse_transform's) category columns
// index, as a JSON array.
EMSCRIPTEN_KEEPALIVE const char* lk_result_strings() { return g_text.c_str(); }

EMSCRIPTEN_KEEPALIVE const char* lk_self_test(int handle) {
  const Model* m = model(handle);
  if (!m) {
    setError("model has been disposed", "disposed");
    return nullptr;
  }
  try {
    return give(selfTestJson(*m, selfTest(*m)));
  } catch (const std::exception& e) {
    setError(e, ErrorPhase::Call);
    return nullptr;
  }
}

EMSCRIPTEN_KEEPALIVE const char* lk_inspect(const char* data, size_t size) {
  try {
    return give(infoJson(inspectModel(data, size)));
  } catch (const std::exception& e) {
    setError(e, ErrorPhase::Load);
    return nullptr;
  }
}

}  // extern "C"
