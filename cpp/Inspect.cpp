// Core file: C++17.
#include "Inspect.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <exception>
#include <set>
#include <unordered_set>

#include "JsonValue.h"
#include "Model.h"
#include "Packed.h"

namespace learnkit {

namespace {

constexpr int kMaxDepth = 256;  // as the parser

// Walks JSON without building it. Every function returns false on malformed
// input (with `error` set) rather than throwing, and never reads past `end`.
class Scanner {
 public:
  bool lastHasStd = false;  // the last top-level step has a "std" object
  // The last top-level step's "scoring" (LogisticRegressionCV's own) and
  // "power" (a GLM's), when not null: score depends on them (0.20).
  bool lastHasScoring = false;
  bool lastHasPower = false;
  // The last top-level step is a CatBoost model with loss RMSEWithUncertainty
  // (0.22): no score, as its second output is a variance.
  bool lastUncertain = false;
  // The last top-level step has a "score_samples" object (PCA,
  // FactorAnalysis; 0.22).
  bool lastHasScoreSamples = false;
  Scanner(const char* data, size_t size) : start_(data), p_(data), end_(data + size) {}

  std::string error;

  void ws() {
    while (p_ < end_ && (*p_ == ' ' || *p_ == '\t' || *p_ == '\n' || *p_ == '\r')) ++p_;
  }
  bool atEnd() {
    ws();
    return p_ == end_;
  }
  bool peek(char c) {
    ws();
    return p_ < end_ && *p_ == c;
  }
  bool expect(char c) {
    ws();
    if (p_ < end_ && *p_ == c) {
      ++p_;
      return true;
    }
    return bad(std::string("expected '") + c + "'");
  }
  const char* position() const { return p_; }

  // Past the string at p_ (which starts with '"'), without decoding it.
  bool skipString() {
    ++p_;
    while (true) {
      const void* q = std::memchr(p_, '"', static_cast<size_t>(end_ - p_));
      if (!q) {
        p_ = end_;
        return bad("unterminated string");
      }
      const char* quote = static_cast<const char*>(q);
      size_t slashes = 0;
      while (quote - slashes > p_ && quote[-1 - static_cast<std::ptrdiff_t>(slashes)] == '\\') ++slashes;
      p_ = quote + 1;
      if (slashes % 2 == 0) return true;
    }
  }

  static bool isDelimiter(char c) {
    return c == ',' || c == ']' || c == '}' || c == '[' || c == '{' || c == '"' || c == ' ' || c == '\t' || c == '\n' ||
           c == '\r';
  }

  // A string; decoded into `out` when given (escapes included).
  bool string(std::string* out) {
    if (!expect('"')) return false;
    while (p_ < end_ && *p_ != '"') {
      char c = *p_++;  // control characters too, as the parser takes them
      if (c != '\\') {
        if (out) *out += c;
        continue;
      }
      if (p_ == end_) break;
      c = *p_++;
      if (c == 'u') {
        if (end_ - p_ < 4) return bad("bad \\u escape");
        unsigned code = 0;
        for (int i = 0; i < 4; ++i) {
          const int d = hex(*p_++);
          if (d < 0) return bad("bad \\u escape");
          code = code * 16 + static_cast<unsigned>(d);
        }
        if (out) appendUtf8(code, *out);  // a step type is ASCII; a lone surrogate is kept as is
        continue;
      }
      const char* simple = "\"\\/bfnrt";
      const char* mapped = "\"\\/\b\f\n\r\t";
      const char* at = c ? std::strchr(simple, c) : nullptr;
      if (!at) return bad("bad escape in a string");
      if (out) *out += mapped[at - simple];
    }
    if (p_ == end_) return bad("unterminated string");
    ++p_;
    return true;
  }

  // Skips any value. Only brackets and strings are tracked, without
  // checking the rest: a file the loader accepts is valid JSON, so this
  // can't misread one, and it is what keeps inspecting cheap.
  bool value(int) {
    ws();
    if (p_ == end_) return bad("unexpected end");
    char c = *p_;
    if (c == '"') return skipString();
    if (c == '[' || c == '{') {
      size_t depth = 0;
      while (p_ < end_) {
        c = *p_;
        if (c == '"') {
          if (!skipString()) return false;
          continue;
        }
        if (c == '[' || c == '{') {
          ++depth;
        } else if ((c == ']' || c == '}') && --depth == 0) {
          ++p_;
          return true;
        }
        ++p_;
      }
      return bad("unexpected end");
    }
    // A number or a literal: checked by the parser when a field is read.
    const char* begin = p_;
    while (p_ < end_ && !isDelimiter(*p_)) ++p_;
    return p_ > begin || bad("expected a value");
  }

  // A list of steps, as the loader reads one: the type of each step (in
  // `top`, when given) and of the steps nested in them (all in `all`).
  bool stepList(int depth, std::vector<std::string>& all, std::vector<std::string>* top) {
    if (!peek('[')) return value(depth);
    ++p_;
    if (peek(']')) return ++p_, true;
    do {
      if (depth > kMaxDepth) return bad("document nested too deeply");
      if (peek('{')) {
        std::string type;
        std::vector<std::string> nested;
        if (!stepObject(depth + 1, &type, nested)) return false;
        all.push_back(type);
        if (top) {
          top->push_back(type);
          lastHasStd = sawStd_;
          lastHasScoring = sawScoring_;
          lastHasPower = sawPower_;
          lastUncertain = sawUncertain_;
          lastHasScoreSamples = sawScoreSamples_;
        }
        all.insert(all.end(), nested.begin(), nested.end());
      } else if (!value(depth + 1)) {
        return false;
      }
    } while (comma());
    return expect(']');
  }

  // One step object. Its nested steps depend on its type, which may come
  // after them, so each candidate key's steps are kept until the end. Only
  // the first of a repeated key counts, as in the loader.
  bool stepObject(int depth, std::string* type, std::vector<std::string>& nested) {
    if (depth > kMaxDepth) return bad("document nested too deeply");
    if (!expect('{')) return false;
    std::vector<std::pair<std::string, std::vector<std::string>>> candidates;
    std::set<std::string> keys;
    bool typed = false;
    sawStd_ = false;
    sawScoring_ = false;
    sawPower_ = false;
    sawUncertain_ = false;
    sawScoreSamples_ = false;
    bool std = false, scoring = false, power = false, uncertain = false, scoreSamples = false;
    if (!peek('}')) {
      do {
        std::string key;
        if (!string(&key) || !expect(':')) return false;
        const bool first = keys.insert(key).second;
        if (first && key == "type" && peek('"')) {
          if (!string(type)) return false;
          typed = true;
          continue;
        }
        const bool members = key == "transformers" || key == "estimators" || key == "calibrated";
        const bool one = key == "final_estimator" || key == "regressor";
        if (first && (members || one || key == "preprocessor")) {
          candidates.emplace_back(key, std::vector<std::string>());
          auto& found = candidates.back().second;
          const bool ok = key == "preprocessor" ? stepsIn(depth + 1, "transformers", true, found)
                                                : stepsIn(depth + 1, "steps", members, found);
          if (!ok) return false;
          continue;
        }
        // A linear regressor's predict(return_std=True) (0.19), when the
        // file has it.
        if (first && key == "std" && !peek('n')) std = true;
        if (first && key == "scoring" && !peek('n')) scoring = true;
        if (first && key == "power" && !peek('n')) power = true;
        if (first && key == "score_samples" && !peek('n')) scoreSamples = true;
        if (first && key == "loss" && peek('"')) {
          std::string loss;
          if (!string(&loss)) return false;
          uncertain = loss == "RMSEWithUncertainty";
          continue;
        }
        if (!value(depth + 1)) return false;
      } while (comma());
    }
    if (!expect('}')) return false;
    sawStd_ = std;
    sawScoring_ = scoring;
    sawPower_ = power;
    sawUncertain_ = uncertain;
    sawScoreSamples_ = scoreSamples;
    if (!typed) type->clear();
    for (auto& [key, found] : candidates) {
      if (readsNested(*type, key)) nested.insert(nested.end(), found.begin(), found.end());
    }
    return true;
  }

  // With `list`, an array of objects; without, one object. In each, the
  // steps under `key`; for a preprocessor (`key` "transformers"), the
  // transformers' steps.
  bool stepsIn(int depth, const char* key, bool list, std::vector<std::string>& found) {
    if (depth > kMaxDepth) return bad("document nested too deeply");
    if (list) {
      if (!peek('[')) return value(depth);
      ++p_;
      if (peek(']')) return ++p_, true;
      do {
        if (!memberObject(depth + 1, key, found)) return false;
      } while (comma());
      return expect(']');
    }
    return memberObject(depth, key, found);
  }

  bool memberObject(int depth, const char* key, std::vector<std::string>& found) {
    if (depth > kMaxDepth) return bad("document nested too deeply");
    if (!peek('{')) return value(depth);
    ++p_;
    std::set<std::string> keys;
    if (!peek('}')) {
      do {
        std::string name;
        if (!string(&name) || !expect(':')) return false;
        const bool first = keys.insert(name).second;
        bool ok;
        if (first && name == key && std::strcmp(key, "transformers") == 0) {
          ok = stepsIn(depth + 1, "steps", true, found);  // a preprocessor's transformers
        } else if (first && name == key) {
          ok = stepList(depth + 1, found, nullptr);
        } else {
          ok = value(depth + 1);
        }
        if (!ok) return false;
      } while (comma());
    }
    return expect('}');
  }

  // Whether a step of `type` reads nested steps from `key`.
  static bool readsNested(const std::string& type, const std::string& key) {
    if (key == "preprocessor") return isEstimatorStep(type);
    if (key == "transformers") return type == "ColumnTransformer";
    if (key == "final_estimator") return type == "StackingClassifier" || type == "StackingRegressor";
    if (key == "calibrated") return type == "CalibratedClassifierCV";
    if (key == "regressor") return type == "TransformedTargetRegressor";
    return type == "VotingClassifier" || type == "VotingRegressor" || type == "StackingClassifier" ||
           type == "StackingRegressor" || type == "OneVsRestClassifier" || type == "OneVsOneClassifier" ||
           type == "MultiOutputRegressor";  // "estimators"
  }

  bool comma() {
    ws();
    if (p_ < end_ && *p_ == ',') {
      ++p_;
      return true;
    }
    return false;
  }

 private:
  bool sawStd_ = false;
  bool sawScoring_ = false;
  bool sawPower_ = false;
  bool sawUncertain_ = false;
  bool sawScoreSamples_ = false;
  bool bad(const std::string& what) {
    if (error.empty()) error = what + " at byte " + std::to_string(p_ - start_);
    return false;
  }
  static int hex(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
  }
  static void appendUtf8(unsigned c, std::string& out) {
    if (c < 0x80) {
      out += static_cast<char>(c);
    } else if (c < 0x800) {
      out += static_cast<char>(0xc0 | (c >> 6));
      out += static_cast<char>(0x80 | (c & 0x3f));
    } else {
      out += static_cast<char>(0xe0 | (c >> 12));
      out += static_cast<char>(0x80 | ((c >> 6) & 0x3f));
      out += static_cast<char>(0x80 | (c & 0x3f));
    }
  }

  const char* start_;
  const char* p_;
  const char* end_;
};

// Parses a small field's text; nullptr (with a problem noted) if it isn't JSON.
bool parseField(const std::string& name, const char* begin, const char* end, Value& out, ModelInfo& info) {
  try {
    out = parseJson(begin, static_cast<size_t>(end - begin));
    return true;
  } catch (const std::exception& e) {
    info.problems.push_back("'" + name + "' is not valid JSON: " + e.what());
    return false;
  }
}

bool knownTask(const std::string& t) {
  for (Task k : {Task::Classification, Task::Regression, Task::AnomalyDetection, Task::Transform, Task::Clustering,
                 Task::Neighbors, Task::Density, Task::Covariance}) {
    if (t == taskName(k)) return true;
  }
  return false;
}

}  // namespace

namespace {

// A library's own model file has no learnkit header to skim: it is loaded
// whole, and described from what loads.
ModelInfo inspectLibraryModel(const char* data, size_t size) {
  ModelInfo info;
  info.bytes = size;
  try {
    const auto m = loadModel(data, size);
    info.schemaVersion = m->schemaVersion;
    info.exporterVersion = m->exporterVersion;
    info.sklearnVersion = m->sklearnVersion;
    info.task = taskName(m->task);
    info.methods = m->methods;
    for (const auto& s : m->steps) info.steps.push_back(s.type);
    info.numFeatures = m->numFeatures();
    info.hasSample = m->hasSample;
    info.metadata = m->metadata;
  } catch (const std::exception& e) {
    info.problems.push_back(e.what());
  }
  return info;
}

}  // namespace

ModelInfo inspectModel(const char* data, size_t size) {
  if (libraryFormat(data, size) != LibraryFormat::None) return inspectLibraryModel(data, size);
  ModelInfo info;
  info.bytes = size;
  // A binary file (.lkb): its JSON header, which holds everything inspected.
  BinaryFile binary;
  try {
    if (readBinaryFile(data, size, &binary)) {
      data = binary.header;
      size = binary.headerSize;
    }
  } catch (const std::exception& e) {
    info.problems.push_back(e.what());
    return info;
  }
  // A UTF-8 byte order mark, which the loader skips too.
  const auto* bytes = reinterpret_cast<const unsigned char*>(data);
  const size_t bom = size >= 3 && bytes[0] == 0xEF && bytes[1] == 0xBB && bytes[2] == 0xBF ? 3 : 0;
  Scanner scan(data + bom, size - bom);
  bool scanStd = false, scanScoring = false, scanPower = false, scanUncertain = false, scanScoreSamples = false;
  bool sawFormat = false, sawSteps = false, sawOutput = false;
  std::set<std::string> keys;  // a repeated key is skipped: the loader reads the first
  std::vector<std::string> allTypes;

  const auto readHeader = [&](const std::string& key, const char* begin, const char* end) {
    Value v;
    if (!parseField(key, begin, end, v, info)) return;
    if (key == "format") {
      sawFormat = v.isString() && v.string() == "learnkit";
    } else if (key == "schema_version") {
      if (v.type() == Value::Type::Number && v.number() >= 1 && v.number() == std::floor(v.number())) {
        info.schemaVersion = v.number() > 1e9 ? 1000000000 : static_cast<int>(v.number());
      }
    } else if (key == "exporter_version" && v.isString()) {
      info.exporterVersion = v.string();
    } else if (key == "sklearn_version" && v.isString()) {
      info.sklearnVersion = v.string();
    } else if (key == "metadata" && v.isObject()) {
      info.metadata = toJson(v);
    } else if (key == "input" && v.isObject()) {
      const Value* features = v.find("features");
      if (features && features->isArray()) info.numFeatures = features->size();
    } else if (key == "output" && v.isObject()) {
      sawOutput = true;
      const Value* task = v.find("task");
      if (task && task->isString()) info.task = task->string();
      const Value* methods = v.find("methods");
      if (methods && methods->type() == Value::Type::Array) {
        for (size_t i = 0; i < methods->size(); ++i) {
          if (methods->at(i).isString()) info.methods.push_back(methods->at(i).string());
        }
      }
    }
  };

  bool ok = scan.expect('{');
  if (ok && !scan.peek('}')) {
    do {
      std::string key;
      if (!(ok = scan.string(&key) && scan.expect(':'))) break;
      const bool first = keys.insert(key).second;
      if (key == "steps" && first) {
        sawSteps = true;
        ok = scan.stepList(1, allTypes, &info.steps);
        scanStd = scan.lastHasStd;
        scanScoring = scan.lastHasScoring;
        scanPower = scan.lastHasPower;
        scanUncertain = scan.lastUncertain;
        scanScoreSamples = scan.lastHasScoreSamples;
      } else if (!first) {
        ok = scan.value(1);  // the loader reads the first
      } else {
        scan.ws();
        const char* begin = scan.position();
        ok = scan.value(1);
        if (ok && key == "sample") info.hasSample = true;
        if (ok && key != "sample") readHeader(key, begin, scan.position());
      }
      if (!ok) break;
    } while (scan.comma());
    ok = ok && scan.expect('}');
  } else if (ok) {
    ok = scan.expect('}');
  }
  if (ok && !scan.atEnd()) {
    scan.expect('\0');  // notes the error position
    ok = false;
  }
  if (!ok) {
    info.problems.insert(info.problems.begin(), "not a valid JSON object: " + scan.error);
    return info;
  }

  if (!sawFormat && keys.count("learner")) return inspectLibraryModel(data, size);  // XGBoost's JSON
  if (!sawFormat && keys.count("features_info") && (keys.count("oblivious_trees") || keys.count("trees"))) {
    return inspectLibraryModel(data, size);  // CatBoost's JSON
  }
  if (!sawFormat) {
    info.problems.push_back("not a learnkit model file (expected \"format\": \"learnkit\")");
    return info;
  }
  if (info.schemaVersion == 0) {
    info.problems.push_back("'schema_version' must be a positive integer");
  } else if (info.schemaVersion > kSchemaVersion) {
    info.problems.push_back("model file has schema_version " + std::to_string(info.schemaVersion) +
                            " but this runtime reads up to " + std::to_string(kSchemaVersion));
  }
  if (!sawOutput) {
    info.problems.push_back("'output' is missing");
  } else if (!knownTask(info.task)) {
    info.problems.push_back("'output.task' '" + info.task + "' isn't one this runtime knows");
  }
  for (const auto& m : info.methods) {
    if (!knownMethods().count(m)) info.problems.push_back("method '" + m + "' isn't one this runtime knows");
  }
  if (!sawSteps || info.steps.empty()) info.problems.push_back("'steps' must list at least one step");
  // As the loader adds it (deriveMethods() in Model.cpp).
  if (!info.steps.empty() &&
      std::find(info.methods.begin(), info.methods.end(), "predict_proba") != info.methods.end() &&
      logProbaFor(info.steps.back()) != Model::LogProba::None) {
    info.methods.push_back(methodName(Method::PredictLogProba));
  }
  // apply, from a last RandomTreesEmbedding with no estimator after it.
  if (!info.steps.empty() && info.task == "transform" && info.steps.back() == "RandomTreesEmbedding") {
    info.methods.push_back(methodName(Method::Apply));
  }
  // score_samples, from a last PCA or FactorAnalysis with the field (0.22);
  // score below.
  const bool transformScored = !info.steps.empty() && info.task == "transform" && scanScoreSamples &&
                               (info.steps.back() == "PCA" || info.steps.back() == "FactorAnalysis");
  if (transformScored) info.methods.push_back(methodName(Method::ScoreSamples));
  if (!info.steps.empty() && hasDecisionPath(info.steps.back())) {
    info.methods.push_back(methodName(Method::DecisionPath));
  }
  if (!info.steps.empty() && hasKNeighbors(info.steps.back())) {
    info.methods.push_back(methodName(Method::KNeighbors));
  }
  if (!info.steps.empty() && hasRadiusNeighbors(info.steps.back())) {
    info.methods.push_back(methodName(Method::RadiusNeighbors));
  }
  if (!info.steps.empty() && hasJointLogProba(info.steps.back())) {
    info.methods.push_back(methodName(Method::PredictJointLogProba));
  }
  if (!info.steps.empty()) {
    for (Method staged : stagedMethods(info.steps.back())) info.methods.push_back(methodName(staged));
  }
  if (!info.steps.empty() &&
      (info.steps.back() == "GaussianProcessRegressor" ||
       (scanStd && (info.steps.back() == "BayesianRidge" || info.steps.back() == "ARDRegression")))) {
    info.methods.push_back(methodName(Method::PredictStd));
    if (info.steps.back() == "GaussianProcessRegressor") info.methods.push_back(methodName(Method::PredictCov));
  }
  // score (0.20), as deriveMethods() and the estimators' scoreKind() give it.
  if (!info.steps.empty()) {
    const std::string& last = info.steps.back();
    const bool glm = last == "PoissonRegressor" || last == "GammaRegressor" || last == "TweedieRegressor";
    // A ranker's score is the library's ranking metric over query groups, which a file can't hold.
    const bool ranker = last == "XGBRanker" || last == "LGBMRanker" || last == "CatBoostRanker";
    const bool scored = info.task == "classification" ? !scanScoring
                        : info.task == "regression"   ? !ranker && !scanUncertain && (!glm || scanPower)
                        : info.task == "clustering"
                            ? last == "KMeans" || last == "MiniBatchKMeans" || last == "BisectingKMeans" ||
                                  last == "GaussianMixture" || last == "BayesianGaussianMixture"
                        : info.task == "anomaly_detection" ? last == "EllipticEnvelope"
                        : info.task == "transform"         ? transformScored
                                                           : info.task == "density" || info.task == "covariance";
    if (scored) info.methods.push_back(kScoreMethod);
  }
  const auto& supported = supportedSteps();
  const std::unordered_set<std::string> known(supported.begin(), supported.end());
  std::set<std::string> seen;
  for (const auto& t : allTypes) {
    if (!known.count(t) && seen.insert(t).second) info.unsupportedSteps.push_back(t);
  }
  if (!info.unsupportedSteps.empty()) {
    std::string list;
    for (const auto& t : info.unsupportedSteps) list += (list.empty() ? "" : ", ") + t;
    info.problems.push_back("this runtime can't run " + list + "; upgrade react-native-learnkit");
  }
  return info;
}

ModelInfo inspectModelFile(const std::string& pathOrUri) {
  std::string path;
  const std::string text = readModelFile(pathOrUri, &path);
  return inspectModel(text.data(), text.size());
}

}  // namespace learnkit
