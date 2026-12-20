#include "LearnkitJsi.h"

#include <algorithm>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <exception>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include "Inference.h"
#include "Inspect.h"
#include "Model.h"

namespace learnkit {

namespace jsi = facebook::jsi;

namespace {

// Keep in step with package.json "version"; the release workflow checks both.
constexpr const char* kVersion = "1.0.0-rc.1";
constexpr const char* kErrorPrefix = "[react-native-learnkit] ";

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

jsi::Function fn(jsi::Runtime& rt, const char* name, unsigned int argc, jsi::HostFunctionType body) {
  return jsi::Function::createFromHostFunction(rt, jsi::PropNameID::forAscii(rt, name), argc, std::move(body));
}

// Every error this module throws or rejects with is a JS Error whose message
// starts with the prefix and whose `code` is one of the stable codes
// (docs/errors.md; `LearnkitErrorCode` in src/errors.ts). The code of an
// error thrown here is "bad_input" unless the call says otherwise: most are
// about an argument. An error from the core takes errorCode()'s.
jsi::Object makeError(jsi::Runtime& rt, const std::string& msg, const char* code) {
  jsi::Object error = rt.global()
                          .getPropertyAsFunction(rt, "Error")
                          .callAsConstructor(rt, jsi::String::createFromUtf8(rt, kErrorPrefix + msg))
                          .asObject(rt);
  error.setProperty(rt, "code", jsi::String::createFromAscii(rt, code));
  return error;
}

[[noreturn]] void throwJs(jsi::Runtime& rt, const std::string& msg, const char* code = "bad_input") {
  throw jsi::JSError(rt, jsi::Value(rt, makeError(rt, msg, code)));
}

[[noreturn]] void throwJs(jsi::Runtime& rt, const std::exception& e, ErrorPhase phase) {
  throwJs(rt, e.what(), errorCode(e, phase));
}

// Reads the model file's text. The TypeScript wrapper turns an imported JSON
// object into a string before it gets here; ArrayBuffer covers files read as
// bytes (e.g. from an asset or the file system).
std::string readModelSource(jsi::Runtime& rt, const jsi::Value& v) {
  if (v.isString()) return v.asString(rt).utf8(rt);
  if (v.isObject()) {
    jsi::Object obj = v.asObject(rt);
    if (obj.isArrayBuffer(rt)) {
      jsi::ArrayBuffer ab = obj.getArrayBuffer(rt);
      return std::string(reinterpret_cast<const char*>(ab.data(rt)), ab.size(rt));
    }
  }
  throwJs(rt, "model source must be a string or an ArrayBuffer");
}

jsi::Array stringArray(jsi::Runtime& rt, const std::vector<std::string>& items) {
  jsi::Array arr(rt, items.size());
  for (size_t i = 0; i < items.size(); ++i) arr.setValueAtIndex(rt, i, jsi::String::createFromUtf8(rt, items[i]));
  return arr;
}

// ---------------------------------------------------------------------------
// Prediction input and output
// ---------------------------------------------------------------------------

bool isInstanceOf(jsi::Runtime& rt, const jsi::Object& obj, const char* ctor) {
  jsi::Value c = rt.global().getProperty(rt, ctor);
  return c.isObject() && c.asObject(rt).isFunction(rt) && obj.instanceOf(rt, c.asObject(rt).asFunction(rt));
}

// What a sync call looks up in its runtime every time: the names of a typed
// array's properties and the Float64Array constructor. Finding each by its
// text (a string made, hashed and looked up) was most of a small model's
// call. A method's function keeps one, filled on its first call, so it
// belongs to that function's runtime and is freed with the function: the
// model itself still holds nothing of any runtime.
//
// The engine frees a host function when its collector finalizes it, which
// may be on another thread (JSI: createFromHostFunction), so these handles
// are released there. Hermes releases a handle by decrementing an atomic
// count, from any thread; test/jsi/tsan.supp says why TSan still reports it.
struct CallCache {
  std::optional<jsi::PropNameID> length, byteOffset, buffer;
  std::optional<jsi::Function> float64Array;
  // The model's feature names, for reading row objects: made on the first
  // call that passes rows (a host object's model never changes).
  std::vector<jsi::PropNameID> features;

  void fill(jsi::Runtime& rt) {
    if (float64Array) return;
    length.emplace(jsi::PropNameID::forAscii(rt, "length"));
    byteOffset.emplace(jsi::PropNameID::forAscii(rt, "byteOffset"));
    buffer.emplace(jsi::PropNameID::forAscii(rt, "buffer"));
    float64Array.emplace(rt.global().getPropertyAsFunction(rt, "Float64Array"));
  }
};

bool isFloat64Array(jsi::Runtime& rt, const jsi::Object& obj, const CallCache* cache) {
  return cache ? obj.instanceOf(rt, *cache->float64Array) : isInstanceOf(rt, obj, "Float64Array");
}

// Rows to run: either read in place from a Float64Array (`data` points into
// its buffer) or converted into `owned`, with the category strings they
// brought.
struct Input {
  std::vector<double> owned;
  const double* data = nullptr;
  size_t rows = 0;
  std::shared_ptr<RowStrings> strings;
};

// A hashed feature's value (an object or array of plain values) as the JSON
// its column's string holds: hashedJson()'s rules (Model.h), so the app's and
// the sample's values give the same bits.
void writeHashed(jsi::Runtime& rt, const jsi::Value& v, std::string& out, int depth, size_t r, const std::string& name) {
  const auto bad = [&](const std::string& why) {
    throwJs(rt, "row " + std::to_string(r) + ": '" + name + "' " + why);
  };
  if (depth > kMaxHashedDepth) bad("is nested too deeply");
  if (v.isNull()) {
    out += "null";
  } else if (v.isBool()) {
    out += v.getBool() ? "true" : "false";
  } else if (v.isNumber()) {
    out += hashedNumber(v.getNumber());
  } else if (v.isString()) {
    out += hashedString(v.getString(rt).utf8(rt));
  } else if (v.isObject()) {
    jsi::Object o = v.getObject(rt);
    if (o.isFunction(rt)) bad("holds a function");
    if (o.isArray(rt)) {
      jsi::Array a = o.getArray(rt);
      const size_t n = a.size(rt);
      out += '[';
      for (size_t i = 0; i < n; ++i) {
        if (i) out += ',';
        writeHashed(rt, a.getValueAtIndex(rt, i), out, depth + 1, r, name);
      }
      out += ']';
    } else {
      jsi::Array keys = o.getPropertyNames(rt);
      const size_t n = keys.size(rt);
      out += '{';
      for (size_t i = 0; i < n; ++i) {
        const std::string key = keys.getValueAtIndex(rt, i).toString(rt).utf8(rt);
        if (i) out += ',';
        out += hashedString(key);
        out += ':';
        writeHashed(rt, o.getProperty(rt, jsi::PropNameID::forUtf8(rt, key)), out, depth + 1, r, name);
      }
      out += '}';
    }
  } else {
    bad("holds undefined, which isn't a feature's value");
  }
}

// Reads one row object: every feature by name. A number feature takes a
// number, a category or text feature a string, a hashed feature an object or
// array (what FeatureHasher takes), any of them null (missing).
// An optional feature may be left out (absentValue()). Other keys are
// ignored.
void readRowObject(jsi::Runtime& rt, const jsi::Object& row, size_t r, const Model& m,
                   const std::vector<jsi::PropNameID>& names, RowStrings& strings, double* out) {
  for (size_t j = 0; j < names.size(); ++j) {
    const FeatureType type = m.features[j].type;
    out[j] = std::nan("");
    const jsi::Value v = row.getProperty(rt, names[j]);
    if (v.isNull()) continue;
    if (type == FeatureType::Number && v.isNumber()) {
      out[j] = v.getNumber();
    } else if (type == FeatureType::Number && v.isBool()) {
      out[j] = v.getBool() ? 1 : 0;  // as numpy reads a boolean (0.22)
    } else if (type == FeatureType::Hashed && v.isObject()) {
      std::string json;
      writeHashed(rt, v, json, 0, r, m.features[j].name);
      out[j] = strings.id(json);
    } else if (type != FeatureType::Number && type != FeatureType::Hashed && v.isString()) {
      out[j] = strings.id(v.getString(rt).utf8(rt));
    } else if (v.isUndefined() && m.features[j].optional) {
      out[j] = absentValue(m.features[j]);
    } else if (v.isUndefined()) {
      throwJs(rt, "row " + std::to_string(r) + " has no '" + m.features[j].name + "' (use null for a missing value)");
    } else {
      const char* got = v.isString() ? "a string" : v.isNumber() ? "a number" : v.isBool() ? "a boolean" : "an object";
      throwJs(rt, "row " + std::to_string(r) + ": '" + m.features[j].name + "' must be " +
                      (type == FeatureType::Number   ? "a number"
                       : type == FeatureType::Hashed ? "an object or an array"
                                                     : "a string") +
                      " or null (got " + got + ")");
    }
  }
}

// A Float64Array's values where they are, in its buffer. `length` and
// `byteOffset` are properties JS can shadow, so they are checked against the
// buffer by dividing: a product could wrap past the check.
struct Float64View {
  const double* data = nullptr;
  size_t length = 0;
};

Float64View float64View(jsi::Runtime& rt, const jsi::Object& obj, const char* what, const CallCache* cache = nullptr) {
  const double length = (cache ? obj.getProperty(rt, *cache->length) : obj.getProperty(rt, "length")).asNumber();
  const double offset =
      (cache ? obj.getProperty(rt, *cache->byteOffset) : obj.getProperty(rt, "byteOffset")).asNumber();
  jsi::ArrayBuffer buffer =
      (cache ? obj.getProperty(rt, *cache->buffer) : obj.getProperty(rt, "buffer")).asObject(rt).getArrayBuffer(rt);
  const size_t size = buffer.size(rt);
  // Written so that NaN fails each test.
  const bool wholeNumbers = length >= 0 && offset >= 0 && std::floor(length) == length && std::floor(offset) == offset;
  if (!wholeNumbers || offset > static_cast<double>(size) ||
      length > static_cast<double>((size - static_cast<size_t>(offset)) / sizeof(double))) {
    throwJs(rt, std::string(what) + " is out of bounds of its buffer");
  }
  Float64View view;
  view.length = static_cast<size_t>(length);
  if (view.length > 0) view.data = reinterpret_cast<const double*>(buffer.data(rt) + static_cast<size_t>(offset));
  return view;
}

// Reads prediction input: an array of row objects keyed by feature name, or a
// Float64Array of rows * numFeatures values in feature order (NaN = missing).
// inverse_transform's is a Float64Array of rows * transform's columns.
// A Float64Array is read in place unless `copy` is set.
Input readInput(jsi::Runtime& rt, const Model& m, Method method, const jsi::Value& v, bool copy,
                const CallCache* cache = nullptr) {
  const bool inverse = method == Method::InverseTransform;
  const size_t nf = inputWidth(m, method);
  Input in;
  in.strings = std::make_shared<RowStrings>(m.strings);
  if (v.isObject()) {
    jsi::Object obj = v.asObject(rt);
    if (inverse && !isFloat64Array(rt, obj, cache)) {
      throwJs(rt, "inverse_transform takes a Float64Array of rows * " + std::to_string(nf) +
                      " values (transform's output columns)");
    }
    if (obj.isArray(rt)) {
      jsi::Array arr = obj.asArray(rt);
      in.rows = arr.size(rt);
      in.owned.resize(in.rows * nf);
      std::vector<jsi::PropNameID> made;
      // The cache is only read through a const pointer elsewhere; its names
      // are filled here, on the runtime's own thread.
      std::vector<jsi::PropNameID>& names = cache ? const_cast<CallCache*>(cache)->features : made;
      if (names.empty()) {
        names.reserve(nf);
        for (const auto& f : m.features) names.push_back(jsi::PropNameID::forUtf8(rt, f.name));
      }
      for (size_t r = 0; r < in.rows; ++r) {
        jsi::Value row = arr.getValueAtIndex(rt, r);
        if (!row.isObject() || row.asObject(rt).isArray(rt)) {
          throwJs(rt, "row " + std::to_string(r) + " must be an object keyed by feature name");
        }
        readRowObject(rt, row.asObject(rt), r, m, names, *in.strings, &in.owned[r * nf]);
      }
      in.data = in.owned.data();
      return in;
    }
    if (isFloat64Array(rt, obj, cache)) {
      if (!inverse && m.hasCategories()) {
        for (const auto& f : m.features) {
          if (f.type != FeatureType::Number) {
            throwJs(rt, "this model has " + std::string(featureTypeName(f.type)) +
                            " features ('" + f.name +
                            "'), which a Float64Array can't hold; pass an array of row objects");
          }
        }
      }
      const Float64View view = float64View(rt, obj, "Float64Array", cache);
      const size_t length = view.length;
      if (length % nf != 0) {
        throwJs(rt, "Float64Array length " + std::to_string(length) + " is not a multiple of the model's " +
                        std::to_string(nf) + (inverse ? " transform output columns" : " features"));
      }
      in.rows = length / nf;
      if (length == 0) return in;
      const double* p = view.data;
      if (copy) {
        in.owned.assign(p, p + length);
        in.data = in.owned.data();
      } else {
        in.data = p;
      }
      return in;
    }
    if (isInstanceOf(rt, obj, "Float32Array")) {
      throwJs(rt,
              "use a Float64Array: scikit-learn computes in the precision of its input, so float32 rows would "
              "not match it");
    }
  }
  if (inverse) {
    throwJs(rt, "inverse_transform takes a Float64Array of rows * " + std::to_string(nf) +
                    " values (transform's output columns)");
  }
  throwJs(rt, "input must be an array of row objects or a Float64Array");
}

jsi::Object makeFloat64Array(jsi::Runtime& rt, size_t n, double*& data, const CallCache* cache = nullptr) {
  jsi::Object arr = (cache ? cache->float64Array->callAsConstructor(rt, static_cast<double>(n))
                           : rt.global().getPropertyAsFunction(rt, "Float64Array").callAsConstructor(rt, static_cast<double>(n)))
                        .asObject(rt);
  data = nullptr;
  if (n > 0) {
    jsi::ArrayBuffer buf =
        (cache ? arr.getProperty(rt, *cache->buffer) : arr.getProperty(rt, "buffer")).asObject(rt).getArrayBuffer(rt);
    data = reinterpret_cast<double*>(buf.data(rt));
  }
  return arr;
}

jsi::Value labelValue(jsi::Runtime& rt, const Label& c) {
  if (c.isBool) return jsi::Value(c.number != 0);
  if (c.isNumber) return jsi::Value(c.number);
  return jsi::String::createFromUtf8(rt, c.text);
}

jsi::Array labelArray(jsi::Runtime& rt, const std::vector<Label>& classes) {
  jsi::Array arr(rt, classes.size());
  for (size_t i = 0; i < classes.size(); ++i) arr.setValueAtIndex(rt, i, labelValue(rt, classes[i]));
  return arr;
}

// A classifier's predict reports class indices; selfTest shows the labels.
jsi::Value selfTestValue(jsi::Runtime& rt, const Model& m, const SelfTestFailure& f, double v) {
  if (f.method == "predict" && m.task == Task::Classification) {
    const auto i = static_cast<size_t>(v);
    const auto& classes = m.outputClasses.empty() ? m.classes : m.outputClasses[f.column];
    if (i < classes.size()) return labelValue(rt, classes[i]);
  }
  return jsi::Value(v);
}

jsi::Object selfTestObject(jsi::Runtime& rt, const Model& m, const SelfTestResult& r) {
  jsi::Object o(rt);
  o.setProperty(rt, "passed", r.passed);
  o.setProperty(rt, "rows", static_cast<double>(r.rows));
  o.setProperty(rt, "values", static_cast<double>(r.values));
  o.setProperty(rt, "methods", stringArray(rt, r.methods));
  o.setProperty(rt, "failureCount", static_cast<double>(r.failureCount));
  jsi::Array failures(rt, r.failures.size());
  for (size_t i = 0; i < r.failures.size(); ++i) {
    const SelfTestFailure& f = r.failures[i];
    jsi::Object fo(rt);
    fo.setProperty(rt, "method", jsi::String::createFromUtf8(rt, f.method));
    fo.setProperty(rt, "row", static_cast<double>(f.row));
    fo.setProperty(rt, "column", static_cast<double>(f.column));
    fo.setProperty(rt, "expected", selfTestValue(rt, m, f, f.expected));
    fo.setProperty(rt, "actual", selfTestValue(rt, m, f, f.actual));
    failures.setValueAtIndex(rt, i, fo);
  }
  o.setProperty(rt, "failures", failures);
  return o;
}

// The JS method names, and the core method each runs.
struct MethodBinding {
  const char* name;
  const char* asyncName;
  Method method;
};

constexpr MethodBinding kMethods[] = {
    {"predict", "predictAsync", Method::Predict},
    {"predictProba", "predictProbaAsync", Method::PredictProba},
    {"decisionFunction", "decisionFunctionAsync", Method::DecisionFunction},
    {"transform", "transformAsync", Method::Transform},
    {"scoreSamples", "scoreSamplesAsync", Method::ScoreSamples},
    {"apply", "applyAsync", Method::Apply},
    {"predictLogProba", "predictLogProbaAsync", Method::PredictLogProba},
    {"inverseTransform", "inverseTransformAsync", Method::InverseTransform},
    {"decisionPath", "decisionPathAsync", Method::DecisionPath},
    {"kneighbors", "kneighborsAsync", Method::KNeighbors},
    {"radiusNeighbors", "radiusNeighborsAsync", Method::RadiusNeighbors},
    {"stagedPredict", "stagedPredictAsync", Method::StagedPredict},
    {"stagedPredictProba", "stagedPredictProbaAsync", Method::StagedPredictProba},
    {"stagedDecisionFunction", "stagedDecisionFunctionAsync", Method::StagedDecisionFunction},
    {"predictJointLogProba", "predictJointLogProbaAsync", Method::PredictJointLogProba},
    {"predictStd", "predictStdAsync", Method::PredictStd},
    {"predictCov", "predictCovAsync", Method::PredictCov},
    {"mahalanobis", "mahalanobisAsync", Method::Mahalanobis},
};

// The result of a method: its Float64Array, except for a transform or
// inverse_transform whose output has columns of category strings. That one
// is { values, strings }: in those columns, `values` holds an index into
// `strings` (NaN for missing), so the wrapper can give the strings back.
jsi::Value methodResult(jsi::Runtime& rt, const Model& m, Method method, const RowStrings& rowStrings,
                        jsi::Object values, double* data, size_t rows) {
  if (method != Method::Transform && method != Method::InverseTransform) return values;
  std::vector<ColumnKind> kinds;
  if (method == Method::Transform) {
    kinds = transformKinds(m);
  } else {
    for (const auto& f : m.features) {
      kinds.push_back(f.type == FeatureType::Number ? ColumnKind::Number : ColumnKind::String);
    }
  }
  bool any = false;
  for (ColumnKind k : kinds) any = any || k != ColumnKind::Number;
  if (!any) return values;
  const size_t width = kinds.size();
  std::vector<std::string> strings;
  std::unordered_map<double, double> index;
  for (size_t r = 0; r < rows; ++r) {
    for (size_t j = 0; j < width; ++j) {
      if (kinds[j] == ColumnKind::Number) continue;
      double& v = data[r * width + j];
      if (std::isnan(v)) continue;
      auto it = index.find(v);
      if (it == index.end()) {
        const std::string* text = rowStrings.text(v);
        it = index.emplace(v, static_cast<double>(strings.size())).first;
        strings.push_back(text ? *text : std::string());
      }
      v = it->second;
    }
  }
  jsi::Object result(rt);
  result.setProperty(rt, "values", values);
  result.setProperty(rt, "strings", stringArray(rt, strings));
  return result;
}

// ---------------------------------------------------------------------------
// Promises and background work
// ---------------------------------------------------------------------------

struct Deferred {
  jsi::Value resolve;
  jsi::Value reject;
};

jsi::Value makePromise(jsi::Runtime& rt, std::function<void(jsi::Runtime&, std::shared_ptr<Deferred>)> start) {
  jsi::Function promiseCtor = rt.global().getPropertyAsFunction(rt, "Promise");
  auto executor = fn(rt, "executor", 2,
                     [start = std::move(start)](jsi::Runtime& rt, const jsi::Value&, const jsi::Value* args, size_t) {
                       auto d = std::make_shared<Deferred>();
                       d->resolve = jsi::Value(rt, args[0]);
                       d->reject = jsi::Value(rt, args[1]);
                       start(rt, std::move(d));
                       return jsi::Value::undefined();
                     });
  return promiseCtor.callAsConstructor(rt, executor);
}

// A promise already rejected with `error`: async methods report bad input by
// rejecting, never by throwing.
jsi::Value rejectedPromise(jsi::Runtime& rt, const jsi::Value& error) {
  jsi::Object promise = rt.global().getPropertyAsObject(rt, "Promise");
  return promise.getPropertyAsFunction(rt, "reject").callWithThis(rt, promise, error);
}

// Runs `body` (which starts async work and returns its promise), turning a
// JS error thrown before the work starts into a rejected promise.
jsi::Value rejectOnThrow(jsi::Runtime& rt, const std::function<jsi::Value()>& body) {
  try {
    return body();
  } catch (const jsi::JSError& e) {
    return rejectedPromise(rt, jsi::Value(rt, e.value()));
  }
}

void rejectWith(jsi::Runtime& rt, const std::shared_ptr<Deferred>& d, const std::string& msg, const char* code) {
  d->reject.asObject(rt).asFunction(rt).call(rt, makeError(rt, msg, code));
}

// The workers every async call computes on: one fewer than the cores (so
// the JS and UI threads keep one), at most 4. Never destroyed, so no call
// can outlive it at exit.
WorkerPool& workerPool() {
  static WorkerPool* pool = new WorkerPool(std::clamp<size_t>(std::thread::hardware_concurrency(), 2, 5) - 1);
  return *pool;
}

// The threads async calls start on: as many as the pool's workers. A call's
// job runs on one of them: a model's rows go on to the worker pool (the job
// waits for them), and loading, selfTest and score run on the job's thread
// itself. So however many async calls are in flight, the threads are these
// and the pool's, and the rest of the calls wait their turn in order. Never
// destroyed, as the pool.
class JobQueue {
 public:
  explicit JobQueue(size_t threads) {
    for (size_t i = 0; i < threads; ++i) {
      try {
        threads_.emplace_back([this] { loop(); });
      } catch (const std::system_error&) {
        break;  // the system refuses more threads: the ones it gave will do
      }
    }
  }

  // Runs `job` on one of the threads, or here when the system gave none.
  void post(std::function<void()> job) {
    if (threads_.empty()) {
      job();
      return;
    }
    {
      std::lock_guard<std::mutex> lock(mu_);
      jobs_.push_back(std::move(job));
    }
    wake_.notify_one();
  }

 private:
  std::mutex mu_;
  std::condition_variable wake_;
  std::deque<std::function<void()>> jobs_;  // guarded by mu_
  std::vector<std::thread> threads_;

  void loop() {
    for (;;) {
      std::function<void()> job;
      {
        std::unique_lock<std::mutex> lock(mu_);
        wake_.wait(lock, [this] { return !jobs_.empty(); });
        job = std::move(jobs_.front());
        jobs_.pop_front();
      }
      job();
    }
  }
};

JobQueue& jobQueue() {
  static JobQueue* queue = new JobQueue(std::max<size_t>(1, workerPool().size()));
  return *queue;
}

// Runs `work` on a job thread, then `finish` on the JS thread through the
// dispatcher. Nothing that touches jsi:: runs off the JS thread.
template <typename Result>
void runInBackground(ErrorPhase phase, JsDispatcher dispatcher, std::shared_ptr<Deferred> deferred,
                     std::function<Result()> work, std::function<jsi::Value(jsi::Runtime&, Result&)> finish) {
  jobQueue().post([phase, dispatcher = std::move(dispatcher), deferred = std::move(deferred), work = std::move(work),
                   finish = std::move(finish)]() mutable {
    auto result = std::make_shared<Result>();
    std::string error;
    const char* code = "internal";
    try {
      *result = work();
    } catch (const std::exception& e) {
      error = e.what();
      code = errorCode(e, phase);
      if (error.empty()) error = "unknown error";
    } catch (...) {
      error = "unknown error";
    }
    dispatcher([deferred = std::move(deferred), result = std::move(result), error = std::move(error), code,
                finish = std::move(finish)](jsi::Runtime& rt) {
      if (!error.empty()) {
        rejectWith(rt, deferred, error, code);
        return;
      }
      try {
        jsi::Value v = finish(rt, *result);
        deferred->resolve.asObject(rt).asFunction(rt).call(rt, v);
      } catch (const jsi::JSError& e) {
        deferred->reject.asObject(rt).asFunction(rt).call(rt, jsi::Value(rt, e.value()));
      } catch (const std::exception& e) {
        rejectWith(rt, deferred, e.what(), "internal");
      }
    });
  });
}

// ---------------------------------------------------------------------------
// Model host object
// ---------------------------------------------------------------------------

// A model can be used from other JS runtimes on other threads: a worklet
// library (react-native-worklets) that captures this host object wraps the
// same C++ object in its own runtime. The sync methods and properties work
// there. The async methods resolve through the dispatcher on the runtime the
// model was loaded in (home_), so other runtimes get a function that throws.
// model_ is read and cleared under a lock, since dispose() on one thread may
// race a call on another; a call holds its own reference for its duration.
class ModelHostObject : public jsi::HostObject, public std::enable_shared_from_this<ModelHostObject> {
 public:
  ModelHostObject(std::shared_ptr<Model> model, JsDispatcher dispatcher, jsi::Runtime& home)
      : model_(std::move(model)), dispatcher_(std::move(dispatcher)), home_(&home) {}

  jsi::Value get(jsi::Runtime& rt, const jsi::PropNameID& prop) override {
    const std::string name = prop.utf8(rt);
    if (name == "isDisposed") return jsi::Value(current() == nullptr);
    if (name == "dispose") {
      auto self = shared_from_this();
      return fn(rt, "dispose", 0, [self](jsi::Runtime& rt, const jsi::Value& thisVal, const jsi::Value*, size_t) {
        // The memory wrapModel() told the collector about is given back.
        if (&rt == self->home_ && thisVal.isObject()) thisVal.getObject(rt).setExternalMemoryPressure(rt, 0);
        std::shared_ptr<Model> released;
        {
          std::lock_guard<std::mutex> lock(self->mu_);
          released.swap(self->model_);
        }
        return jsi::Value::undefined();  // released is freed here, outside the lock
      });
    }
    auto self = shared_from_this();
    const bool home = &rt == home_;
    for (const MethodBinding& b : kMethods) {
      const Method method = b.method;
      if (name == b.name) {
        auto cache = std::make_shared<CallCache>();
        return fn(rt, b.name, 1,
                  [self, method, cache](jsi::Runtime& rt, const jsi::Value&, const jsi::Value* args, size_t n) {
                    cache->fill(rt);
                    return self->runSync(rt, method, args, n, *cache);
                  });
      }
      if (name == b.asyncName && dispatcher_ && !home) return notInWorklet(rt, b.asyncName, b.name);
      if (name == b.asyncName && dispatcher_) {
        return fn(rt, b.asyncName, 1,
                  [self, method](jsi::Runtime& rt, const jsi::Value&, const jsi::Value* args, size_t n) {
                    return self->runAsync(rt, method, args, n);
                  });
      }
    }
    if (name == "score") {
      return fn(rt, "score", 3, [self](jsi::Runtime& rt, const jsi::Value&, const jsi::Value* args, size_t n) {
        std::shared_ptr<Model> m = self->requireModel(rt);
        ScoreCall call = readScoreCall(rt, *m, args, n, false);
        try {
          return jsi::Value(score(*m, call.in.data, call.in.rows, call.y.empty() ? nullptr : call.y.data(),
                                  call.weights.empty() ? nullptr : call.weights.data(), call.in.strings.get()));
        } catch (const std::exception& e) {
          throwJs(rt, e, ErrorPhase::Call);
        }
      });
    }
    if (name == "scoreAsync" && dispatcher_ && !home) return notInWorklet(rt, "scoreAsync", "score");
    if (name == "scoreAsync" && dispatcher_) {
      return fn(rt, "scoreAsync", 3, [self](jsi::Runtime& rt, const jsi::Value&, const jsi::Value* args, size_t n) {
        return rejectOnThrow(rt, [&] {
          std::shared_ptr<Model> m = self->requireModel(rt);
          auto call = std::make_shared<ScoreCall>(readScoreCall(rt, *m, args, n, true));
          JsDispatcher dispatcher = self->dispatcher_;
          return makePromise(rt, [m, call, dispatcher](jsi::Runtime&, std::shared_ptr<Deferred> d) {
            runInBackground<double>(
                ErrorPhase::Call, dispatcher, std::move(d),
                [m, call]() {
                  return score(*m, call->in.data, call->in.rows, call->y.empty() ? nullptr : call->y.data(),
                               call->weights.empty() ? nullptr : call->weights.data(), call->in.strings.get());
                },
                [](jsi::Runtime&, double& v) { return jsi::Value(v); });
          });
        });
      });
    }
    if (name == "selfTest") {
      return fn(rt, "selfTest", 0, [self](jsi::Runtime& rt, const jsi::Value&, const jsi::Value*, size_t) {
        std::shared_ptr<Model> m = self->requireModel(rt);
        try {
          return jsi::Value(selfTestObject(rt, *m, selfTest(*m)));
        } catch (const std::exception& e) {
          throwJs(rt, e, ErrorPhase::Call);
        }
      });
    }
    if (name == "selfTestAsync" && dispatcher_ && !home) return notInWorklet(rt, "selfTestAsync", "selfTest");
    if (name == "selfTestAsync" && dispatcher_) {
      return fn(rt, "selfTestAsync", 0, [self](jsi::Runtime& rt, const jsi::Value&, const jsi::Value*, size_t) {
        return rejectOnThrow(rt, [&] {
          std::shared_ptr<Model> m = self->requireModel(rt);
          JsDispatcher dispatcher = self->dispatcher_;
          return makePromise(rt, [m, dispatcher](jsi::Runtime&, std::shared_ptr<Deferred> d) {
            runInBackground<SelfTestResult>(
                ErrorPhase::Call, dispatcher, std::move(d), [m]() { return selfTest(*m); },
                [m](jsi::Runtime& rt, SelfTestResult& r) { return jsi::Value(selfTestObject(rt, *m, r)); });
          });
        });
      });
    }

    const std::shared_ptr<Model> held = current();
    const Model* m = held.get();
    if (!m) return jsi::Value::undefined();
    if (name == "schemaVersion") return jsi::Value(m->schemaVersion);
    if (name == "exporterVersion") return jsi::String::createFromUtf8(rt, m->exporterVersion);
    if (name == "sklearnVersion") return jsi::String::createFromUtf8(rt, m->sklearnVersion);
    if (name == "task") return jsi::String::createFromAscii(rt, taskName(m->task));
    if (name == "hasSample") return jsi::Value(m->hasSample);
    if (name == "metadata") {
      if (m->metadata.empty()) return jsi::Value::undefined();
      return rt.global()
          .getPropertyAsObject(rt, "JSON")
          .getPropertyAsFunction(rt, "parse")
          .call(rt, jsi::String::createFromUtf8(rt, m->metadata));
    }
    if (name == "targets") return jsi::Value(static_cast<double>(m->targets));
    if (name == "numFeatures") return jsi::Value(static_cast<double>(m->numFeatures()));
    if (name == "methods") return stringArray(rt, m->methods);
    if (name == "featureNames") {
      std::vector<std::string> names;
      for (const auto& f : m->features) names.push_back(f.name);
      return stringArray(rt, names);
    }
    if (name == "featureCategories") {
      jsi::Object o(rt);
      for (const auto& f : m->features) {
        if (f.type == FeatureType::Category) o.setProperty(rt, jsi::PropNameID::forUtf8(rt, f.name), stringArray(rt, f.categories));
      }
      return o;
    }
    if (name == "optionalFeatures") {
      std::vector<std::string> names;
      for (const auto& f : m->features) {
        if (f.optional) names.push_back(f.name);
      }
      return stringArray(rt, names);
    }
    if (name == "featureNamesOut") {
      if (!supports(*m, Method::Transform)) return jsi::Value::undefined();
      return stringArray(rt, transformNames(*m));
    }
    if (name == "featureTypesOut") {
      if (!supports(*m, Method::Transform)) return jsi::Value::undefined();
      std::vector<std::string> types;
      for (ColumnKind k : transformKinds(*m)) {
        types.push_back(k == ColumnKind::String   ? "category"
                        : k == ColumnKind::Text   ? "text"
                        : k == ColumnKind::Hashed ? "hashed"
                                                  : "number");
      }
      return stringArray(rt, types);
    }
    if (name == "featureTypes") {
      std::vector<std::string> types;
      for (const auto& f : m->features) types.push_back(featureTypeName(f.type));
      return stringArray(rt, types);
    }
    if (name == "steps") {
      std::vector<std::string> types;
      for (const auto& s : m->steps) types.push_back(s.type);
      return stringArray(rt, types);
    }
    if (name == "classes") {
      if (m->task != Task::Classification || !m->outputClasses.empty()) return jsi::Value::undefined();
      return labelArray(rt, m->classes);
    }
    if (name == "outputNames") {
      if (m->outputNames.empty()) return jsi::Value::undefined();
      return labelArray(rt, m->outputNames);
    }
    if (name == "outputClasses") {
      // A classifier with several outputs: an array of classes per output.
      if (m->outputClasses.empty()) return jsi::Value::undefined();
      jsi::Array outputs(rt, m->outputClasses.size());
      for (size_t k = 0; k < m->outputClasses.size(); ++k) {
        outputs.setValueAtIndex(rt, k, labelArray(rt, m->outputClasses[k]));
      }
      return outputs;
    }
    return jsi::Value::undefined();
  }

  void set(jsi::Runtime& rt, const jsi::PropNameID& prop, const jsi::Value&) override {
    throwJs(rt, "model is read-only (tried to set '" + prop.utf8(rt) + "')");
  }

  std::vector<jsi::PropNameID> getPropertyNames(jsi::Runtime& rt) override {
    std::vector<jsi::PropNameID> names;
    for (const char* n : {"schemaVersion", "exporterVersion", "sklearnVersion", "task", "classes", "outputClasses", "outputNames", "targets", "numFeatures",
                          "metadata", "featureNames", "featureTypes", "featureCategories", "optionalFeatures", "featureNamesOut",
                          "featureTypesOut", "steps", "methods", "hasSample", "isDisposed", "dispose", "selfTest"}) {
      names.push_back(jsi::PropNameID::forAscii(rt, n));
    }
    const bool async = dispatcher_ && &rt == home_;
    for (const MethodBinding& b : kMethods) {
      names.push_back(jsi::PropNameID::forAscii(rt, b.name));
      if (async) names.push_back(jsi::PropNameID::forAscii(rt, b.asyncName));
    }
    names.push_back(jsi::PropNameID::forAscii(rt, "score"));
    if (async) names.push_back(jsi::PropNameID::forAscii(rt, "selfTestAsync"));
    if (async) names.push_back(jsi::PropNameID::forAscii(rt, "scoreAsync"));
    return names;
  }

 private:
  std::mutex mu_;
  std::shared_ptr<Model> model_;  // guarded by mu_
  JsDispatcher dispatcher_;
  // Compared, never dereferenced: a worklet may outlive a reloaded JS runtime.
  const jsi::Runtime* home_;

  std::shared_ptr<Model> current() {
    std::lock_guard<std::mutex> lock(mu_);
    return model_;
  }

  std::shared_ptr<Model> requireModel(jsi::Runtime& rt) {
    std::shared_ptr<Model> m = current();
    if (!m) throwJs(rt, "model has been disposed", "disposed");
    return m;
  }

  // score(input, y, sampleWeight): the rows as for predict, y (targets
  // values per row: a classifier's class indices, which the TS wrapper
  // finds from the labels) and the weights as Float64Arrays, either
  // undefined. Always copied: score reads them all before it returns.
  struct ScoreCall {
    Input in;
    std::vector<double> y, weights;
  };

  static ScoreCall readScoreCall(jsi::Runtime& rt, const Model& m, const jsi::Value* args, size_t n, bool copy) {
    if (m.score == ScoreKind::None) {
      std::string list;
      for (const auto& name : m.methods) list += (list.empty() ? "" : ", ") + name;
      throwJs(rt, "this model has no score (it supports: " + list + ")", "no_method");
    }
    if (n < 1) throwJs(rt, "score requires an input");
    ScoreCall call;
    call.in = readInput(rt, m, Method::Predict, args[0], copy);
    const auto numbers = [&](size_t i, const char* what, size_t expected, std::vector<double>& out) {
      if (n <= i || args[i].isUndefined() || args[i].isNull()) return;
      if (!args[i].isObject() || !isInstanceOf(rt, args[i].asObject(rt), "Float64Array")) {
        throwJs(rt, std::string("score takes ") + what + " as a Float64Array");
      }
      const Float64View view = float64View(rt, args[i].asObject(rt), what);
      const size_t length = view.length;
      if (length != expected) {
        throwJs(rt, std::string(what) + " has " + std::to_string(length) + " values; the " +
                        std::to_string(call.in.rows) + " rows need " + std::to_string(expected));
      }
      if (length > 0) out.assign(view.data, view.data + length);
    };
    if (scoreTakesTargets(m)) numbers(1, "y", call.in.rows * m.targets, call.y);
    numbers(2, "sampleWeight", call.in.rows, call.weights);
    if (copy && call.in.data != call.in.owned.data()) {
      call.in.owned.assign(call.in.data, call.in.data + call.in.rows * m.numFeatures());
      call.in.data = call.in.owned.data();
    }
    return call;
  }

  static jsi::Value notInWorklet(jsi::Runtime& rt, const char* asyncName, const char* syncName) {
    const std::string message =
        std::string(asyncName) + " is not available in a worklet; call " + syncName + " instead";
    return fn(rt, asyncName, 1,
              [message](jsi::Runtime& rt, const jsi::Value&, const jsi::Value*, size_t) -> jsi::Value {
                throwJs(rt, message, "no_method");
              });
  }

  static void checkMethod(jsi::Runtime& rt, const Model& m, Method method) {
    if (!supports(m, method)) {
      std::string list;
      for (const auto& name : m.methods) list += (list.empty() ? "" : ", ") + name;
      throwJs(rt, std::string("this model has no ") + methodName(method) + " (it supports: " + list + ")", "no_method");
    }
  }

  // Runs on the JS thread. The output array is created before the input is
  // resolved, so a Float64Array input can be read in place.
  jsi::Value runSync(jsi::Runtime& rt, Method method, const jsi::Value* args, size_t count, const CallCache& cache) {
    std::shared_ptr<Model> m = requireModel(rt);
    checkMethod(rt, *m, method);
    if (count < 1) throwJs(rt, std::string(methodName(method)) + " requires an input");
    Input in = readInput(rt, *m, method, args[0], false, &cache);
    if (isPacked(method)) {
      // Rows of their own lengths, or pairs of rows, one after another
      // (runPacked()).
      std::vector<double> packed;
      try {
        if (in.rows > 0) packed = runPacked(*m, method, in.data, in.rows, in.strings.get());
      } catch (const std::exception& e) {
        throwJs(rt, e, ErrorPhase::Call);
      }
      double* p = nullptr;
      jsi::Object arr = makeFloat64Array(rt, packed.size(), p, &cache);
      if (!packed.empty()) std::memcpy(p, packed.data(), packed.size() * sizeof(double));
      return arr;
    }
    double* out = nullptr;
    jsi::Object result = makeFloat64Array(rt, in.rows * outputWidth(*m, method), out, &cache);
    if (in.data != in.owned.data() && in.rows > 0) {
      // Read in place from a Float64Array, whose buffer the allocation may
      // have moved: its values are found again (it was checked above).
      in.data = float64View(rt, args[0].asObject(rt), "Float64Array", &cache).data;
    }
    try {
      if (in.rows > 0) run(*m, method, in.data, in.rows, out, in.strings.get());
    } catch (const std::exception& e) {
      throwJs(rt, e, ErrorPhase::Call);
    }
    return methodResult(rt, *m, method, *in.strings, std::move(result), out, in.rows);
  }

  // Copies the input on the JS thread, computes on the worker pool (a large
  // batch is split over its workers; see runParallel) and resolves on the
  // JS thread.
  jsi::Value runAsync(jsi::Runtime& rt, Method method, const jsi::Value* args, size_t count) {
    return rejectOnThrow(rt, [&] { return startAsync(rt, method, args, count); });
  }

  jsi::Value startAsync(jsi::Runtime& rt, Method method, const jsi::Value* args, size_t count) {
    std::shared_ptr<Model> m = requireModel(rt);
    checkMethod(rt, *m, method);
    if (count < 1) throwJs(rt, std::string(methodName(method)) + " requires an input");
    auto in = std::make_shared<Input>(readInput(rt, *m, method, args[0], true));
    JsDispatcher dispatcher = dispatcher_;
    return makePromise(rt, [m, method, in, dispatcher](jsi::Runtime&, std::shared_ptr<Deferred> d) {
      runInBackground<std::vector<double>>(
          ErrorPhase::Call, dispatcher, std::move(d),
          [m, method, in]() {
            if (isPacked(method)) {
              return in->rows > 0 ? runPacked(*m, method, in->data, in->rows, in->strings.get(), &workerPool())
                                  : std::vector<double>();
            }
            std::vector<double> out(in->rows * outputWidth(*m, method));
            if (in->rows > 0) runParallel(*m, method, in->data, in->rows, out.data(), workerPool(), in->strings.get());
            return out;
          },
          [m, method, in](jsi::Runtime& rt, std::vector<double>& out) -> jsi::Value {
            double* p = nullptr;
            jsi::Object arr = makeFloat64Array(rt, out.size(), p);
            if (!out.empty()) std::memcpy(p, out.data(), out.size() * sizeof(double));
            return methodResult(rt, *m, method, *in->strings, std::move(arr), p, in->rows);
          });
    });
  }
};

// The expected SHA-256 a loader may take as its second argument: a string,
// or undefined / null for none. An empty string is refused, not taken as
// none: a server that sent no hash mustn't turn the check off.
std::string expectedHash(jsi::Runtime& rt, const jsi::Value* args, size_t count, const char* name) {
  if (count < 2 || args[1].isUndefined() || args[1].isNull()) return "";
  if (!args[1].isString()) throwJs(rt, std::string(name) + "() takes the expected SHA-256 as a string");
  std::string hash = args[1].asString(rt).utf8(rt);
  if (hash.empty()) throwJs(rt, "the expected SHA-256 must be 64 hex digits, not ''");
  return hash;
}

// The iterationRange load option (the third argument): [begin, end] of a
// boosted model's rounds, or none.
struct Rounds {
  bool given = false;
  double begin = 0, end = 0;
  void apply(Model& m) const {
    if (given) keepIterations(m, begin, end);
  }
};

Rounds iterationRangeArg(jsi::Runtime& rt, const jsi::Value* args, size_t count, const char* name) {
  Rounds r;
  if (count < 3 || args[2].isUndefined() || args[2].isNull()) return r;
  const std::string what = std::string(name) + "() takes iterationRange as [begin, end]";
  if (!args[2].isObject() || !args[2].asObject(rt).isArray(rt)) throwJs(rt, what);
  const jsi::Array a = args[2].asObject(rt).asArray(rt);
  if (a.size(rt) != 2) throwJs(rt, what);
  const jsi::Value b = a.getValueAtIndex(rt, 0), e = a.getValueAtIndex(rt, 1);
  if (!b.isNumber() || !e.isNumber()) throwJs(rt, what);
  r.given = true;
  r.begin = b.asNumber();
  r.end = e.asNumber();
  return r;
}

jsi::Value infoObject(jsi::Runtime& rt, const ModelInfo& info) {
  jsi::Object o(rt);
  o.setProperty(rt, "bytes", jsi::Value(static_cast<double>(info.bytes)));
  o.setProperty(rt, "schemaVersion", jsi::Value(info.schemaVersion));
  o.setProperty(rt, "exporterVersion", jsi::String::createFromUtf8(rt, info.exporterVersion));
  o.setProperty(rt, "sklearnVersion", jsi::String::createFromUtf8(rt, info.sklearnVersion));
  o.setProperty(rt, "task", jsi::String::createFromUtf8(rt, info.task));
  o.setProperty(rt, "methods", stringArray(rt, info.methods));
  o.setProperty(rt, "steps", stringArray(rt, info.steps));
  o.setProperty(rt, "unsupportedSteps", stringArray(rt, info.unsupportedSteps));
  o.setProperty(rt, "numFeatures", jsi::Value(static_cast<double>(info.numFeatures)));
  o.setProperty(rt, "hasSample", jsi::Value(info.hasSample));
  if (!info.metadata.empty()) {
    o.setProperty(rt, "metadata",
                  rt.global()
                      .getPropertyAsObject(rt, "JSON")
                      .getPropertyAsFunction(rt, "parse")
                      .call(rt, jsi::String::createFromUtf8(rt, info.metadata)));
  }
  o.setProperty(rt, "supported", jsi::Value(info.supported()));
  o.setProperty(rt, "problems", stringArray(rt, info.problems));
  return o;
}

// The model as JS sees it. To the collector a host object is a few bytes,
// whatever it holds, so a dropped model would wait for a collection the
// small JS heap gives no reason for: it is told the model's size (its
// file's, which is near enough), until dispose().
jsi::Value wrapModel(jsi::Runtime& rt, std::shared_ptr<Model> m, const JsDispatcher& dispatcher) {
  const size_t bytes = m->sourceBytes;
  jsi::Object object =
      jsi::Object::createFromHostObject(rt, std::make_shared<ModelHostObject>(std::move(m), dispatcher, rt));
  if (bytes > 0) object.setExternalMemoryPressure(rt, bytes);
  return object;
}

}  // namespace

void installLearnkit(jsi::Runtime& rt, JsDispatcher dispatcher) {
  jsi::Object api(rt);
  api.setProperty(rt, "version", jsi::String::createFromAscii(rt, kVersion));
  api.setProperty(rt, "schemaVersion", jsi::Value(kSchemaVersion));
  {
    std::vector<std::string> steps = supportedSteps();
    api.setProperty(rt, "supportedSteps", stringArray(rt, steps));
  }

  api.setProperty(
      rt, "loadModel",
      fn(rt, "loadModel", 1, [dispatcher](jsi::Runtime& rt, const jsi::Value&, const jsi::Value* args, size_t count) {
        if (count < 1) throwJs(rt, "loadModel() requires a model source");
        const std::string text = readModelSource(rt, args[0]);
        const std::string hash = expectedHash(rt, args, count, "loadModel");
        const Rounds rounds = iterationRangeArg(rt, args, count, "loadModel");
        std::shared_ptr<Model> m;
        try {
          m = loadModel(text.data(), text.size(), hash);
          rounds.apply(*m);
        } catch (const std::exception& e) {
          throwJs(rt, e, ErrorPhase::Load);
        }
        return wrapModel(rt, std::move(m), dispatcher);
      }));

  if (dispatcher) {
    api.setProperty(rt, "loadModelAsync",
                    fn(rt, "loadModelAsync", 1,
                       [dispatcher](jsi::Runtime& rt, const jsi::Value&, const jsi::Value* args, size_t count) {
                         return rejectOnThrow(rt, [&] {
                           if (count < 1) throwJs(rt, "loadModelAsync() requires a model source");
                           // Copied on the JS thread: the JS value can't be touched off it.
                           auto text = std::make_shared<std::string>(readModelSource(rt, args[0]));
                           std::string hash = expectedHash(rt, args, count, "loadModelAsync");
                           const Rounds rounds = iterationRangeArg(rt, args, count, "loadModelAsync");
                           return makePromise(rt, [dispatcher, text, hash, rounds](jsi::Runtime&,
                                                                                   std::shared_ptr<Deferred> d) {
                             runInBackground<std::shared_ptr<Model>>(
                                 ErrorPhase::Load, dispatcher, std::move(d),
                                 [text, hash, rounds]() {
                                   auto m = loadModel(text->data(), text->size(), hash);
                                   rounds.apply(*m);
                                   return m;
                                 },
                                 [dispatcher](jsi::Runtime& rt, std::shared_ptr<Model>& m) {
                                   return wrapModel(rt, m, dispatcher);
                                 });
                           });
                         });
                       }));
  }

  // From a path or file:// URI: read and parsed in native code, so a large
  // model's text never passes through JS.
  api.setProperty(rt, "loadModelFromFile",
                  fn(rt, "loadModelFromFile", 1,
                     [dispatcher](jsi::Runtime& rt, const jsi::Value&, const jsi::Value* args, size_t count) {
                       if (count < 1 || !args[0].isString()) throwJs(rt, "loadModelFromFile() requires a file path");
                       const std::string path = args[0].asString(rt).utf8(rt);
                       const std::string hash = expectedHash(rt, args, count, "loadModelFromFile");
                       const Rounds rounds = iterationRangeArg(rt, args, count, "loadModelFromFile");
                       std::shared_ptr<Model> m;
                       try {
                         m = loadModelFile(path, hash);
                         rounds.apply(*m);
                       } catch (const std::exception& e) {
                         throwJs(rt, e, ErrorPhase::Load);
                       }
                       return wrapModel(rt, std::move(m), dispatcher);
                     }));

  if (dispatcher) {
    api.setProperty(rt, "loadModelFromFileAsync",
                    fn(rt, "loadModelFromFileAsync", 1,
                       [dispatcher](jsi::Runtime& rt, const jsi::Value&, const jsi::Value* args, size_t count) {
                         return rejectOnThrow(rt, [&] {
                           if (count < 1 || !args[0].isString()) {
                             throwJs(rt, "loadModelFromFileAsync() requires a file path");
                           }
                           auto path = std::make_shared<std::string>(args[0].asString(rt).utf8(rt));
                           std::string hash = expectedHash(rt, args, count, "loadModelFromFileAsync");
                           const Rounds rounds = iterationRangeArg(rt, args, count, "loadModelFromFileAsync");
                           return makePromise(rt, [dispatcher, path, hash, rounds](jsi::Runtime&,
                                                                                   std::shared_ptr<Deferred> d) {
                             runInBackground<std::shared_ptr<Model>>(
                                 ErrorPhase::Load, dispatcher, std::move(d),
                                 [path, hash, rounds]() {
                                   auto m = loadModelFile(*path, hash);
                                   rounds.apply(*m);
                                   return m;
                                 },
                                 [dispatcher](jsi::Runtime& rt, std::shared_ptr<Model>& m) {
                                   return wrapModel(rt, m, dispatcher);
                                 });
                           });
                         });
                       }));
  }

  // What a file is, and whether this runtime can run it, without loading it.
  api.setProperty(
      rt, "inspectModelFile",
      fn(rt, "inspectModelFile", 1, [](jsi::Runtime& rt, const jsi::Value&, const jsi::Value* args, size_t count) {
        if (count < 1 || !args[0].isString()) throwJs(rt, "inspectModelFile() requires a file path");
        const std::string path = args[0].asString(rt).utf8(rt);
        ModelInfo info;
        try {
          info = inspectModelFile(path);
        } catch (const std::exception& e) {
          throwJs(rt, e, ErrorPhase::Load);
        }
        return infoObject(rt, info);
      }));
  if (dispatcher) {
    api.setProperty(rt, "inspectModelFileAsync",
                    fn(rt, "inspectModelFileAsync", 1,
                       [dispatcher](jsi::Runtime& rt, const jsi::Value&, const jsi::Value* args, size_t count) {
                         return rejectOnThrow(rt, [&] {
                           if (count < 1 || !args[0].isString()) {
                             throwJs(rt, "inspectModelFileAsync() requires a file path");
                           }
                           auto path = std::make_shared<std::string>(args[0].asString(rt).utf8(rt));
                           return makePromise(rt, [dispatcher, path](jsi::Runtime&, std::shared_ptr<Deferred> d) {
                             runInBackground<ModelInfo>(
                                 ErrorPhase::Load, dispatcher, std::move(d),
                                 [path]() { return inspectModelFile(*path); },
                                 [](jsi::Runtime& rt, ModelInfo& info) { return infoObject(rt, info); });
                           });
                         });
                       }));
  }

  rt.global().setProperty(rt, "__learnkit", std::move(api));
}

}  // namespace learnkit
