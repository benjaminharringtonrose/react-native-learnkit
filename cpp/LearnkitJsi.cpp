#include "LearnkitJsi.h"

#include <exception>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "Model.h"

namespace learnkit {

namespace jsi = facebook::jsi;

namespace {

// Keep in step with package.json "version"; the release workflow checks both.
constexpr const char* kVersion = "0.0.1";
constexpr const char* kErrorPrefix = "[react-native-learnkit] ";

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

jsi::Function fn(jsi::Runtime& rt, const char* name, unsigned int argc, jsi::HostFunctionType body) {
  return jsi::Function::createFromHostFunction(rt, jsi::PropNameID::forAscii(rt, name), argc, std::move(body));
}

[[noreturn]] void throwJs(jsi::Runtime& rt, const std::string& msg) {
  throw jsi::JSError(rt, kErrorPrefix + msg);
}

jsi::Object makeError(jsi::Runtime& rt, const std::string& msg) {
  return rt.global()
      .getPropertyAsFunction(rt, "Error")
      .callAsConstructor(rt, jsi::String::createFromUtf8(rt, kErrorPrefix + msg))
      .asObject(rt);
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

void rejectWith(jsi::Runtime& rt, const std::shared_ptr<Deferred>& d, const std::string& msg) {
  d->reject.asObject(rt).asFunction(rt).call(rt, makeError(rt, msg));
}

// Runs `work` on a detached thread, then `finish` on the JS thread through the
// dispatcher. Nothing that touches jsi:: runs off the JS thread.
template <typename Result>
void runInBackground(JsDispatcher dispatcher, std::shared_ptr<Deferred> deferred, std::function<Result()> work,
                     std::function<jsi::Value(jsi::Runtime&, Result&)> finish) {
  std::thread([dispatcher = std::move(dispatcher), deferred = std::move(deferred), work = std::move(work),
               finish = std::move(finish)]() mutable {
    auto result = std::make_shared<Result>();
    std::string error;
    try {
      *result = work();
    } catch (const std::exception& e) {
      error = e.what();
      if (error.empty()) error = "unknown error";
    } catch (...) {
      error = "unknown error";
    }
    dispatcher([deferred = std::move(deferred), result = std::move(result), error = std::move(error),
                finish = std::move(finish)](jsi::Runtime& rt) {
      if (!error.empty()) {
        rejectWith(rt, deferred, error);
        return;
      }
      try {
        jsi::Value v = finish(rt, *result);
        deferred->resolve.asObject(rt).asFunction(rt).call(rt, v);
      } catch (const jsi::JSError& e) {
        deferred->reject.asObject(rt).asFunction(rt).call(rt, jsi::Value(rt, e.value()));
      } catch (const std::exception& e) {
        rejectWith(rt, deferred, e.what());
      }
    });
  }).detach();
}

// ---------------------------------------------------------------------------
// Model host object
// ---------------------------------------------------------------------------

class ModelHostObject : public jsi::HostObject, public std::enable_shared_from_this<ModelHostObject> {
 public:
  explicit ModelHostObject(std::shared_ptr<Model> model) : model_(std::move(model)) {}

  jsi::Value get(jsi::Runtime& rt, const jsi::PropNameID& prop) override {
    const std::string name = prop.utf8(rt);
    if (name == "isDisposed") return jsi::Value(model_ == nullptr);
    if (name == "dispose") {
      auto self = shared_from_this();
      return fn(rt, "dispose", 0, [self](jsi::Runtime&, const jsi::Value&, const jsi::Value*, size_t) {
        self->model_.reset();
        return jsi::Value::undefined();
      });
    }

    const Model* m = model_.get();
    if (!m) return jsi::Value::undefined();
    if (name == "schemaVersion") return jsi::Value(m->schemaVersion);
    if (name == "exporterVersion") return jsi::String::createFromUtf8(rt, m->exporterVersion);
    if (name == "sklearnVersion") return jsi::String::createFromUtf8(rt, m->sklearnVersion);
    if (name == "task") return jsi::String::createFromAscii(rt, taskName(m->task));
    if (name == "hasSample") return jsi::Value(m->hasSample);
    if (name == "methods") return stringArray(rt, m->methods);
    if (name == "featureNames") {
      std::vector<std::string> names;
      for (const auto& f : m->features) names.push_back(f.name);
      return stringArray(rt, names);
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
      if (m->task != Task::Classification) return jsi::Value::undefined();
      jsi::Array arr(rt, m->classes.size());
      for (size_t i = 0; i < m->classes.size(); ++i) {
        const Label& c = m->classes[i];
        if (c.isNumber)
          arr.setValueAtIndex(rt, i, jsi::Value(c.number));
        else
          arr.setValueAtIndex(rt, i, jsi::String::createFromUtf8(rt, c.text));
      }
      return arr;
    }
    return jsi::Value::undefined();
  }

  void set(jsi::Runtime& rt, const jsi::PropNameID& prop, const jsi::Value&) override {
    throwJs(rt, "model is read-only (tried to set '" + prop.utf8(rt) + "')");
  }

  std::vector<jsi::PropNameID> getPropertyNames(jsi::Runtime& rt) override {
    std::vector<jsi::PropNameID> names;
    for (const char* n : {"schemaVersion", "exporterVersion", "sklearnVersion", "task", "classes", "featureNames",
                          "featureTypes", "steps", "methods", "hasSample", "isDisposed", "dispose"}) {
      names.push_back(jsi::PropNameID::forAscii(rt, n));
    }
    return names;
  }

 private:
  std::shared_ptr<Model> model_;
};

jsi::Value wrapModel(jsi::Runtime& rt, std::shared_ptr<Model> m) {
  return jsi::Object::createFromHostObject(rt, std::make_shared<ModelHostObject>(std::move(m)));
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

  api.setProperty(rt, "loadModel",
                  fn(rt, "loadModel", 1, [](jsi::Runtime& rt, const jsi::Value&, const jsi::Value* args, size_t count) {
                    if (count < 1) throwJs(rt, "loadModel() requires a model source");
                    const std::string text = readModelSource(rt, args[0]);
                    std::shared_ptr<Model> m;
                    try {
                      m = loadModel(text.data(), text.size());
                    } catch (const std::exception& e) {
                      throwJs(rt, e.what());
                    }
                    return wrapModel(rt, std::move(m));
                  }));

  if (dispatcher) {
    api.setProperty(rt, "loadModelAsync",
                    fn(rt, "loadModelAsync", 1,
                       [dispatcher](jsi::Runtime& rt, const jsi::Value&, const jsi::Value* args, size_t count) {
                         if (count < 1) throwJs(rt, "loadModelAsync() requires a model source");
                         // Copied on the JS thread: the JS value can't be touched off it.
                         auto text = std::make_shared<std::string>(readModelSource(rt, args[0]));
                         return makePromise(rt, [dispatcher, text](jsi::Runtime&, std::shared_ptr<Deferred> d) {
                           runInBackground<std::shared_ptr<Model>>(
                               dispatcher, std::move(d), [text]() { return loadModel(text->data(), text->size()); },
                               [](jsi::Runtime& rt, std::shared_ptr<Model>& m) { return wrapModel(rt, m); });
                         });
                       }));
  }

  rt.global().setProperty(rt, "__learnkit", std::move(api));
}

}  // namespace learnkit
