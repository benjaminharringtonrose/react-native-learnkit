// Runs test/jsi/*.js inside a real Hermes runtime with the react-native-learnkit
// JSI bindings installed. Exercises the exact code that ships in the app
// (cpp/LearnkitJsi.cpp), minus the React Native TurboModule shim.
//
// Globals provided to the scripts:
//   print(...)                 write a line to stdout
//   readText(path) -> string
//   readBytes(path) -> ArrayBuffer
//   FIXTURES                   test files directory (test/format)
//   LIB                        directory of the compiled TypeScript (lib/commonjs)
//   evalModule(path, require)  evaluate a CommonJS file, returns module.exports
#include <hermes/hermes.h>
#include <jsi/instrumentation.h>
#include <jsi/jsi.h>

#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <deque>
#include <fstream>
#include <functional>
#include <iostream>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "LearnkitJsi.h"

namespace jsi = facebook::jsi;

static std::string readFile(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) throw std::runtime_error("cannot read " + path);
  std::stringstream ss;
  ss << in.rdbuf();
  return ss.str();
}

class OwnedBuffer : public jsi::Buffer {
 public:
  explicit OwnedBuffer(std::string s) : s_(std::move(s)) {}
  size_t size() const override { return s_.size(); }
  const uint8_t* data() const override { return reinterpret_cast<const uint8_t*>(s_.data()); }

 private:
  std::string s_;
};

// Work posted from background threads, run on the "JS thread" (main).
struct Queue {
  std::mutex mu;
  std::condition_variable cv;
  std::deque<std::function<void(jsi::Runtime&)>> items;
};

int main(int argc, char** argv) {
  if (argc < 4) {
    std::fprintf(stderr, "usage: jsi_host <script.js> <test files dir> <lib dir>\n");
    return 2;
  }
  auto config = ::hermes::vm::RuntimeConfig::Builder().withMicrotaskQueue(true).build();
  std::unique_ptr<facebook::hermes::HermesRuntime> runtime = facebook::hermes::makeHermesRuntime(config);
  jsi::Runtime& rt = *runtime;

  auto queue = std::make_shared<Queue>();
  learnkit::installLearnkit(rt, [queue](std::function<void(jsi::Runtime&)>&& work) {
    {
      std::lock_guard<std::mutex> lock(queue->mu);
      queue->items.push_back(std::move(work));
    }
    queue->cv.notify_one();
  });

  jsi::Object g = rt.global();
  g.setProperty(rt, "FIXTURES", jsi::String::createFromUtf8(rt, argv[2]));
  g.setProperty(rt, "LIB", jsi::String::createFromUtf8(rt, argv[3]));
  // The memory outside the JS heap the collector has been told of.
  g.setProperty(rt, "externalBytes",
                jsi::Function::createFromHostFunction(
                    rt, jsi::PropNameID::forAscii(rt, "externalBytes"), 0,
                    [](jsi::Runtime& rt, const jsi::Value&, const jsi::Value*, size_t) -> jsi::Value {
                      const auto info = rt.instrumentation().getHeapInfo(false);
                      const auto it = info.find("hermes_externalBytes");
                      return it == info.end() ? jsi::Value::undefined() : jsi::Value(static_cast<double>(it->second));
                    }));
  g.setProperty(
      rt, "print",
      jsi::Function::createFromHostFunction(rt, jsi::PropNameID::forAscii(rt, "print"), 1,
                                            [](jsi::Runtime& rt, const jsi::Value&, const jsi::Value* args, size_t n) {
                                              std::string line;
                                              for (size_t i = 0; i < n; ++i) {
                                                if (i) line += " ";
                                                line += args[i].toString(rt).utf8(rt);
                                              }
                                              std::printf("%s\n", line.c_str());
                                              std::fflush(stdout);
                                              return jsi::Value::undefined();
                                            }));
  // setTimeout(fn): runs fn from the event loop below, after work already
  // queued (the delay is ignored). The wrapper yields with it between chunks.
  g.setProperty(rt, "setTimeout",
                jsi::Function::createFromHostFunction(
                    rt, jsi::PropNameID::forAscii(rt, "setTimeout"), 1,
                    [queue](jsi::Runtime& rt, const jsi::Value&, const jsi::Value* args, size_t n) {
                      if (n < 1 || !args[0].isObject()) throw jsi::JSError(rt, "setTimeout needs a function");
                      auto fn = std::make_shared<jsi::Function>(args[0].asObject(rt).asFunction(rt));
                      {
                        std::lock_guard<std::mutex> lock(queue->mu);
                        queue->items.push_back([fn](jsi::Runtime& rt) { fn->call(rt); });
                      }
                      queue->cv.notify_one();
                      return jsi::Value::undefined();
                    }));
  // performance.now(), as React Native provides it.
  {
    jsi::Object performance(rt);
    const auto start = std::chrono::steady_clock::now();
    performance.setProperty(
        rt, "now",
        jsi::Function::createFromHostFunction(
            rt, jsi::PropNameID::forAscii(rt, "now"), 0,
            [start](jsi::Runtime&, const jsi::Value&, const jsi::Value*, size_t) {
              return jsi::Value(
                  std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count());
            }));
    g.setProperty(rt, "performance", performance);
  }
  g.setProperty(rt, "readText",
                jsi::Function::createFromHostFunction(
                    rt, jsi::PropNameID::forAscii(rt, "readText"), 1,
                    [](jsi::Runtime& rt, const jsi::Value&, const jsi::Value* args, size_t) {
                      return jsi::String::createFromUtf8(rt, readFile(args[0].asString(rt).utf8(rt)));
                    }));
  g.setProperty(rt, "readBytes",
                jsi::Function::createFromHostFunction(
                    rt, jsi::PropNameID::forAscii(rt, "readBytes"), 1,
                    [](jsi::Runtime& rt, const jsi::Value&, const jsi::Value* args, size_t) {
                      std::string bytes = readFile(args[0].asString(rt).utf8(rt));
                      jsi::Function ctor = rt.global().getPropertyAsFunction(rt, "ArrayBuffer");
                      jsi::Object ab = ctor.callAsConstructor(rt, static_cast<double>(bytes.size())).asObject(rt);
                      jsi::ArrayBuffer buf = ab.getArrayBuffer(rt);
                      std::copy(bytes.begin(), bytes.end(), buf.data(rt));
                      return jsi::Value(std::move(ab));
                    }));
  // runInWorklet(model, source, done): what react-native-worklets does with a
  // host object captured by a worklet. A new thread with its own Hermes
  // runtime wraps the same C++ host object as the global `model`, then runs
  // `source` as a function body; done(result, error) is called back here on
  // the JS thread with the returned string or the error message.
  // Worklets run one at a time (each still alongside the JS thread): Hermes
  // isn't built with TSan, and two runtimes starting at once trip it on Linux.
  auto workletThreads = std::make_shared<std::vector<std::thread>>();
  auto workletMutex = std::make_shared<std::mutex>();
  g.setProperty(
      rt, "runInWorklet",
      jsi::Function::createFromHostFunction(
          rt, jsi::PropNameID::forAscii(rt, "runInWorklet"), 3,
          [queue, workletThreads, workletMutex](jsi::Runtime& rt, const jsi::Value&, const jsi::Value* args, size_t n) {
            if (n < 3) throw jsi::JSError(rt, "runInWorklet(model, source, done)");
            std::shared_ptr<jsi::HostObject> host = args[0].asObject(rt).getHostObject(rt);
            std::string source = args[1].asString(rt).utf8(rt);
            auto done = std::make_shared<jsi::Function>(args[2].asObject(rt).asFunction(rt));
            workletThreads->emplace_back([queue, host, source, done, workletMutex]() {
              std::string result, error;
              std::unique_lock<std::mutex> one(*workletMutex);
              try {
                std::unique_ptr<facebook::hermes::HermesRuntime> worklet = facebook::hermes::makeHermesRuntime();
                jsi::Runtime& wrt = *worklet;
                wrt.global().setProperty(wrt, "model", jsi::Object::createFromHostObject(wrt, host));
                const std::string src = "(function () {\n" + source + "\n})";
                jsi::Function body =
                    wrt.evaluateJavaScript(std::make_shared<OwnedBuffer>(src), "worklet").asObject(wrt).asFunction(wrt);
                result = body.call(wrt).toString(wrt).utf8(wrt);
              } catch (const jsi::JSError& e) {
                error = e.getMessage();
              } catch (const std::exception& e) {
                error = e.what();
              }
              one.unlock();
              {
                std::lock_guard<std::mutex> lock(queue->mu);
                queue->items.push_back([done, result, error](jsi::Runtime& rt) {
                  done->call(rt,
                             error.empty() ? jsi::Value(jsi::String::createFromUtf8(rt, result)) : jsi::Value::null(),
                             error.empty() ? jsi::Value::null() : jsi::Value(jsi::String::createFromUtf8(rt, error)));
                });
              }
              queue->cv.notify_one();
            });
            return jsi::Value::undefined();
          }));
  g.setProperty(rt, "evalModule",
                jsi::Function::createFromHostFunction(
                    rt, jsi::PropNameID::forAscii(rt, "evalModule"), 2,
                    [](jsi::Runtime& rt, const jsi::Value&, const jsi::Value* args, size_t) {
                      const std::string path = args[0].asString(rt).utf8(rt);
                      const std::string src = "(function (module, exports, require) {\n" + readFile(path) + "\n})";
                      jsi::Function wrapper =
                          rt.evaluateJavaScript(std::make_shared<OwnedBuffer>(src), path).asObject(rt).asFunction(rt);
                      jsi::Object module(rt);
                      jsi::Object exports(rt);
                      module.setProperty(rt, "exports", exports);
                      wrapper.call(rt, module, exports, args[1]);
                      return module.getProperty(rt, "exports");
                    }));

  int exitCode = 0;
  try {
    const std::string script = argv[1];
    rt.evaluateJavaScript(std::make_shared<OwnedBuffer>(readFile(script)), script);
    rt.drainMicrotasks();

    // Event loop: run posted work until the script reports completion.
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(60);
    while (true) {
      jsi::Value done = rt.global().getProperty(rt, "__testsDone");
      if (done.isBool() && done.getBool()) break;
      std::function<void(jsi::Runtime&)> work;
      {
        std::unique_lock<std::mutex> lock(queue->mu);
        queue->cv.wait_until(lock, deadline, [&] { return !queue->items.empty(); });
        if (queue->items.empty()) {
          std::fprintf(stderr, "timed out waiting for async work\n");
          exitCode = 1;
          break;
        }
        work = std::move(queue->items.front());
        queue->items.pop_front();
      }
      work(rt);
      rt.drainMicrotasks();
    }
    jsi::Value failures = rt.global().getProperty(rt, "__testFailures");
    if (!failures.isNumber() || failures.asNumber() != 0) exitCode = 1;
  } catch (const jsi::JSError& e) {
    std::fprintf(stderr, "uncaught JS error: %s\n%s\n", e.getMessage().c_str(), e.getStack().c_str());
    exitCode = 1;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    exitCode = 1;
  }
  for (std::thread& t : *workletThreads) t.join();
  // Queued work may hold JS values: free it while the runtime is alive.
  {
    std::lock_guard<std::mutex> lock(queue->mu);
    queue->items.clear();
  }
  return exitCode;
}
