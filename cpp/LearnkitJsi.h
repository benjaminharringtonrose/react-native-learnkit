// JSI bindings for react-native-learnkit.
//
// installLearnkit() defines `globalThis.__learnkit`, the object the TypeScript
// API in src/ wraps. The bindings depend only on jsi.h so they can be tested in
// a bare Hermes runtime (test/jsi); the React Native integration lives in
// NativeLearnkitModule.
#pragma once

#include <jsi/jsi.h>

#include <functional>
#include <memory>

namespace learnkit {

// Schedules `fn` to run on the JS thread with the runtime. Used to settle
// promises after work done on a background thread.
using JsDispatcher = std::function<void(std::function<void(facebook::jsi::Runtime&)>&&)>;

// Installs `globalThis.__learnkit`. `dispatcher` may be empty, in which case
// the *Async functions are not installed.
void installLearnkit(facebook::jsi::Runtime& rt, JsDispatcher dispatcher);

}  // namespace learnkit
