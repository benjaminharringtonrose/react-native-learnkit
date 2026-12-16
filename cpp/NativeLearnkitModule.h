// Pure C++ TurboModule that installs the JSI bindings (see LearnkitJsi.h).
//
// The module exposes a single synchronous method, install(), which receives
// the jsi::Runtime directly and defines globalThis.__learnkit. It is linked
// automatically: on Android through react-native.config.js
// (cxxModuleHeaderName), on iOS through codegenConfig.ios.modulesProvider.
#pragma once

// Include only the C++ TurboModule headers. On Android the umbrella
// <React/NativeModuleCore.h> also pulls in JavaTurboModule/fbjni, which a pure
// C++ module neither needs nor links against.
#if __has_include(<ReactCommon/TurboModule.h>)
#include <ReactCommon/CallInvoker.h>
#include <ReactCommon/TurboModule.h>
#else
#include <React/NativeModuleCore.h>
#endif

#include <memory>
#include <string>

namespace facebook::react {

class NativeLearnkitModule : public TurboModule {
 public:
  static constexpr const char* kModuleName = "Learnkit";

  explicit NativeLearnkitModule(std::shared_ptr<CallInvoker> jsInvoker);

 private:
  static jsi::Value install(jsi::Runtime& rt, TurboModule& module, const jsi::Value* args, size_t count);
};

}  // namespace facebook::react
