#include "NativeLearnkitModule.h"

#include "LearnkitJsi.h"

namespace facebook::react {

NativeLearnkitModule::NativeLearnkitModule(std::shared_ptr<CallInvoker> jsInvoker)
    : TurboModule(kModuleName, std::move(jsInvoker)) {
  methodMap_["install"] = MethodMetadata{0, &NativeLearnkitModule::install};
}

jsi::Value NativeLearnkitModule::install(jsi::Runtime& rt, TurboModule& module, const jsi::Value*, size_t) {
  auto& self = static_cast<NativeLearnkitModule&>(module);
  std::weak_ptr<CallInvoker> weakInvoker = self.jsInvoker_;
  learnkit::installLearnkit(rt, [weakInvoker](std::function<void(jsi::Runtime&)>&& work) {
    if (auto invoker = weakInvoker.lock()) {
      invoker->invokeAsync(std::move(work));
    } else {
      // The runtime is going or gone (a reload). `work` holds its promise's
      // resolve and reject, which mustn't be destroyed here, off the JS
      // thread and maybe after the runtime: leak them instead (one small
      // allocation per call in flight at a reload).
      new std::function<void(jsi::Runtime&)>(std::move(work));
    }
  });
  return jsi::Value(true);
}

}  // namespace facebook::react
