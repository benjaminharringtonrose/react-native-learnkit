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
    }
  });
  return jsi::Value(true);
}

}  // namespace facebook::react
