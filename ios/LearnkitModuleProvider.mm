#import "LearnkitModuleProvider.h"

#import "NativeLearnkitModule.h"

@implementation LearnkitModuleProvider

- (std::shared_ptr<facebook::react::TurboModule>)getTurboModule:
    (const facebook::react::ObjCTurboModule::InitParams&)params {
  return std::make_shared<facebook::react::NativeLearnkitModule>(params.jsInvoker);
}

@end
