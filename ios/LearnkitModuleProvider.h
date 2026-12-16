#import <Foundation/Foundation.h>
#import <ReactCommon/RCTTurboModule.h>

NS_ASSUME_NONNULL_BEGIN

// Registered in package.json (codegenConfig.ios.modulesProvider) so React
// Native can create the pure C++ NativeLearnkitModule.
@interface LearnkitModuleProvider : NSObject <RCTModuleProvider>
@end

NS_ASSUME_NONNULL_END
