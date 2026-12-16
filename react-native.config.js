/**
 * react-native-learnkit is a pure C++ TurboModule. On Android there is no
 * Gradle project: autolinking adds cpp/CMakeLists.txt to the app's native
 * build and registers NativeLearnkitModule with the TurboModule manager.
 * iOS is handled by Package.swift (Swift Package Manager apps) or the podspec
 * (CocoaPods apps), plus codegenConfig.ios.modulesProvider.
 */
module.exports = {
  dependency: {
    platforms: {
      android: {
        sourceDir: 'cpp',
        cxxModuleCMakeListsPath: 'CMakeLists.txt',
        cxxModuleCMakeListsModuleName: 'react-native-learnkit',
        cxxModuleHeaderName: 'NativeLearnkitModule',
      },
    },
  },
};
