require "json"

package = JSON.parse(File.read(File.join(__dir__, "package.json")))

Pod::Spec.new do |s|
  s.name         = "react-native-learnkit"
  s.version      = package["version"]
  s.summary      = package["description"]
  s.homepage     = "https://github.com/benjaminharringtonrose/react-native-learnkit"
  s.license      = package["license"]
  s.authors      = "react-native-learnkit contributors"
  s.platforms    = { :ios => min_ios_version_supported }
  s.source       = { :git => "https://github.com/benjaminharringtonrose/react-native-learnkit.git", :tag => "v#{s.version}" }

  s.source_files = "ios/**/*.{h,m,mm}", "cpp/**/*.{h,cpp}"
  s.private_header_files = "cpp/**/*.h"

  s.pod_target_xcconfig = {
    "CLANG_CXX_LANGUAGE_STANDARD" => "c++20",
    "HEADER_SEARCH_PATHS" => "\"$(PODS_TARGET_SRCROOT)/cpp\"",
    "GCC_OPTIMIZATION_LEVEL" => "3"
  }

  # Adds React-Core, ReactCommon/turbomodule/core, codegen and the other
  # New Architecture dependencies.
  install_modules_dependencies(s)
end
