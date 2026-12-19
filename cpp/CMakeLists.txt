# Built by the React Native app on Android through autolinking
# (react-native.config.js -> cxxModuleCMakeListsPath). Defines the
# `react-native-learnkit` target that the app's libappmodules links against.
cmake_minimum_required(VERSION 3.13)
set(CMAKE_VERBOSE_MAKEFILE on)

include(${CMAKE_CURRENT_LIST_DIR}/sources.cmake)
add_library(react-native-learnkit STATIC ${LEARNKIT_CORE_SOURCES} ${LEARNKIT_JSI_SOURCES})

target_include_directories(react-native-learnkit PUBLIC ${CMAKE_CURRENT_LIST_DIR})
target_compile_features(react-native-learnkit PRIVATE cxx_std_20)
target_compile_options(react-native-learnkit PRIVATE -O3 -fexceptions -frtti -Wall -ffp-contract=off)

# The app's CMake (ReactNative-application.cmake) provides these prefab targets.
target_link_libraries(react-native-learnkit
  jsi
  reactnative)
