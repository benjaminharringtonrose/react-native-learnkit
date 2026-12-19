# Built by the React Native app on Android through autolinking
# (react-native.config.js -> cxxModuleCMakeListsPath). Defines the
# `react-native-learnkit` target that the app's libappmodules links against.
cmake_minimum_required(VERSION 3.13)
set(CMAKE_VERBOSE_MAKEFILE on)

add_library(react-native-learnkit STATIC
  ${CMAKE_CURRENT_LIST_DIR}/JsonValue.cpp
  ${CMAKE_CURRENT_LIST_DIR}/Model.cpp
  ${CMAKE_CURRENT_LIST_DIR}/Clustering.cpp
  ${CMAKE_CURRENT_LIST_DIR}/Decomposition.cpp
  ${CMAKE_CURRENT_LIST_DIR}/Projections.cpp
  ${CMAKE_CURRENT_LIST_DIR}/Solvers.cpp
  ${CMAKE_CURRENT_LIST_DIR}/Probabilistic.cpp
  ${CMAKE_CURRENT_LIST_DIR}/GaussianProcess.cpp
  ${CMAKE_CURRENT_LIST_DIR}/Preprocessing.cpp
  ${CMAKE_CURRENT_LIST_DIR}/Steps.cpp
  ${CMAKE_CURRENT_LIST_DIR}/Trees.cpp
  ${CMAKE_CURRENT_LIST_DIR}/Encoders.cpp
  ${CMAKE_CURRENT_LIST_DIR}/Ensembles.cpp
  ${CMAKE_CURRENT_LIST_DIR}/NaiveBayes.cpp
  ${CMAKE_CURRENT_LIST_DIR}/Imputers.cpp
  ${CMAKE_CURRENT_LIST_DIR}/Neighbors.cpp
  ${CMAKE_CURRENT_LIST_DIR}/Svm.cpp
  ${CMAKE_CURRENT_LIST_DIR}/Mlp.cpp
  ${CMAKE_CURRENT_LIST_DIR}/Boosters.cpp
  ${CMAKE_CURRENT_LIST_DIR}/CatBoost.cpp
  ${CMAKE_CURRENT_LIST_DIR}/Inference.cpp
  ${CMAKE_CURRENT_LIST_DIR}/Inspect.cpp
  ${CMAKE_CURRENT_LIST_DIR}/Packed.cpp
  ${CMAKE_CURRENT_LIST_DIR}/Sha256.cpp
  ${CMAKE_CURRENT_LIST_DIR}/Text.cpp
  ${CMAKE_CURRENT_LIST_DIR}/Vectorizers.cpp
  ${CMAKE_CURRENT_LIST_DIR}/LearnkitJsi.cpp
  ${CMAKE_CURRENT_LIST_DIR}/NativeLearnkitModule.cpp)

target_include_directories(react-native-learnkit PUBLIC ${CMAKE_CURRENT_LIST_DIR})
target_compile_features(react-native-learnkit PRIVATE cxx_std_20)
target_compile_options(react-native-learnkit PRIVATE -O3 -fexceptions -frtti -Wall -ffp-contract=off)

# The app's CMake (ReactNative-application.cmake) provides these prefab targets.
target_link_libraries(react-native-learnkit
  jsi
  reactnative)
