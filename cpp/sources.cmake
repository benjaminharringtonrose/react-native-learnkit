# The C++ sources, listed once. Included by cpp/CMakeLists.txt (Android),
# test/cpp, test/jsi and test/fuzz; the podspec, Package.swift and the
# WebAssembly build take the directory instead. A new .cpp file goes here.
#
# LEARNKIT_CORE_SOURCES: the core, C++17, no JSI (also built as WebAssembly).
# LEARNKIT_JSI_SOURCES: the JSI bindings and the TurboModule shim (C++20).
set(LEARNKIT_CORE_SOURCES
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
  ${CMAKE_CURRENT_LIST_DIR}/Vectorizers.cpp)

set(LEARNKIT_JSI_SOURCES
  ${CMAKE_CURRENT_LIST_DIR}/LearnkitJsi.cpp
  ${CMAKE_CURRENT_LIST_DIR}/NativeLearnkitModule.cpp)

# Every .cpp in cpp/ must be in one of the lists: a file added to the
# directory but not here would build on iOS and the web and not on Android.
file(GLOB _learnkit_all_cpp ${CMAKE_CURRENT_LIST_DIR}/*.cpp)
foreach(_f ${_learnkit_all_cpp})
  if(NOT _f IN_LIST LEARNKIT_CORE_SOURCES AND NOT _f IN_LIST LEARNKIT_JSI_SOURCES)
    message(FATAL_ERROR "${_f} is not listed in ${CMAKE_CURRENT_LIST_FILE}")
  endif()
endforeach()
