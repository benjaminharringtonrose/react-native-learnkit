# Runs the JSI bindings inside a real Hermes runtime.
#
#   cmake -S test/jsi -B build/jsi -DHERMES_SRC=/path/to/hermes -DHERMES_BUILD=/path/to/hermes/build
#   cmake --build build/jsi && ./build/jsi/jsi_host test/jsi/jsi_test.js test/format lib/commonjs
#
# HERMES_BUILD must contain lib/libhermesvm.so (ninja -C build lib/libhermesvm.so).
# scripts/test-jsi.sh does all of this.
cmake_minimum_required(VERSION 3.13)
project(learnkit_jsi_tests CXX)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE RelWithDebInfo)
endif()

if(NOT HERMES_SRC OR NOT HERMES_BUILD)
  message(FATAL_ERROR "Set HERMES_SRC and HERMES_BUILD")
endif()

set(LEARNKIT_CPP ${CMAKE_CURRENT_SOURCE_DIR}/../../cpp)
add_executable(jsi_host
  jsi_host.cpp
  ${LEARNKIT_CPP}/JsonValue.cpp
  ${LEARNKIT_CPP}/Model.cpp
  ${LEARNKIT_CPP}/Clustering.cpp
  ${LEARNKIT_CPP}/Decomposition.cpp
  ${LEARNKIT_CPP}/Projections.cpp
  ${LEARNKIT_CPP}/Solvers.cpp
  ${LEARNKIT_CPP}/Probabilistic.cpp
  ${LEARNKIT_CPP}/GaussianProcess.cpp
  ${LEARNKIT_CPP}/Preprocessing.cpp
  ${LEARNKIT_CPP}/Steps.cpp
  ${LEARNKIT_CPP}/Trees.cpp
  ${LEARNKIT_CPP}/Encoders.cpp
  ${LEARNKIT_CPP}/Ensembles.cpp
  ${LEARNKIT_CPP}/NaiveBayes.cpp
  ${LEARNKIT_CPP}/Imputers.cpp
  ${LEARNKIT_CPP}/Neighbors.cpp
  ${LEARNKIT_CPP}/Svm.cpp
  ${LEARNKIT_CPP}/Mlp.cpp
  ${LEARNKIT_CPP}/Boosters.cpp
  ${LEARNKIT_CPP}/CatBoost.cpp
  ${LEARNKIT_CPP}/Inference.cpp
  ${LEARNKIT_CPP}/Inspect.cpp
  ${LEARNKIT_CPP}/Packed.cpp
  ${LEARNKIT_CPP}/Sha256.cpp
  ${LEARNKIT_CPP}/Text.cpp
  ${LEARNKIT_CPP}/Vectorizers.cpp
  ${LEARNKIT_CPP}/LearnkitJsi.cpp)
target_include_directories(jsi_host PRIVATE
  ${LEARNKIT_CPP}
  ${HERMES_SRC}/API
  ${HERMES_SRC}/API/jsi
  ${HERMES_SRC}/public
  ${HERMES_BUILD}/include)
target_link_directories(jsi_host PRIVATE ${HERMES_BUILD}/lib ${HERMES_BUILD}/jsi)
target_link_libraries(jsi_host PRIVATE hermesvm pthread)
set_target_properties(jsi_host PROPERTIES BUILD_RPATH ${HERMES_BUILD}/lib)
target_compile_options(jsi_host PRIVATE -ffp-contract=off)

option(LEARNKIT_SANITIZE "Build with address + undefined behaviour sanitizers" OFF)
if(LEARNKIT_SANITIZE)
  target_compile_options(jsi_host PRIVATE -fsanitize=address,undefined -fno-omit-frame-pointer)
  target_link_options(jsi_host PRIVATE -fsanitize=address,undefined)
endif()
# Thread sanitizer for the learnkit code (Hermes itself is not instrumented):
# the worklet tests call one model from two runtimes on two threads.
option(LEARNKIT_TSAN "Build with the thread sanitizer" OFF)
if(LEARNKIT_TSAN)
  target_compile_options(jsi_host PRIVATE -fsanitize=thread -fno-omit-frame-pointer)
  target_link_options(jsi_host PRIVATE -fsanitize=thread)
endif()
