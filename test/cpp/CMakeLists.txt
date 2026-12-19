cmake_minimum_required(VERSION 3.13)
project(learnkit_tests CXX)
# The core (JsonValue, Model) must stay C++17; only the JSI layer uses C++20.
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

set(LEARNKIT_CPP ${CMAKE_CURRENT_SOURCE_DIR}/../../cpp)
add_executable(learnkit_test
  learnkit_test.cpp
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
  ${LEARNKIT_CPP}/Vectorizers.cpp)
target_include_directories(learnkit_test PRIVATE ${LEARNKIT_CPP})
# runParallel() starts threads.
find_package(Threads REQUIRED)
target_link_libraries(learnkit_test PRIVATE Threads::Threads)
# No fused multiply-add: the transformers must round exactly as numpy does.
target_compile_options(learnkit_test PRIVATE -Wall -Wextra -Wpedantic -ffp-contract=off)

option(LEARNKIT_SANITIZE "Build with address + undefined behaviour sanitizers" OFF)
if(LEARNKIT_SANITIZE)
  target_compile_options(learnkit_test PRIVATE -fsanitize=address,undefined -fno-omit-frame-pointer)
  target_link_options(learnkit_test PRIVATE -fsanitize=address,undefined)
endif()

# Data races in runParallel(). Can't be combined with LEARNKIT_SANITIZE.
option(LEARNKIT_TSAN "Build with the thread sanitizer" OFF)
if(LEARNKIT_TSAN)
  target_compile_options(learnkit_test PRIVATE -fsanitize=thread -fno-omit-frame-pointer)
  target_link_options(learnkit_test PRIVATE -fsanitize=thread)
endif()
