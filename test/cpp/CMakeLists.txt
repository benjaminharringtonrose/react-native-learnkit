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
  ${LEARNKIT_CPP}/Steps.cpp
  ${LEARNKIT_CPP}/Trees.cpp
  ${LEARNKIT_CPP}/Encoders.cpp
  ${LEARNKIT_CPP}/NaiveBayes.cpp
  ${LEARNKIT_CPP}/Inference.cpp)
target_include_directories(learnkit_test PRIVATE ${LEARNKIT_CPP})
# No fused multiply-add: the transformers must round exactly as numpy does.
target_compile_options(learnkit_test PRIVATE -Wall -Wextra -Wpedantic -ffp-contract=off)

option(LEARNKIT_SANITIZE "Build with address + undefined behaviour sanitizers" OFF)
if(LEARNKIT_SANITIZE)
  target_compile_options(learnkit_test PRIVATE -fsanitize=address,undefined -fno-omit-frame-pointer)
  target_link_options(learnkit_test PRIVATE -fsanitize=address,undefined)
endif()
