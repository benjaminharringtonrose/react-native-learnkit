cmake_minimum_required(VERSION 3.13)
project(learnkit_tests CXX)
# The core (JsonValue, Model) must stay C++17; only the JSI layer uses C++20.
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

set(LEARNKIT_CPP ${CMAKE_CURRENT_SOURCE_DIR}/../../cpp)
include(${LEARNKIT_CPP}/sources.cmake)
# The tests: main() in learnkit_test.cpp, a file per area; TestSupport.h holds what they share.
add_executable(learnkit_test
  learnkit_test.cpp
  boosters_test.cpp
  ensembles_test.cpp
  fixtures_test.cpp
  format_test.cpp
  neighbors_test.cpp
  projections_test.cpp
  steps_test.cpp
  svm_mlp_test.cpp
  text_test.cpp
  trees_test.cpp
  ${LEARNKIT_CORE_SOURCES})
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
