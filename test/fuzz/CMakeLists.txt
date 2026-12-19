# Fuzzing the model loader (see fuzz_load.cpp). Always built with ASan + UBSan.
#
#   cmake -S test/fuzz -B build/fuzz && cmake --build build/fuzz -j
#   ASAN_OPTIONS=max_allocation_size_mb=512:allocator_may_return_null=0 \
#     ./build/fuzz/learnkit_fuzz_standalone --mutate 200000 test/format/*.lk.json test/fixtures/*.lk.json
#
# With a clang that ships libFuzzer (Linux), -DLEARNKIT_LIBFUZZER=ON builds
# learnkit_fuzz instead:
#   ./build/fuzz/learnkit_fuzz -max_total_time=300 -rss_limit_mb=2048 -malloc_limit_mb=512 corpus/
cmake_minimum_required(VERSION 3.13)
project(learnkit_fuzz CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE RelWithDebInfo)
endif()

set(LEARNKIT_CPP ${CMAKE_CURRENT_SOURCE_DIR}/../../cpp)
set(LEARNKIT_CORE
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
find_package(Threads REQUIRED)

option(LEARNKIT_LIBFUZZER "Build the libFuzzer target (needs a clang with libFuzzer)" OFF)
if(LEARNKIT_LIBFUZZER)
  add_executable(learnkit_fuzz fuzz_load.cpp ${LEARNKIT_CORE})
  set(FUZZ_TARGET learnkit_fuzz)
  set(FUZZ_FLAGS -fsanitize=fuzzer,address,undefined)
else()
  add_executable(learnkit_fuzz_standalone fuzz_load.cpp standalone_main.cpp ${LEARNKIT_CORE})
  set(FUZZ_TARGET learnkit_fuzz_standalone)
  set(FUZZ_FLAGS -fsanitize=address,undefined)
endif()
target_include_directories(${FUZZ_TARGET} PRIVATE ${LEARNKIT_CPP})
target_link_libraries(${FUZZ_TARGET} PRIVATE Threads::Threads)
# UBSan findings stop the run, as ASan's do.
target_compile_options(${FUZZ_TARGET} PRIVATE ${FUZZ_FLAGS} -fno-sanitize-recover=all -fno-omit-frame-pointer
                                              -ffp-contract=off)
target_link_options(${FUZZ_TARGET} PRIVATE ${FUZZ_FLAGS})
