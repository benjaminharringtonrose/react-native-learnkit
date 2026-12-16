// Times parsing and loading a model file in native code only: no app, no JS,
// no scheduler choosing cores for you. Run it under `taskset` on Android to
// measure one cluster of cores at a time.
//
//   loadprof <model.lk.json> [runs]
//
// Prints one line per run: the JSON parse alone, then the full load (parse
// and build), which includes the parse.
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>

#include "JsonValue.h"
#include "Model.h"

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: loadprof <model.lk.json> [runs]\n");
    return 2;
  }
  std::ifstream f(argv[1], std::ios::binary);
  if (!f) {
    std::fprintf(stderr, "cannot open %s\n", argv[1]);
    return 1;
  }
  std::stringstream ss;
  ss << f.rdbuf();
  const std::string text = ss.str();
  const int runs = argc > 2 ? std::atoi(argv[2]) : 5;
  using clock = std::chrono::steady_clock;
  for (int r = 0; r < runs; ++r) {
    const auto a = clock::now();
    const auto json = learnkit::parseJson(text.data(), text.size());
    const auto b = clock::now();
    const auto model = learnkit::loadModel(text.data(), text.size());
    const auto c = clock::now();
    std::printf("parse %.1f ms, full load %.1f ms\n", std::chrono::duration<double, std::milli>(b - a).count(),
                std::chrono::duration<double, std::milli>(c - b).count());
  }
  return 0;
}
