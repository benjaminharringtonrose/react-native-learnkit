// Tests for the C++ core: the JSON parser, the model file loader, the steps
// and the parity fixtures.
//
//   ./learnkit_test test/format test/fixtures   # everything
//   ./learnkit_test --fixtures <dir>            # only the fixtures in <dir>
//   ./learnkit_test --load <file.lk.json>...    # only load the files
//   ./learnkit_test --shard 2/4 <the arguments above>  # every 4th file from the third; other tests in 0/4 only
//
// Each fixture in test/fixtures (written by scripts/generate_fixtures.py)
// embeds the outputs scikit-learn gave for its sample rows; the runtime must
// reproduce them (selfTest) and give bit-identical results whether rows are
// run one at a time or as a batch.
#include "TestSupport.h"

using namespace lktest;

// `learnkit_test --load a.lk.json ...` only loads the files and reports
// errors. The exporter's tests use it to check that the runtime reads what
// learnkit-export writes.
int loadOnly(int argc, char** argv) {
  int bad = 0;
  for (int i = 2; i < argc; ++i) {
    try {
      auto m = load(readFile(argv[i]));
      std::printf("ok %s: %s, %zu features\n", argv[i], taskName(m->task), m->numFeatures());
    } catch (const std::exception& e) {
      std::printf("error %s: %s\n", argv[i], e.what());
      ++bad;
    }
  }
  return bad == 0 ? 0 : 1;
}

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr,
                 "usage: learnkit_test <test/format dir> [<fixtures dir> [<library dir> [<compat dir>]]] | "
                 "--fixtures <dir> | --library <dir> | --load <file>...\n");
    return 2;
  }
  if (std::string(argv[1]) == "--shard") {
    unsigned long index = 0, count = 0;
    char slash = 0;
    if (argc < 4 || std::sscanf(argv[2], "%lu%c%lu", &index, &slash, &count) != 3 || slash != '/' || count == 0 ||
        index >= count) {
      std::fprintf(stderr, "--shard takes I/N, with I from 0 to N - 1, then the other arguments\n");
      return 2;
    }
    shardIndex = index;
    shardCount = count;
    argv[2] = argv[0];
    argv += 2;
    argc -= 2;
  }
  const std::string first = argv[1];
  if (first == "--load") return loadOnly(argc, argv);
  try {
    if (first == "--fixtures") {
      if (argc < 3) throw std::runtime_error("--fixtures needs a directory");
      testFixtures(argv[2], false);  // files the Python tests export
    } else if (first == "--library") {
      if (argc < 3) throw std::runtime_error("--library needs a directory");
      testLibrary(argv[2], false);
    } else if (shardIndex > 0) {
      if (argc >= 3) testFixtures(argv[2], true);
      if (argc >= 4) testLibrary(argv[3], true);
      if (argc >= 5) testCompat(argv[4]);
    } else {
      testJson();
      testValidFiles(first);
      testSteps();
      testTrees();
      testCategories();
      testInverse();
      testRunErrors();
      testV014Steps();
      testMultiOutputClassifier();
      testChains();
      testMultilabel();
      testPreprocessing16();
      testProjections17();
      testKernels17();
      testSolvers18();
      testProbabilistic19();
      testGaussianProcess19();
      testOutputCode();
      testErrors();
      testIntegrity();
      testInspect();
      testFiles(first);
      testText(first);
      testFeatureHasher();
      testVectorizer();
      testTfidf();
      testHashing();
      testPacked();
      testBinaryFiles();
      testScore20();
      testNeighbors();
      testLocalOutlierFactor();
      testSvm();
      testMlp();
      testBoosters();
      testCatBoost();
      testNativeModels();
      testXGBoostLinear();
      if (argc >= 3) testFixtures(argv[2], true);
      if (argc >= 4) testLibrary(argv[3], true);
      if (argc >= 5) testCompat(argv[4]);
    }
  } catch (const std::exception& e) {
    std::printf("  FAIL: uncaught exception: %s\n", e.what());
    ++failures;
  }
  std::printf("%d checks, %d failures\n", checks, failures);
  return failures == 0 ? 0 : 1;
}
