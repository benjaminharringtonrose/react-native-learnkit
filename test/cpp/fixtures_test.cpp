// The parity fixtures (test/fixtures), the boosters' own test models (test/library) and the
// files every released exporter wrote (test/compat).

#include "TestSupport.h"

namespace lktest {

namespace {

std::vector<std::string> fixtureFiles(const std::string& dir) {
  std::vector<std::string> files;
  DIR* d = opendir(dir.c_str());
  if (!d) throw std::runtime_error("cannot open " + dir);
  while (dirent* e = readdir(d)) {
    const std::string name = e->d_name;
    const std::string ext = ".lk.json";
    if (name.size() > ext.size() && name.compare(name.size() - ext.size(), ext.size(), ext) == 0) {
      files.push_back(dir + "/" + name);
    }
  }
  closedir(d);
  std::sort(files.begin(), files.end());
  return files;
}

WorkerPool& fixturePool() {
  static WorkerPool pool(4);
  return pool;
}

bool exactTransform(const Model& m) {
  if (m.estimator) return false;  // a clusterer's distances
  for (const auto& t : m.transformers) {
    if (!t->exact()) return false;
  }
  return true;
}

bool exactInverse(const Model& m) {
  for (const auto& t : m.transformers) {
    if (!t->inverseExact()) return false;
  }
  return true;
}

// Adds a fixture's outputs for the methods the runtime offers beyond the
// file's (predict_log_proba, inverse_transform, decision_path), from
// <name>.expected.json
// beside it (written by scripts/generate_fixtures.py), to its sample, so
// selfTest and the batch checks below cover them. The file format can't
// carry them: a runtime before 0.11 refuses a sample naming a method it
// doesn't know. A category in inverse_transform's output is its string.
// Returns the methods it added.
std::set<std::string> addExpectedOutputs(const std::string& path, Model& m) {
  const std::string expectedPath = path.substr(0, path.size() - std::string(".lk.json").size()) + ".expected.json";
  std::set<std::string> added;
  std::ifstream probe(expectedPath);
  if (!probe) return added;
  const std::string text = readFile(expectedPath);
  const Value doc = parseJson(text.data(), text.size());
  // Python's json writes log(0) as -Infinity, which parseJson reads.
  for (const auto& [name, rows] : doc.members()) {
    if (name == kScoreMethod) continue;  // not per row: checkScore()
    SampleOutput o;
    if (!methodFromName(name, &o.method)) throw std::runtime_error(expectedPath + ": unknown method " + name);
    o.width = outputWidth(m, o.method);
    // predict_cov: row i holds its covariance with every row, targets last.
    if (o.method == Method::PredictCov) o.width *= m.sample.rows;
    if (rows.size() != m.sample.rows) throw std::runtime_error(expectedPath + ": " + name + " rows");
    for (size_t r = 0; r < rows.size(); ++r) {
      const Value& row = rows.at(r);
      if (isRagged(o.method)) {
        // [count, distances, indices], padded with zeros as the runtime's
        // rows are.
        const double count = row.size() > 0 ? row.numberAt(0) : -1;
        if (!(count >= 0) || row.size() != 1 + 2 * static_cast<size_t>(count) || row.size() > o.width) {
          throw std::runtime_error(expectedPath + ": " + name + " row length");
        }
        for (size_t k = 0; k < row.size(); ++k) o.values.push_back(row.numberAt(k));
        o.values.resize((r + 1) * o.width, 0.0);
        continue;
      }
      if (row.size() != o.width) throw std::runtime_error(expectedPath + ": " + name + " width");
      for (size_t k = 0; k < row.size(); ++k) {
        const Value* cell = row.type() == Value::Type::Array ? &row.at(k) : nullptr;
        if (o.method == Method::StagedPredict && m.task == Task::Classification) {
          // A label per stage, read as its class index (as a sample's predict).
          double index = -1;
          for (size_t c = 0; c < m.classes.size() && index < 0; ++c) {
            const Label& l = m.classes[c];
            // A boolean label is a JSON boolean, which the DOM reads as 0 or 1.
            const bool match =
                l.isBool     ? cell && cell->type() == Value::Type::Bool && cell->number() == l.number
                : l.isNumber ? (cell ? cell->isNumber() && cell->number() == l.number : row.numberAt(k) == l.number)
                             : cell && cell->isString() && cell->string() == l.text;
            if (match) index = static_cast<double>(c);
          }
          if (index < 0) throw std::runtime_error(expectedPath + ": " + name + " label not in classes");
          o.values.push_back(index);
        } else if (cell && cell->isNull()) {
          o.values.push_back(std::nan(""));
        } else if (cell && cell->isString()) {
          o.values.push_back(m.categoryValue(cell->string()));
        } else {
          o.values.push_back(row.numberAt(k));
        }
      }
    }
    m.sample.outputs.push_back(std::move(o));
    added.insert(name);
  }
  return added;
}

// score (0.20): scikit-learn's score on the sample, from <name>.expected.json
// ({"y", "value"}, and {"weights", "weighted"} where it takes sample_weight),
// within the parity tolerance at the score's size. A classifier's y holds
// labels, read as class indices (-1 for one it doesn't know). Returns whether
// the file had one.
bool checkScore(const std::string& path, const Model& m, const std::string& name) {
  const std::string expectedPath = path.substr(0, path.size() - std::string(".lk.json").size()) + ".expected.json";
  std::ifstream probe(expectedPath);
  if (!probe) return false;
  const std::string text = readFile(expectedPath);
  const Value doc = parseJson(text.data(), text.size());
  const Value* entry = doc.find(kScoreMethod);
  if (!entry) return false;
  const size_t rows = m.sample.rows, k = m.targets;
  std::vector<double> y;
  const Value* ys = entry->find("y");
  if (ys && !ys->isNull()) {
    // A label (a number, a string, or a boolean read as 0 or 1) as its class
    // index, -1 when unknown.
    const auto indexOf = [&](bool isNumber, double number, const std::string* text, size_t output) {
      const std::vector<Label>& classes = m.outputClasses.empty() ? m.classes : m.outputClasses[output];
      for (size_t c = 0; c < classes.size(); ++c) {
        const Label& l = classes[c];
        if (l.isNumber || l.isBool ? isNumber && number == l.number : text && *text == l.text) {
          return static_cast<double>(c);
        }
      }
      return -1.0;
    };
    for (size_t r = 0; r < ys->size(); ++r) {
      const Value& row = ys->type() == Value::Type::Array ? ys->at(r) : *ys;
      for (size_t j = 0; j < k; ++j) {
        bool isNumber = true;
        double number = 0;
        const std::string* text = nullptr;
        if (ys->type() == Value::Type::NumberArray) {
          number = ys->numberAt(r);
        } else if (row.type() == Value::Type::NumberArray) {
          number = row.numberAt(j);
        } else {
          const Value& cell = row.type() == Value::Type::Array ? row.at(j) : row;
          isNumber = cell.isNumber();
          if (isNumber) number = cell.number();
          if (cell.isString()) text = &cell.string();
        }
        y.push_back(m.task == Task::Classification ? indexOf(isNumber, number, text, j) : number);
      }
    }
    if (y.size() != rows * k) {
      check(false, name + ": score's y has " + std::to_string(y.size()) + " values");
      return true;
    }
  }
  // A classifier's row that a tie decides (which selfTest skips) may be
  // predicted the other way: then accuracy can't be compared.
  if (m.task == Task::Classification) {
    for (const SampleOutput& o : m.sample.outputs) {
      if (o.method != Method::Predict) continue;
      std::vector<double> pred(o.values.size());
      run(m, Method::Predict, m.sample.inputs.data(), rows, pred.data());
      if (pred != o.values) {
        std::printf("    %s: a tie decides a row's class; score not compared\n", name.c_str());
        return true;
      }
    }
  }
  // XGBoost predicts in float32, and scikit-learn's r2_score computes in its
  // predictions' type: within float32's precision.
  bool float32 = false;
  for (const auto& s : m.steps) float32 = float32 || s.type.rfind("XGB", 0) == 0;
  const auto compare = [&](const char* key, const double* w, const std::string& what) {
    const Value* v = entry->find(key);
    const double expected = v->isNull() ? std::nan("") : v->number();  // NaN is null
    double actual = 0;
    try {
      actual = score(m, m.sample.inputs.data(), rows, y.empty() ? nullptr : y.data(), w);
    } catch (const std::exception& e) {
      check(false, name + ": " + what + ": " + e.what());
      return;
    }
    const bool ok = float32 ? std::fabs(expected - actual) <= 1e-6 * std::max(1.0, std::fabs(expected))
                            : closeEnough(expected, actual, 1e3 * (1 + std::fabs(expected)));
    check(ok, name + ": " + what);
    if (!ok) std::printf("    %s: expected %.17g, got %.17g\n", what.c_str(), expected, actual);
  };
  compare("value", nullptr, "score");
  const Value* weights = entry->find("weights");
  if (weights) {
    std::vector<double> w;
    for (size_t i = 0; i < weights->size(); ++i) w.push_back(weights->numberAt(i));
    compare("weighted", w.data(), "score with sample weights");
  }
  return true;
}

// Checks one fixture: selfTest passes, and every method gives the same bits
// for the whole sample as a batch as for each row on its own. Exact
// transforms must match sklearn to the bit, not just within tolerance.
// `generated`: the fixture comes from scripts/generate_fixtures.py, which
// writes an .expected.json wherever the runtime offers predict_log_proba or
// inverse_transform.
void checkFixture(const std::string& path, bool generated) {
  const std::string name = path.substr(path.find_last_of('/') + 1);
  std::shared_ptr<Model> m;
  try {
    m = load(readFile(path));
  } catch (const std::exception& e) {
    check(false, name + ": " + e.what());
    return;
  }
  check(m->hasSample && m->sample.rows > 0, name + ": has a sample");
  if (!m->hasSample) return;
  const Float32Tolerance tolerance(m->float32);  // for the comparisons made here, outside selfTest()
  std::set<std::string> expected;
  try {
    expected = addExpectedOutputs(path, *m);
  } catch (const std::exception& e) {
    check(false, name + ": " + e.what());
    return;
  }
  size_t uncovered = 0;  // methods the runtime adds that the sample lacks
  for (const auto& [method, offered] :
       {std::pair<Method, bool>{Method::PredictLogProba, m->logProba != Model::LogProba::None},
        {Method::InverseTransform, m->inverse},
        {Method::DecisionPath, hasDecisionPath(m->steps.back().type)},
        {Method::KNeighbors, hasKNeighbors(m->steps.back().type)},
        {Method::RadiusNeighbors, hasRadiusNeighbors(m->steps.back().type)},
        {Method::StagedPredict, supports(*m, Method::StagedPredict)},
        {Method::StagedPredictProba, supports(*m, Method::StagedPredictProba)},
        {Method::StagedDecisionFunction, supports(*m, Method::StagedDecisionFunction)},
        {Method::PredictJointLogProba, supports(*m, Method::PredictJointLogProba)},
        {Method::PredictStd, supports(*m, Method::PredictStd)},
        {Method::PredictCov, supports(*m, Method::PredictCov)}}) {
    const bool has = expected.count(methodName(method)) > 0;
    if (offered && !has) ++uncovered;
    if (!generated) continue;
    if (method == Method::InverseTransform && offered && !has) {
      // scikit-learn refused the sample's transform output (NaN, which
      // most inverses don't take): so must the runtime.
      const SampleOutput* t = nullptr;
      for (const SampleOutput& o : m->sample.outputs) {
        if (o.method == Method::Transform) t = &o;
      }
      bool refused = false;
      try {
        if (t) runRows(*m, method, t->values);
      } catch (const std::exception&) {
        refused = true;
      }
      check(refused, name + ": inverse_transform refuses what scikit-learn's refused");
      continue;
    }
    // scikit-learn before 1.8 routes missing values in decision_path apart
    // from predict; the generator leaves those paths out.
    if (method == Method::DecisionPath && offered && !has) continue;
    check(has == offered, name + ": scikit-learn's " + methodName(method) + " exactly where the runtime offers it (" +
                              (offered ? "offered" : "not offered") + ")");
  }
  // score: from .expected.json, never the file's sample (selfTest doesn't
  // cover it), so uncovered there.
  if (m->score != ScoreKind::None) {
    ++uncovered;
    if (!checkScore(path, *m, name) && generated) {
      // scikit-learn's score raised on the sample (a classifier with
      // several outputs, not all 0/1): so must the runtime's.
      std::vector<double> y(m->sample.rows * m->targets);
      run(*m, Method::Predict, m->sample.inputs.data(), m->sample.rows, y.data());
      bool threw = false;
      try {
        score(*m, m->sample.inputs.data(), m->sample.rows, y.data(), nullptr);
      } catch (const std::exception&) {
        threw = true;
      }
      check(threw, name + ": scikit-learn's score where the runtime has one, or both refuse");
    }
  }
  const SelfTestResult st = selfTest(*m);
  // LEARNKIT_VERBOSE=1: what each fixture compared (rows a tie leaves
  // unsettled aren't).
  if (std::getenv("LEARNKIT_VERBOSE")) std::printf("    %s: %zu rows, %zu values\n", name.c_str(), st.rows, st.values);
  check(st.passed, name + ": selfTest (" + std::to_string(st.failureCount) + " of " + std::to_string(st.values) +
                       " values differ)");
  for (const auto& f : st.failures) {
    std::printf("    %s row %zu col %zu: expected %.17g, got %.17g\n", f.method.c_str(), f.row, f.column, f.expected,
                f.actual);
  }
  check(st.methods.size() == m->methods.size() - uncovered, name + ": sample covers every method");
  // A staged method's last stage is its method's output, to the bit. Not for
  // AdaBoostClassifier: scikit-learn's own staged methods divide by a running
  // sum of the weights, decision_function by numpy's sum of them.
  for (Method staged : {Method::StagedPredict, Method::StagedPredictProba, Method::StagedDecisionFunction}) {
    if (!supports(*m, staged) || m->steps.back().type == "AdaBoostClassifier") continue;
    const std::vector<double> all = runRows(*m, staged, m->sample.inputs);
    const std::vector<double> last = runRows(*m, stagedBase(staged), m->sample.inputs);
    const size_t w = outputWidth(*m, stagedBase(staged));
    const size_t width = outputWidth(*m, staged);
    std::vector<double> tail;
    for (size_t r = 0; r < m->sample.rows; ++r) {
      tail.insert(tail.end(), all.begin() + r * width + width - w, all.begin() + (r + 1) * width);
    }
    check(width % w == 0 && sameBits(tail, last),
          name + ": " + methodName(staged) + "'s last stage is " + methodName(stagedBase(staged)));
  }
  // Rows that sklearn's rounding can't settle (neighbours tied at the cut-off)
  // aren't compared; most must be.
  size_t sampleValues = 0;
  for (const SampleOutput& o : m->sample.outputs) {
    if (!isRagged(o.method)) {
      sampleValues += o.width * m->sample.rows;
      continue;
    }
    for (size_t r = 0; r < m->sample.rows; ++r) sampleValues += raggedLength(&o.values[r * o.width]);
  }
  check(st.values * 4 >= sampleValues, name + ": selfTest compares at least a quarter of the sample");

  const Sample& s = m->sample;
  const SampleOutput* transformed = nullptr;
  for (const SampleOutput& o : s.outputs) {
    if (o.method == Method::Transform) transformed = &o;
  }
  for (const SampleOutput& o : s.outputs) {
    if (o.method == Method::PredictCov) {
      // Pairs of rows: the same bits on one thread or four, and a row's
      // pair with itself is the same alone as in the batch.
      const std::vector<double> all = runPacked(*m, o.method, s.inputs.data(), s.rows);
      check(sameBits(runPacked(*m, o.method, s.inputs.data(), s.rows, nullptr, &fixturePool()), all),
            name + ": predict_cov over 4 threads is bit-identical");
      const size_t w = outputWidth(*m, o.method), nf = m->numFeatures();
      bool diagonal = true;
      for (size_t r = 0; r < s.rows; ++r) {
        const std::vector<double> one = runPacked(*m, o.method, &s.inputs[r * nf], 1);
        for (size_t k = 0; k < w; ++k) diagonal = diagonal && sameBits({one[k]}, {all[(r * s.rows + r) * w + k]});
      }
      check(diagonal, name + ": predict_cov of a row alone is its pair with itself in the batch");
      continue;
    }
    // inverse_transform reads scikit-learn's transform output.
    const std::vector<double>& inputs = o.method == Method::InverseTransform ? transformed->values : s.inputs;
    const size_t nf = inputWidth(*m, o.method);
    const std::vector<double> batch = runRows(*m, o.method, inputs);
    std::vector<double> single;
    for (size_t r = 0; r < s.rows; ++r) {
      std::vector<double> row(inputs.begin() + r * nf, inputs.begin() + (r + 1) * nf);
      std::vector<double> out = runRows(*m, o.method, row);
      single.insert(single.end(), out.begin(), out.end());
    }
    check(sameBits(batch, single), name + ": " + methodName(o.method) + " batch and single rows are bit-identical");
    // A transform whose steps are all exact must match to the bit; the rest
    // (Normalizer l1/l2) are held to selfTest's tolerance.
    if (o.method == Method::Transform && exactTransform(*m)) {
      check(sameValues(batch, o.values), name + ": transform is bit-identical to sklearn");
    }
    if (o.method == Method::InverseTransform && exactInverse(*m)) {
      check(sameValues(batch, o.values), name + ": inverse_transform is bit-identical to sklearn");
    }

    // The sample repeated into a batch big enough for 4 threads: the same
    // bits as one thread.
    const size_t rows = 4 * kMinRowsPerThread + 7;
    std::vector<double> X(rows * nf);
    for (size_t r = 0; r < rows; ++r) {
      std::copy_n(inputs.begin() + (r % s.rows) * nf, nf, X.begin() + r * nf);
    }
    const size_t width = outputWidth(*m, o.method);
    std::vector<double> one(rows * width), four(rows * width);
    run(*m, o.method, X.data(), rows, one.data());
    runParallel(*m, o.method, X.data(), rows, four.data(), fixturePool());
    check(sameBits(one, four), name + ": " + methodName(o.method) + " over 4 threads is bit-identical");
    if (isRagged(o.method)) {
      // Packed rows: run()'s rows at their own lengths, on any thread count.
      std::vector<double> packed;
      for (size_t r = 0; r < rows; ++r) {
        const double* row = &one[r * width];
        packed.insert(packed.end(), row, row + raggedLength(row));
      }
      check(sameBits(runRagged(*m, o.method, X.data(), rows), packed) &&
                sameBits(runRagged(*m, o.method, X.data(), rows, nullptr, &fixturePool()), packed),
            name + ": " + methodName(o.method) + " packed rows are run()'s, on one thread or four");
    }
  }
}

// A fixture's model saved in its library's own format (`<name>.model.json`,
// `.ubj` or `.txt`, beside the fixture): loaded as it is, it takes the same
// features and gives the same bits as the exported fixture on its sample.
void checkNativeFixture(const std::string& fixture, const std::string& native) {
  const std::string name = native.substr(native.find_last_of('/') + 1);
  const auto ref = load(readFile(fixture));
  std::shared_ptr<Model> m;
  try {
    m = loadModelFile(native);
  } catch (const std::exception& e) {
    check(false, name + ": " + e.what());
    return;
  }
  bool sameNames = m->numFeatures() == ref->numFeatures();
  for (size_t i = 0; sameNames && i < m->numFeatures(); ++i) {
    sameNames = m->features[i].name == ref->features[i].name;
  }
  check(sameNames, name + ": features named as the exported model's");
  check(m->task == ref->task && m->methods == ref->methods && m->classes.size() == ref->classes.size() && !m->hasSample,
        name + ": task, methods and classes as the exported model's");
  const std::string bytes = readFile(native);
  const ModelInfo info = inspectModel(bytes.data(), bytes.size());
  check(info.supported() && info.task == taskName(m->task) && info.methods == m->methods &&
            info.numFeatures == m->numFeatures() && !info.hasSample && info.bytes == bytes.size(),
        name + ": inspectModel describes it" + (info.problems.empty() ? std::string() : ": " + info.problems[0]));
  // The sample's rows for the library's file: a category's string has an
  // id in each model's own table (a CatBoost model reads its text).
  std::vector<double> inputs = ref->sample.inputs;
  const size_t width = ref->numFeatures();
  for (size_t i = 0; i < inputs.size(); ++i) {
    if (ref->features[i % width].type == FeatureType::Category && inputs[i] >= 0) {
      inputs[i] = m->strings.intern(ref->strings.text(inputs[i]));
    }
  }
  for (const SampleOutput& o : ref->sample.outputs) {
    check(sameBits(runRows(*m, o.method, inputs), runRows(*ref, o.method, ref->sample.inputs)),
          name + ": " + methodName(o.method) + " gives the exported model's bits");
  }
}

// A fixture written as a binary file (`<name>.lkb`, 0.19) beside its JSON:
// the same model, the same bits from every method on the sample, and
// inspectModel reads its header.
void checkBinaryFixture(const std::string& fixture, const std::string& binary) {
  const std::string name = binary.substr(binary.find_last_of('/') + 1);
  const auto ref = load(readFile(fixture));
  std::shared_ptr<Model> m;
  try {
    m = loadModelFile(binary);
  } catch (const std::exception& e) {
    check(false, name + ": " + e.what());
    return;
  }
  check(m->task == ref->task && m->methods == ref->methods && m->classes.size() == ref->classes.size() &&
            m->numFeatures() == ref->numFeatures() && m->hasSample == ref->hasSample,
        name + ": task, methods, classes, features and sample as the JSON file's");
  if (m->hasSample) {
    const SelfTestResult r = selfTest(*m);
    check(r.failures.empty() && r.values > 0, name + ": selfTest");
  }
  const std::string bytes = readFile(binary);
  const ModelInfo info = inspectModel(bytes.data(), bytes.size());
  std::vector<std::string> methods = m->methods;
  methods.erase(std::remove(methods.begin(), methods.end(), "inverse_transform"), methods.end());
  check(info.supported() && info.task == taskName(m->task) && info.methods == methods &&
            info.numFeatures == m->numFeatures() && info.hasSample == m->hasSample && info.bytes == bytes.size(),
        name + ": inspectModel reads its header" + (info.problems.empty() ? std::string() : ": " + info.problems[0]));
  const std::vector<double>& X = ref->sample.inputs;
  const size_t rows = ref->sample.rows;
  for (const std::string& methodText : m->methods) {
    Method method;
    if (!methodFromName(methodText, &method) || method == Method::InverseTransform || rows == 0) continue;
    const bool sameOut = isPacked(method)
                             ? sameBits(runPacked(*m, method, X.data(), rows), runPacked(*ref, method, X.data(), rows))
                             : sameBits(runRows(*m, method, X), runRows(*ref, method, X));
    check(sameOut, name + ": " + methodText + " gives the JSON file's bits");
  }
}

}  // namespace

void testFixtures(const std::string& dir, bool generated) {
  const auto all = fixtureFiles(dir);
  check(!all.empty(), "fixtures found in " + dir);
  const auto files = inShard(all);
  std::printf("fixtures (%zu in %s)\n", files.size(), dir.c_str());
  for (const auto& f : files) checkFixture(f, generated);
  size_t natives = 0;
  for (const auto& f : files) {
    const std::string stem = f.substr(0, f.size() - std::string(".lk.json").size());
    for (const char* ext : {".model.json", ".model.ubj", ".model.txt"}) {
      if (std::ifstream(stem + ext).good()) {
        checkNativeFixture(f, stem + ext);
        ++natives;
      }
    }
  }
  if (natives) std::printf("  %zu in the libraries' own formats\n", natives);
  size_t binaries = 0;
  for (const auto& f : files) {
    const std::string stem = f.substr(0, f.size() - std::string(".lk.json").size());
    if (std::ifstream(stem + ".lkb").good()) {
      checkBinaryFixture(f, stem + ".lkb");
      ++binaries;
    }
  }
  if (binaries) std::printf("  %zu as binary files\n", binaries);
  // inspectModel agrees with a full load on every fixture.
  for (const auto& f : files) {
    const std::string text = readFile(f);
    const ModelInfo info = inspectModel(text.data(), text.size());
    const auto m = load(text);
    std::vector<std::string> types;
    for (const auto& s : m->steps) types.push_back(s.type);
    // inverse_transform depends on the steps' settings, which inspectModel
    // doesn't read.
    std::vector<std::string> methods = m->methods;
    methods.erase(std::remove(methods.begin(), methods.end(), "inverse_transform"), methods.end());
    const bool same = info.supported() && info.steps == types && info.task == taskName(m->task) &&
                      info.methods == methods && info.numFeatures == m->numFeatures() &&
                      info.hasSample == m->hasSample && info.schemaVersion == m->schemaVersion &&
                      info.exporterVersion == m->exporterVersion && info.bytes == text.size();
    check(same,
          "inspectModel agrees with loading " + f + (info.problems.empty() ? std::string() : ": " + info.problems[0]));
  }
}

namespace {

// test/library (scripts/generate_library_fixtures.py, from react-native-forest):
// models trained with XGBoost and LightGBM directly, saved in their own
// formats, with what the library's predict, raw scores and leaves were on 60
// rows. Each loads as it is and must give the same: raw scores
// (decisionFunction) within the parity rule, leaves (apply) exactly, and
// predict as the library's (probabilities, classes or values).
// One float32 step (unit in the last place) at |x|.
double float32Ulp(double x) {
  const float f = std::fabs(static_cast<float>(x));
  return static_cast<double>(std::nextafter(f, std::numeric_limits<float>::infinity()) - f);
}

}  // namespace

// `otherPlatform`: the expected outputs may come from XGBoost on another
// platform (the committed test/library files come from macOS). XGBoost's
// base margin (logf) and transforms (expf) use the platform's float32 libm,
// and glibc's and Apple's round a few inputs one step apart, so a value
// within two float32 steps passes: at the row's magnitude for raw scores (the
// base margin's step), at the value for outputs. Files generated on the
// platform the tests run on (--library) are held to the parity rule.
void testLibrary(const std::string& dir, bool otherPlatform) {
  std::vector<std::string> cases;
  DIR* d = opendir(dir.c_str());
  if (!d) throw std::runtime_error("cannot open " + dir);
  while (dirent* e = readdir(d)) {
    const std::string name = e->d_name;
    const std::string ext = ".expected.json";
    if (name.size() > ext.size() && name.compare(name.size() - ext.size(), ext.size(), ext) == 0) {
      cases.push_back(dir + "/" + name);
    }
  }
  closedir(d);
  std::sort(cases.begin(), cases.end());
  check(!cases.empty(), "library models found in " + dir);
  cases = inShard(cases);
  std::printf("library models (%zu in %s)\n", cases.size(), dir.c_str());
  const auto matrix = [](const Value& rows, size_t* width) {
    std::vector<double> out;
    *width = rows.size() ? rows.at(0).size() : 0;
    for (size_t r = 0; r < rows.size(); ++r) {
      const Value& row = rows.at(r);
      for (size_t c = 0; c < row.size(); ++c) {
        out.push_back(row.type() == Value::Type::NumberArray || row.at(c).isNumber()
                          ? row.numberAt(c)
                          : std::numeric_limits<double>::quiet_NaN());
      }
    }
    return out;
  };
  for (const auto& path : cases) {
    const std::string text = readFile(path);
    const Value expected = parseJson(text.data(), text.size());
    const std::string name = expected["name"].string();
    std::shared_ptr<Model> m;
    try {
      m = loadModelFile(dir + "/" + expected["model"].string());
    } catch (const std::exception& e) {
      check(false, name + ": " + e.what());
      continue;
    }
    if (const Value* limit = expected.find("iterations")) keepIterations(*m, 0, limit->number());
    size_t nf = 0, rawWidth = 0, leafWidth = 0, predWidth = 0;
    const std::vector<double> X = matrix(expected["input"], &nf);
    const size_t rows = X.size() / std::max<size_t>(nf, 1);
    const std::vector<double> raw = matrix(expected["raw"], &rawWidth);
    const std::vector<double> leaf = matrix(expected["leaf"], &leafWidth);
    const std::vector<double> pred = matrix(expected["predict"], &predWidth);
    check(nf == m->numFeatures(), name + ": takes the model's features");
    if (nf != m->numFeatures()) continue;

    const bool xgboost = expected["format"].string() == "xgboost";
    // A file saved by XGBoost before 3.4 (the CI job on the oldest supported
    // versions): its float32 transforms round a few inputs one step from
    // 3.4's, which the runtime repeats. The same allowance as another
    // platform's libm.
    bool olderXgboost = false;
    const std::string key = "\"library_version\":\"";
    if (const size_t at = m->metadata.find(key); xgboost && at != std::string::npos) {
      const char* version = m->metadata.c_str() + at + key.size();
      const int major = std::atoi(version);
      const char* dot = std::strchr(version, '.');
      olderXgboost = major < 3 || (major == 3 && dot && std::atoi(dot + 1) < 4);
    }
    const auto within = [&](const std::vector<double>& got, const std::vector<double>& want, size_t width,
                            const char* what) {
      const bool raw = std::strcmp(what, "raw scores") == 0;
      bool ok = got.size() == want.size();
      for (size_t i = 0; ok && i < got.size(); ++i) {
        const double scale = m->estimator->magnitude(&X[(i / width) * nf]);
        const double step = float32Ulp(raw ? std::max(std::fabs(want[i]), scale) : want[i]);
        const bool libm = (otherPlatform || olderXgboost) && xgboost && std::fabs(want[i] - got[i]) <= 2 * step;
        if (!closeEnough(want[i], got[i], scale) && !libm) {
          std::printf("    %s row %zu: expected %.17g, got %.17g\n", what, i / width, want[i], got[i]);
          ok = false;
        }
      }
      check(ok, name + ": " + what + " as the library's");
    };
    within(runRows(*m, Method::DecisionFunction, X), raw, rawWidth, "raw scores");
    check(sameValues(runRows(*m, Method::Apply, X), leaf), name + ": leaves as the library's");
    // The methods the model offers (a multi:softmax or binary:hinge file has
    // no predict_proba, though the step can compute XGBClassifier's).
    const bool offersProba =
        std::find(m->methods.begin(), m->methods.end(), std::string("predict_proba")) != m->methods.end();
    if (m->task == Task::Classification && offersProba) {
      std::vector<double> proba = runRows(*m, Method::PredictProba, X);
      if (predWidth == 1) {  // binary: the library predicts p, the second column
        std::vector<double> p;
        for (size_t r = 0; r < rows; ++r) p.push_back(proba[r * 2 + 1]);
        proba = p;
      }
      within(proba, pred, predWidth, "probabilities");
    } else {
      // Classes (multi:softmax, binary:hinge) or values.
      within(runRows(*m, Method::Predict, X), pred, predWidth, "predictions");
    }
  }
}

// test/compat/<version>/: files written by each released learnkit-export
// (scripts/generate_compat_files.py), checked as fixtures are, so a runtime
// change that breaks a file apps already ship fails here.
void testCompat(const std::string& dir) {
  std::vector<std::string> versions;
  DIR* d = opendir(dir.c_str());
  if (!d) throw std::runtime_error("cannot open " + dir);
  while (dirent* e = readdir(d)) {
    const std::string name = e->d_name;
    if (!name.empty() && std::isdigit(static_cast<unsigned char>(name[0]))) versions.push_back(name);
  }
  closedir(d);
  std::sort(versions.begin(), versions.end());
  std::printf("compat (%zu exporter versions in %s)\n", versions.size(), dir.c_str());
  check(versions.size() >= 11, "files from every released exporter, 0.1.0 onwards");
  for (const auto& version : versions) {
    const std::string sub = dir + "/" + version;
    for (const auto& f : inShard(fixtureFiles(sub))) {
      const auto m = load(readFile(f));
      check(m->exporterVersion == version, f + ": written by learnkit-export " + version);
    }
    testFixtures(sub, false);  // no .expected.json: the runtime's added methods go unchecked here
  }
}

}  // namespace lktest
