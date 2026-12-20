// A driver for fuzz_load.cpp where libFuzzer isn't available (Apple's clang
// ships without it):
//
//   learnkit_fuzz_standalone <file>...                      replay each file
//   learnkit_fuzz_standalone --mutate N [--seed S] [--crash FILE] <file>...
//
// --mutate runs N inputs, each a random corpus file with one to three
// mutations aimed at a JSON model file: a number replaced by an edge value
// (huge, negative, fractional, null), an array emptied, shortened or repeated, a string
// swapped for another from the same file, or a byte changed. It prints the
// seed, and on a crash the input is in fuzz-crash.lk.json (or --crash's
// file, so that processes running side by side keep their own).
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size);

namespace {

std::string readFile(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    std::fprintf(stderr, "cannot read %s\n", path.c_str());
    std::exit(2);
  }
  std::stringstream ss;
  ss << in.rdbuf();
  return ss.str();
}

struct Span {
  size_t begin, end;
};

bool isNumberStart(char c) {
  return (c >= '0' && c <= '9') || c == '-';
}

// Number and string tokens outside strings, and array bodies.
void scan(const std::string& s, std::vector<Span>* numbers, std::vector<Span>* strings, std::vector<Span>* arrays) {
  std::vector<size_t> open;
  for (size_t i = 0; i < s.size(); ++i) {
    const char c = s[i];
    if (c == '"') {
      size_t j = i + 1;
      while (j < s.size() && s[j] != '"') j += s[j] == '\\' ? 2 : 1;
      strings->push_back({i, std::min(j + 1, s.size())});
      i = j;
    } else if (isNumberStart(c)) {
      size_t j = i + 1;
      while (j < s.size() && (isNumberStart(s[j]) || s[j] == '.' || s[j] == 'e' || s[j] == 'E' || s[j] == '+')) ++j;
      numbers->push_back({i, j});
      i = j - 1;
    } else if (c == '[') {
      open.push_back(i);
    } else if (c == ']' && !open.empty()) {
      arrays->push_back({open.back() + 1, i});
      open.pop_back();
    }
  }
}

const char* const kEdgeValues[] = {"0",       "-1",         "1",          "2",          "-2",
                                   "0.5",     "255",        "256",        "65535",      "1048576",
                                   "1048577", "2147483647", "2147483648", "4294967295", "4294967296",
                                   "1e15",    "1e300",      "-1e300",     "1e-300",     "9007199254740993",
                                   "null",    "true",       "\"\"",       "[]",         "{}"};

std::string mutateJson(std::string s, std::mt19937_64& rng);

// A binary file (.lkb): its JSON header mutated as JSON (the length and
// padding rewritten to match, so the input gets past the start), a byte of
// the buffer changed, or the buffer cut short.
std::string mutateBinary(const std::string& s, std::mt19937_64& rng) {
  auto pick = [&rng](size_t n) { return std::uniform_int_distribution<size_t>(0, n - 1)(rng); };
  const auto* b = reinterpret_cast<const unsigned char*>(s.data());
  const size_t length = b[4] | (b[5] << 8) | (b[6] << 16) | (static_cast<size_t>(b[7]) << 24);
  if (length > s.size() - 8) return mutateJson(s, rng);
  std::string header = s.substr(8, length);
  const size_t start = std::min(s.size(), (8 + length + 7) / 8 * 8);
  std::string buffer = s.substr(start);
  switch (pick(4)) {
    case 0:
    case 1:
      header = mutateJson(header, rng);
      break;
    case 2:
      if (!buffer.empty()) buffer[pick(buffer.size())] = static_cast<char>(pick(256));
      break;
    default:
      buffer.resize(buffer.empty() ? 0 : pick(buffer.size()));
      break;
  }
  std::string out = "LKB1";
  for (int k = 0; k < 4; ++k) out.push_back(static_cast<char>((header.size() >> (8 * k)) & 0xff));
  out += header;
  while (out.size() % 8) out.push_back('\0');
  return out + buffer;
}

// A JSON model file without its "sample", the last key the exporter writes.
std::string withoutSample(std::string s) {
  if (s.empty() || s[0] != '{') return s;
  const size_t key = s.rfind("\"sample\"");
  if (key == std::string::npos) return s;
  size_t comma = key;
  while (comma > 0 && (s[comma - 1] == ' ' || s[comma - 1] == '\n')) --comma;
  if (comma == 0 || s[comma - 1] != ',') return s;
  s.erase(comma - 1);
  s.push_back('}');
  return s;
}

std::string mutate(std::string s, std::mt19937_64& rng) {
  if (s.size() >= 8 && s.compare(0, 4, "LKB1") == 0 && std::uniform_int_distribution<int>(0, 9)(rng) != 0) {
    return mutateBinary(s, rng);
  }
  return mutateJson(std::move(s), rng);
}

std::string mutateJson(std::string s, std::mt19937_64& rng) {
  std::vector<Span> numbers, strings, arrays;
  scan(s, &numbers, &strings, &arrays);
  auto pick = [&rng](size_t n) { return std::uniform_int_distribution<size_t>(0, n - 1)(rng); };
  switch (pick(7)) {
    case 0:
    case 1:  // a number becomes an edge value
      if (!numbers.empty()) {
        const Span sp = numbers[pick(numbers.size())];
        s.replace(sp.begin, sp.end - sp.begin, kEdgeValues[pick(sizeof(kEdgeValues) / sizeof(*kEdgeValues))]);
        return s;
      }
      break;
    case 2:  // an array emptied
      if (!arrays.empty()) {
        const Span sp = arrays[pick(arrays.size())];
        s.erase(sp.begin, sp.end - sp.begin);
        return s;
      }
      break;
    case 3:  // an array's last element dropped
      if (!arrays.empty()) {
        const Span sp = arrays[pick(arrays.size())];
        const size_t comma = s.rfind(',', sp.end);
        if (comma != std::string::npos && comma > sp.begin) {
          s.erase(comma, sp.end - comma);
          return s;
        }
      }
      break;
    case 4:  // a string swapped for another
      if (strings.size() > 1) {
        const Span a = strings[pick(strings.size())];
        const Span b = strings[pick(strings.size())];
        const std::string text = s.substr(b.begin, b.end - b.begin);
        s.replace(a.begin, a.end - a.begin, text);
        return s;
      }
      break;
    case 5:  // an array's contents repeated, to find work that grows faster than the file
      if (!arrays.empty()) {
        const Span sp = arrays[pick(arrays.size())];
        const std::string body = s.substr(sp.begin, sp.end - sp.begin);
        if (!body.empty() && body.size() < 4096) {
          std::string repeated = body;
          for (int r = 0; r < 31; ++r) repeated += "," + body;
          s.replace(sp.begin, sp.end - sp.begin, repeated);
          return s;
        }
      }
      break;
    default:
      break;
  }
  if (!s.empty()) s[pick(s.size())] = static_cast<char>(pick(256));  // a byte changed
  return s;
}

}  // namespace

int main(int argc, char** argv) {
  long iterations = 0;
  uint64_t seed = std::random_device{}();
  std::vector<std::string> corpus;
  std::string crashFile = "fuzz-crash.lk.json";
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--mutate" && i + 1 < argc) {
      iterations = std::atol(argv[++i]);
    } else if (arg == "--seed" && i + 1 < argc) {
      seed = std::strtoull(argv[++i], nullptr, 10);
    } else if (arg == "--crash" && i + 1 < argc) {
      crashFile = argv[++i];
    } else {
      corpus.push_back(readFile(arg));
    }
  }
  if (corpus.empty()) {
    std::fprintf(stderr, "usage: learnkit_fuzz_standalone [--mutate N [--seed S] [--crash FILE]] <file>...\n");
    return 2;
  }
  if (iterations == 0) {
    for (const std::string& s : corpus) LLVMFuzzerTestOneInput(reinterpret_cast<const uint8_t*>(s.data()), s.size());
    std::printf("replayed %zu files\n", corpus.size());
    return 0;
  }
  std::printf("seed %llu\n", static_cast<unsigned long long>(seed));
  std::fflush(stdout);
  std::mt19937_64 rng(seed);
  for (long it = 0; it < iterations; ++it) {
    std::string input = corpus[std::uniform_int_distribution<size_t>(0, corpus.size() - 1)(rng)];
    // Half the time without its sample: a file's sample refuses most changes
    // to the model's shape (its outputs no longer fit), which would keep
    // them from ever being run.
    if (rng() % 2 == 0) input = withoutSample(std::move(input));
    const int count = 1 + static_cast<int>(rng() % 3);
    for (int k = 0; k < count; ++k) input = mutate(std::move(input), rng);
    // Written first so that a crash leaves the input behind.
    std::ofstream(crashFile, std::ios::binary) << input;
    LLVMFuzzerTestOneInput(reinterpret_cast<const uint8_t*>(input.data()), input.size());
  }
  std::remove(crashFile.c_str());
  std::printf("%ld inputs, no crashes\n", iterations);
  return 0;
}
