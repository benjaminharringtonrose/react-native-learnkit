// Text: lower-casing and word splitting, the vectorizers, TF-IDF and the hashers.

#include "TestSupport.h"

namespace lktest {

// Python's lower(), re word splitting, the character analyzers' n-grams and
// accent stripping,
// against test/text/cases.json
// (written by Python: scripts/generate_text_cases.py).
// FeatureHasher (0.20): a hashed column's JSON, hashed as scikit-learn's
// _hashing_fast.transform does; the load-time checks.
void testFeatureHasher() {
  std::printf("FeatureHasher\n");
  check(
      hashedNumber(INFINITY) == "1e999" && hashedNumber(-INFINITY) == "-1e999" && hashedNumber(std::nan("")) == "null",
      "hashed numbers: infinities as 1e999, NaN as null");
  const std::string bigText = "[1e999, -1e999, 0.1]";
  const Value big = parseJson(bigText.data(), bigText.size());
  check(std::isinf(big.numberAt(0)) && big.numberAt(0) > 0 && std::isinf(big.numberAt(1)) && big.numberAt(1) < 0 &&
            big.numberAt(2) == 0.1,
        "1e999 reads back as an infinity");
  const std::string sampleText = R"({"a": 1.5, "b\"": "x\n", "c": [true, null]})";
  const Value sample = parseJson(sampleText.data(), sampleText.size());
  check(hashedJson(sample, "s") == R"({"a":1.5,"b\"":"x\u000a","c":[true,null]})", "a sample's value as JSON");

  const auto hasher = [](const std::string& fields) {
    return "[{\"type\": \"FeatureHasher\", \"n_features\": 8, \"alternate_sign\": true, " + fields + "}]";
  };
  auto dict = withFeatures({{"f", "hashed"}}, hasher("\"input_type\": \"dict\""), kTransform);
  const auto column = [](const std::string& name) {
    const int32_t h = murmurhash3_32(name, 0);
    return std::pair<size_t, double>(static_cast<size_t>(std::abs(int64_t{h}) % 8), h < 0 ? -1.0 : 1.0);
  };
  std::vector<double> want(8, 0.0);
  const auto [a, sa] = column("a");
  const auto [cx, sx] = column("c=x");
  want[a] += 2.5 * sa;
  want[cx] += 1 * sx;
  const double id = dict->strings.intern(R"({"a": 2.5, "b": 0, "c": "x"})");
  check(sameValues(runRows(*dict, Method::Transform, {id}), want),
        "FeatureHasher dict: a value per name, 'name=value' for a string, 0 skipped");
  throwsWith([&] { runRows(*dict, Method::Transform, {dict->strings.intern("[\"a\"]")}); }, "'f' must hold a dict",
             "a list where a dict is wanted");
  throwsWith([&] { runRows(*dict, Method::Transform, {dict->strings.intern("{\"a\": [1]}")}); },
             "whose value isn't a number or a string", "a list as a feature's value");
  throwsWith([&] { runRows(*dict, Method::Transform, {dict->strings.intern("{\"a\": ")}); }, "doesn't hold features",
             "JSON that doesn't parse");
  auto names = withFeatures({{"f", "hashed"}}, hasher("\"input_type\": \"string\""), kTransform);
  std::vector<double> twice(8, 0.0);
  twice[a] += 2 * sa;
  check(sameValues(runRows(*names, Method::Transform, {names->strings.intern("[\"a\", \"a\"]")}), twice),
        "FeatureHasher string: each name counts 1, duplicates summed");
  auto pairs = withFeatures({{"f", "hashed"}}, hasher("\"input_type\": \"pair\""), kTransform);
  throwsWith([&] { runRows(*pairs, Method::Transform, {pairs->strings.intern("[[\"a\"]]")}); },
             "must hold a list of [name, value] pairs", "a pair without its value");

  throwsWith([&] { withFeatures({{"f", "number"}}, hasher("\"input_type\": \"dict\""), kTransform); },
             "reads one hashed column, but it receives 'f', which isn't hashed features", "a number column");
  throwsWith([&] { withFeatures({{"f", "hashed"}}, hasher("\"input_type\": \"rows\""), kTransform); },
             "'steps[0].input_type' must be 'dict', 'pair' or 'string'", "an unknown input_type");
  throwsWith(
      [&] {
        withFeatures({{"f", "hashed"}},
                     "[{\"type\": \"FeatureHasher\", \"n_features\": 2000000, \"alternate_sign\": true, "
                     "\"input_type\": \"dict\"}]",
                     kTransform);
      },
      "n_features", "more columns than the runtime gives");
  throwsWith(
      [&] {
        withFeatures({{"f", "hashed"}}, "[{\"type\": \"StandardScaler\", \"mean\": [0], \"scale\": [1]}]", kTransform);
      },
      "can't read hashed features, but its column 'f' holds them", "hashed features where numbers are wanted");
}

void testText(const std::string& formatDir) {
  std::printf("text\n");
  const std::string path = formatDir + "/../text/cases.json";
  const std::string json = readFile(path);
  const Value doc = parseJson(json.data(), json.size());
  std::vector<std::string> versions;
  for (size_t i = 0; i < doc["unicode"].size(); ++i) versions.push_back(doc["unicode"].at(i).string());
  check(versions == text::unicodeVersions(), "cases.json covers the tables' Unicode versions");
  check(text::unicodeIndex("16.0.0") == 4 && text::unicodeIndex("17.0.0") == -1 && text::unicodeIndex("") == -1,
        "unicodeIndex");

  const auto same = [](const std::vector<std::u32string>& got, const Value& want) {
    if (got.size() != want.size()) return false;
    for (size_t i = 0; i < got.size(); ++i) {
      if (text::encodeUtf8(got[i]) != want.at(i).string()) return false;
    }
    return true;
  };
  const Value& cases = doc["cases"];
  size_t bad = 0;
  size_t olderChecked = 0;
  for (int u = 0; u < static_cast<int>(versions.size()); ++u) {
    for (size_t i = 0; i < cases.size(); ++i) {
      const Value& c = cases.at(i);
      // The newest Python's answers, unless this version's differ.
      const Value* older = c.find("older") ? c["older"].find(versions[u]) : nullptr;
      if (older) ++olderChecked;
      const auto want = [&](const char* key) -> const Value& {
        const Value* v = older ? older->find(key) : nullptr;
        return v ? *v : c[key];
      };
      const std::u32string input = text::decodeUtf8(c["text"].string());
      const std::u32string low = text::lower(input, u);
      const bool ok = text::encodeUtf8(input) == c["text"].string() &&
                      text::encodeUtf8(low) == want("lower").string() && same(text::words(low, 2, u), want("words2")) &&
                      same(text::words(low, 1, u), want("words1")) &&
                      same(text::charNgrams(low, 1, 3, u), want("char13")) &&
                      same(text::charWbNgrams(low, 2, 4, u), want("charwb24")) &&
                      text::encodeUtf8(text::stripAccents(low, text::Accents::Unicode, u)) ==
                          want("unicode").string() &&
                      text::encodeUtf8(text::stripAccents(low, text::Accents::Ascii, u)) == want("ascii").string();
      if (!ok && bad++ < 5) {
        std::printf("  text case %zu, Unicode %s: lower '%s' (want '%s')\n", i, versions[u].c_str(),
                    text::encodeUtf8(low).c_str(), want("lower").string().c_str());
      }
    }
  }
  check(bad == 0, std::to_string(bad) + " text cases differ from Python");
  check(cases.size() > 3000 && olderChecked > 20, "text cases found, older versions included");

  // Token patterns (0.22): re.findall of each on the first cases' text, as it is.
  std::vector<text::TokenPattern> patterns;
  for (size_t k = 0; k < doc["patterns"].size(); ++k) {
    try {
      patterns.emplace_back(doc["patterns"].at(k).string());
    } catch (const std::exception& e) {
      check(false, "token pattern '" + doc["patterns"].at(k).string() + "' refused: " + e.what());
      return;
    }
  }
  size_t tokenBad = 0, tokenChecked = 0;
  for (int u = 0; u < static_cast<int>(versions.size()); ++u) {
    for (size_t i = 0; i < cases.size(); ++i) {
      const Value& c = cases.at(i);
      if (!c.find("tokens")) continue;
      const Value* older = c.find("older") ? c["older"].find(versions[u]) : nullptr;
      const Value& tokens = older && older->find("tokens") ? (*older)["tokens"] : c["tokens"];
      const std::u32string input = text::decodeUtf8(c["text"].string());
      for (size_t k = 0; k < patterns.size(); ++k) {
        ++tokenChecked;
        if (!same(patterns[k].findall(input, u), tokens.at(k)) && tokenBad++ < 5) {
          std::printf("  text case %zu, Unicode %s: pattern '%s' differs\n", i, versions[u].c_str(),
                      doc["patterns"].at(k).string().c_str());
        }
      }
    }
  }
  check(tokenBad == 0 && tokenChecked > 100000,
        std::to_string(tokenBad) + " of " + std::to_string(tokenChecked) + " token pattern matches differ from Python");
  for (size_t k = 0; k < doc["refused"].size(); ++k) {
    const std::string p = doc["refused"].at(k).string();
    bool threw = false;
    try {
      text::TokenPattern{p};
    } catch (const std::runtime_error&) {
      threw = true;
    }
    check(threw, "token pattern '" + p + "' refused");
  }
  // A pattern that backtracks a lot in re stays polynomial here.
  const text::TokenPattern slow("\\w*\\w*\\w*\\w*\\w*\\w*\\w*\\w*x");
  check(slow.findall(std::u32string(3000, U'a'), 4).empty(), "a backtracking pattern on a long word");
  const text::TokenPattern nested("(?:(?:\\w\\w?)+)+(?=\\w*!)x|(\\w+?)+?y");  // 0.22: groups and lookarounds
  check(nested.findall(std::u32string(3000, U'a'), 4).empty(), "a backtracking pattern with groups on a long word");

  // Bytes that aren't UTF-8 become U+FFFD, which splits words.
  const std::u32string broken =
      text::decodeUtf8(std::string("ab\xff"
                                   "cd\xc3(ef\xed\xa0\x80gh\xf0\x9f\x98",
                                   18));
  std::vector<std::string> got;
  for (const auto& w : text::words(broken, 2, 4)) got.push_back(text::encodeUtf8(w));
  check(got == std::vector<std::string>{"ab", "cd", "ef", "gh"}, "invalid UTF-8 splits words");
}

// CountVectorizer: the analyzer's steps on texts given in a call, and the
// checks on each field.
// HashingVectorizer by hand. With 4 columns, "ab" (h = -1681926305) goes to
// column 1, and "abc" (h = -1277324294) and "abcd" (h = 1139631978) to
// column 2, where with alternate_sign they cancel to a stored 0.
void testHashing() {
  std::printf("hashing\n");
  check(murmurhash3_32("", 0) == 0 && murmurhash3_32("a", 0) == 1009084850 && murmurhash3_32("ab", 0) == -1681926305 &&
            murmurhash3_32("abc", 0) == -1277324294 && murmurhash3_32("abcd", 0) == 1139631978 &&
            murmurhash3_32("hello world", 0) == 1586663183 && murmurhash3_32("caf\xc3\xa9", 0) == 605818632 &&
            murmurhash3_32("\xe6\x97\xa5\xe6\x9c\xac\xe8\xaa\x9e", 0) == -1515949417,
        "murmurhash3_32 matches sklearn.utils.murmurhash3_32");
  const auto step = [](const std::string& fields) {
    return "[{\"type\": \"HashingVectorizer\", " + fields +
           ", \"n_features\": 4, \"alternate_sign\": true, \"binary\": false, \"norm\": null, \"lowercase\": true,"
           " \"token_pattern\": \"(?u)\\\\b\\\\w\\\\w+\\\\b\", \"ngram_range\": [1, 1], \"stop_words\": null,"
           " \"unicode_version\": \"16.0.0\"}]";
  };
  const auto hashed = [&](const std::string& fields) {
    auto m = withFeatures({{"message", "text"}}, step(fields), kTransform);
    RowStrings strings(m->strings);
    const std::vector<double> X = {strings.id("ABC abcd ab")};
    std::vector<double> out(outputWidth(*m, Method::Transform));
    run(*m, Method::Transform, X.data(), 1, out.data(), &strings);
    return out;
  };
  check(sameValues(hashed("\"binary\": false"), {0, -1, 0, 0}), "HashingVectorizer: signs, and +1 - 1 = 0");
  check(sameValues(hashed("\"binary\": true"), {0, 1, 1, 0}), "binary sets the stored 0 to 1, as sklearn");
  check(sameValues(hashed("\"alternate_sign\": false"), {0, 1, 2, 0}), "without alternate_sign");
  check(sameValues(hashed("\"alternate_sign\": false, \"norm\": \"l1\""), {0, 1.0 / 3.0, 2.0 / 3.0, 0}), "l1");
  throwsWith([&] { withFeatures({{"message", "text"}}, step("\"n_features\": 1048577"), kTransform); },
             "'steps[0].n_features' must be a whole number from 1 to 1048576", "more than 2^20 columns");
  throwsWith([&] { withFeatures({{"message", "text"}}, step("\"n_features\": 1048576"), kTransform); },
             "the model's transform gives 1048576 columns per row; this runtime returns at most 65536",
             "a transform of 2^20 columns");
}

void testVectorizer() {
  std::printf("vectorizer\n");
  const auto step = [](const std::string& fields) {
    // `fields` first: of two equal keys the first counts, so they override the defaults.
    return "[{\"type\": \"CountVectorizer\", " + fields +
           ", \"lowercase\": true, \"token_pattern\": \"(?u)\\\\b\\\\w\\\\w+\\\\b\","
           " \"stop_words\": null, \"binary\": false, \"unicode_version\": \"16.0.0\"}]";
  };
  const std::string vocab = "\"vocabulary\": [\"the\", \"cat\", \"\\u03c3\\u03b1\\u03c2\", \"the cat\", \"cat cat\"]";
  const auto counts = [&](const std::string& fields, const std::string& text) {
    auto m = withFeatures({{"message", "text"}}, step(fields), kTransform);
    RowStrings strings(m->strings);
    const std::vector<double> X = {strings.id(text)};
    std::vector<double> out(outputWidth(*m, Method::Transform));
    run(*m, Method::Transform, X.data(), 1, out.data(), &strings);
    return out;
  };
  const std::string text = "The the THE cat, cat's \xce\xa3\xce\x91\xce\xa3!";  // ΣΑΣ lowercases to σας
  check(sameValues(counts(vocab + ", \"ngram_range\": [1, 2]", text), {3, 2, 1, 1, 1}),
        "CountVectorizer: lowercase, words of two letters up, final sigma, bigrams");
  check(sameValues(counts(vocab + ", \"ngram_range\": [2, 2]", text), {0, 0, 0, 1, 1}), "bigrams only");
  check(sameValues(counts(vocab + ", \"ngram_range\": [1, 2], \"stop_words\": [\"the\"]", text), {0, 2, 1, 0, 1}),
        "stop words go before n-grams are made");
  check(sameValues(counts(vocab + ", \"ngram_range\": [1, 1], \"binary\": true", text), {1, 1, 1, 0, 0}), "binary");
  check(sameValues(counts(vocab + ", \"ngram_range\": [1, 3]", ""), {0, 0, 0, 0, 0}), "an empty text");

  // 0.22: character n-grams. "a  b" collapses to "a b": char 1-2 gives a, " ", b, "a ", " b". char_wb 2-3
  // pads each word: " a ", then its 2-grams " a", "a " and its one 3-gram " a ", the same for b.
  const std::string chars = "\"vocabulary\": [\"a\", \" \", \"a \", \" b\", \" a \", \"  \"]";
  check(sameValues(counts(chars + ", \"analyzer\": \"char\", \"ngram_range\": [1, 2]", "A  b"), {1, 1, 1, 1, 0, 0}),
        "char: lowercased, a run of spaces is one, unigrams then bigrams");
  check(sameValues(counts(chars + ", \"analyzer\": \"char_wb\", \"ngram_range\": [2, 3]", "a  b"), {0, 0, 1, 1, 1, 0}),
        "char_wb: each word padded with spaces");
  check(sameValues(counts(chars + ", \"analyzer\": \"char\", \"ngram_range\": [1, 1], \"token_pattern\": \"\\\\w+\"",
                          "a\tb"), {1, 0, 0, 0, 0, 0}),
        "char: a lone tab stays a tab; the token pattern isn't read");
  check(sameValues(counts(vocab + ", \"analyzer\": \"word\", \"ngram_range\": [1, 1]", text), {3, 2, 1, 0, 0}),
        "analyzer \"word\" is the default");
  // Other token patterns (0.22): \S+ keeps the punctuation, so "cat," isn't "cat".
  check(sameValues(counts(vocab + ", \"ngram_range\": [1, 2], \"token_pattern\": \"\\\\S+\"", text), {3, 0, 0, 0, 0}),
        "token pattern \\S+: punctuation stays on the words");
  check(sameValues(counts(vocab + ", \"ngram_range\": [1, 1], \"token_pattern\": \"[a-z]{3}|\\\\w\"", "the cat's"),
                   {1, 1, 0, 0, 0}),
        "token pattern with alternatives");
  // strip_accents (0.22), after lowercasing: "Café" lowers to "café", then "unicode" gives "cafe";
  // "ascii" also drops what has no ASCII form ("Σ" lowers to "σ", which goes).
  const std::string accented = "\"vocabulary\": [\"cafe\", \"café\", \"a\"]";
  check(sameValues(counts(accented + ", \"ngram_range\": [1, 1]", "Café cafe\xcc\x81"), {1, 1, 0}),
        "no strip_accents: é is a word character, a combining accent ends the word");
  check(sameValues(counts(accented + ", \"ngram_range\": [1, 1], \"strip_accents\": \"unicode\"", "Café cafe\xcc\x81"),
                   {2, 0, 0}),
        "strip_accents unicode: precomposed and combining accents both go");
  check(sameValues(counts(accented + ", \"ngram_range\": [1, 1], \"strip_accents\": \"ascii\", \"analyzer\": \"char\"",
                          "\xce\xa3\xc3\x81"),
                   {0, 0, 1}),
        "strip_accents ascii: what has no ASCII form goes, before character n-grams");

  const auto refused = [&](const std::string& fields, const std::string& message, const std::string& what) {
    throwsWith([&] { withFeatures({{"message", "text"}}, step(fields), kTransform); }, message, what);
  };
  const std::string ngrams = ", \"ngram_range\": [1, 1]";
  refused(vocab + ngrams + ", \"unicode_version\": \"17.0.0\"",
          "'steps[0].unicode_version' is '17.0.0', but this runtime knows Unicode 13.0.0 to 16.0.0",
          "an unknown Unicode version");
  refused(vocab + ngrams + ", \"token_pattern\": \"(\\\\w)(\\\\w+)\"",
          "'steps[0].token_pattern' is '(\\w)(\\w+)', which this runtime can't run: it has more than one capturing group",
          "a token pattern with two groups");
  refused(vocab + ", \"ngram_range\": [2, 1]", "min_n <= max_n", "ngram_range backwards");
  refused(vocab + ", \"ngram_range\": [0, 1]", "ngram_range", "ngram_range from 0");
  refused(vocab + ", \"ngram_range\": [1, 33]", "ngram_range", "ngram_range past 32");
  refused("\"vocabulary\": []" + ngrams, "'steps[0].vocabulary' must not be empty", "an empty vocabulary");
  refused("\"vocabulary\": [\"a\", \"a\"]" + ngrams, "'steps[0].vocabulary' has 'a' twice", "a repeated term");
  refused("\"vocabulary\": [\"a\", 1]" + ngrams, "'steps[0].vocabulary' must be an array of strings", "a number term");
  refused(vocab + ngrams + ", \"stop_words\": \"english\"", "'steps[0].stop_words' must be an array of strings",
          "stop words by name");
  refused(vocab + ngrams + ", \"analyzer\": \"chars\"",
          "'steps[0].analyzer' is 'chars'; this runtime knows \"word\", \"char\" and \"char_wb\"",
          "an unknown analyzer");
  refused(vocab + ngrams + ", \"analyzer\": 1", "'steps[0].analyzer' must be", "a number analyzer");
  refused(vocab + ngrams + ", \"strip_accents\": \"latin\"",
          "'steps[0].strip_accents' must be null, \"unicode\" or \"ascii\"", "an unknown strip_accents");
  refused(vocab + ngrams + ", \"strip_accents\": true", "'steps[0].strip_accents' must be null", "strip_accents true");
  refused(vocab + ngrams + ", \"analyzer\": \"char\", \"stop_words\": [\"the\"]",
          "'steps[0].stop_words' must be null for a character analyzer", "stop words with characters");
  throwsWith([&] { withFeatures({{"message", "number"}}, step(vocab + ngrams), kTransform); },
             "reads one text column, but it receives 'message', which isn't text", "a number column");
  throwsWith([&] { withFeatures({{"a", "text"}, {"b", "text"}}, step(vocab + ngrams), kTransform); },
             "reads one text column, but it receives 2 columns", "two columns");
}

// TfidfTransformer on counts, by hand: sublinear_tf, idf, then l1 or l2
// over the row's stored values; a row of zeros stays zeros.
void testTfidf() {
  std::printf("tfidf\n");
  const auto model = [](const std::string& fields) {
    return withFeatures({{"a", "number"}, {"b", "number"}, {"c", "number"}},
                        "[{\"type\": \"TfidfTransformer\", " + fields + "}]", kTransform);
  };
  auto l1 = model("\"idf\": [1, 2, 4], \"norm\": \"l1\", \"sublinear_tf\": false");
  check(sameBits(runRows(*l1, Method::Transform, {2, 0, 1, 0, 0, 0}), {2.0 / 6.0, 0, 4.0 / 6.0, 0, 0, 0}),
        "TfidfTransformer: x * idf, then l1; a zero row stays zero");
  auto l2 = model("\"idf\": null, \"norm\": \"l2\", \"sublinear_tf\": true");
  const double t = std::log(4.0) + 1.0;
  const double n = std::sqrt(t * t + 1.0);
  check(sameBits(runRows(*l2, Method::Transform, {4, 1, 0}), {t / n, 1.0 / n, 0}),
        "TfidfTransformer: log(x) + 1, no idf, then l2");
  auto none = model("\"idf\": [1, 2, 4], \"norm\": null, \"sublinear_tf\": false");
  check(sameBits(runRows(*none, Method::Transform, {1, 1, 1}), {1, 2, 4}), "no norm");
  throwsWith([&] { model("\"idf\": [1, 2], \"norm\": \"l1\", \"sublinear_tf\": false"); }, "steps[0].idf",
             "idf of the wrong length");
  throwsWith([&] { model("\"idf\": [1, 2, 4], \"norm\": \"max\", \"sublinear_tf\": false"); },
             "'steps[0].norm' must be 'l1', 'l2' or null", "an unknown norm");
  throwsWith([&] { model("\"idf\": [1, null, 4], \"norm\": \"l1\", \"sublinear_tf\": false"); },
             "'steps[0].idf' must hold finite numbers", "a missing idf");
  throwsWith([&] { runRows(*l1, Method::Transform, {1, nan, 1}); }, "'b' is missing (null or NaN)",
             "TfidfTransformer refuses missing values");
}

}  // namespace lktest
