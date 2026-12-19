---
title: Testing and contributing
group: Internals
---

# Testing and contributing

## Repository layout

| Path | What |
|---|---|
| `src/` | the TypeScript API: loaders, `useModel`, `LearnkitModel` |
| `cpp/` | the C++ core (C++17, no dependencies) and the JSI bindings |
| `ios/` | the iOS module provider |
| `python/` | `learnkit-export`; its tests in `python/tests/`, a file per family |
| `docs/` | these pages; `scripts/build-docs.mjs` builds the site |
| `test/cpp/` | C++ core tests: `main()` in `learnkit_test.cpp`, a file per area (`steps_test.cpp`, `trees_test.cpp`, ...), shared helpers in `TestSupport.h` |
| `test/jsi/` | a Hermes host that runs `jsi_test.js` against the bindings and the built TypeScript |
| `test/format/` | hand-written model files for format tests |
| `test/fixtures/` | parity fixtures from `scripts/generate_fixtures.py` |
| `example/`, `example-expo/`, `benchmark/` | the [example apps](example-apps.md) |

## Running the tests

```sh
npm install
npm run test:cpp      # C++ core and parity fixtures: needs cmake and a C++17 compiler; seconds
npm run test:jsi      # JSI bindings in Hermes: needs ninja and CMake 3.21+; builds Hermes on first run
pip install -e "python[test]"
npm run test:python   # the exporter; run test:cpp first so its cross-checks run
npm run typecheck
```

The C++ tests also run under the sanitizers:

```sh
cmake -S test/cpp -B build/asan -DCMAKE_BUILD_TYPE=Debug -DLEARNKIT_SANITIZE=ON   # ASan + UBSan
cmake -S test/cpp -B build/tsan -DCMAKE_BUILD_TYPE=Debug -DLEARNKIT_TSAN=ON       # TSan
cmake --build build/asan -j && ./build/asan/learnkit_test test/format test/fixtures
```

`LEARNKIT_SANITIZE=ON scripts/test-jsi.sh` runs the JSI tests with ASan and UBSan, and `LEARNKIT_TSAN=ON scripts/test-jsi.sh` with TSan; the JSI tests call one model from a second runtime on another thread, as a worklet library does.

## Fuzzing

A model can come from a download or a damaged cache, so the loader must refuse any bad file with an error, and a file it accepts must be safe to predict with. `test/fuzz/fuzz_load.cpp` checks both: it loads the input and runs every method the model claims. It runs under ASan and UBSan, with allocations capped at 64 MB.

```sh
cmake -S test/fuzz -B build/fuzz && cmake --build build/fuzz -j
ASAN_OPTIONS=max_allocation_size_mb=64:allocator_may_return_null=0 \
  ./build/fuzz/learnkit_fuzz_standalone --mutate 100000 test/format/*.lk.json test/fixtures/*.lk.json
```

The standalone driver mutates the test models in ways aimed at the format: edge-value numbers, emptied, shortened or repeated arrays, swapped strings. It prints its seed, and leaves a failing input in `fuzz-crash.lk.json`. Pass `--seed` to repeat a run. CI runs it, then three minutes of coverage-guided libFuzzer (`-DLEARNKIT_LIBFUZZER=ON`, which needs a clang with libFuzzer; Apple's has none).

## Fixtures

`scripts/generate_fixtures.py` fits small models that cover each step's parameters and edge cases, and exports each with a sample. The cases are in `scripts/fixturegen/`, a module per family. The C++ tests check every fixture three ways:

- `selfTest()` passes;
- every method gives the same bits for the whole sample as for each row alone;
- the same bits again with the batch split over four threads.

Transforms must equal the scikit-learn output exactly.

Never edit a fixture by hand; change the generator and run `python scripts/generate_fixtures.py`. The output is deterministic.

## Continuous integration

Every pull request runs:

- the C++ tests, in release and under ASan + UBSan and TSan, and the TypeScript build;
- the JSI tests in Hermes;
- the exporter tests against scikit-learn 1.6, 1.7, 1.8, 1.9 and 1.10, each regenerating the fixtures and running the C++ runtime on them;
- the example apps: typecheck and bundle, an Android native build, and an iOS build with Swift Package Manager;
- the Expo example and the benchmark app: typecheck and bundle.

## Releasing

Both packages share one version, written in four places: `package.json`, `kVersion` in `cpp/LearnkitJsi.cpp`, and `__version__` and `version` in the exporter (`python/learnkit_export/__init__.py`, `python/pyproject.toml`). A test checks that they agree.

1. Bump all four and add a section to `CHANGELOG.md`, in a pull request.
2. After it merges, tag `main` and push the tag: `git tag v0.2.0 && git push origin v0.2.0`.
3. `.github/workflows/release.yml` checks that the tag matches every version and runs the tests. Then it:
   - stages react-native-learnkit on npm; a maintainer approves it with 2FA (`npm stage list react-native-learnkit`, then `npm stage approve <stage-id>`);
   - publishes learnkit-export to PyPI through trusted publishing;
   - creates the GitHub release.

A tag with a suffix (`v0.2.0-rc.1`) publishes to npm under the `next` dist-tag and skips PyPI.

## The docs

These pages are the Markdown files in `docs/`, each with `title` and `group` front matter. `npm run docs:build` builds them into one self-contained HTML file, `build/docs/index.html`, and fails on a broken internal link. A link to another page is written as a relative Markdown link, such as `[Loading models](loading-models.md#errors)`, so the files also read on GitHub. Pushes to `main` publish the site to GitHub Pages.

## Adding a step

A new scikit-learn class touches both sides of the format:

1. **The exporter:** an export function in its family's module under `python/learnkit_export/_steps/` (named after the C++ file, such as `trees.py`), registered with `@register`.
2. **The runtime:** a factory in `cpp/` registered in `stepKinds()` in `cpp/Model.cpp`. A test checks that the two registries agree.
3. **The spec:** its fields and formula on its family's page under [Steps](model-format.md#steps) (`docs/format/`), and a row in [Supported models](supported-models.md).
4. **Fixtures:** cases in its family's module under `scripts/fixturegen/` covering its parameters, then regenerate.

Repeat the scikit-learn arithmetic in the same order, and add `#pragma clang fp contract(off)` to a new step file. A new `.cpp` file goes into `cpp/sources.cmake`, which every CMake build includes; configuring fails on a file it doesn't list.
