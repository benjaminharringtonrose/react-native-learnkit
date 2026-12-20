---
title: Versions and stability
group: Reference
---

# Versions and stability

From 1.0, react-native-learnkit and learnkit-export follow [semantic versioning](https://semver.org). The two packages share a version number and are released together. This page says what that covers.

## The promises

### 1. The API doesn't break before 2.0

- **TypeScript:** everything exported from `react-native-learnkit` and documented in the [API reference](api-reference.md): the loaders, the hooks, `LearnkitModel`'s members, the `worklet*` functions and the exported types.
- **Python:** everything in `learnkit_export.__all__`: `export`, `build_document`, `to_binary`, `file_sha256`, `supported_steps`, the error classes and `REASONS`.
- **Error codes:** the [codes](errors.md) and what each means. A new code may be added in a minor release, so a `switch` over them needs a default.

A minor release adds things: methods, options, model kinds, error codes. A name that is going away is first marked deprecated in a minor release, keeps working for the rest of 1.x, and is removed in 2.0.

Not covered, and free to change in any release:

- **Error messages.** They name the field, feature or step at fault and keep being reworded. Branch on `error.code`, never on the text.
- **Anything not exported or documented:** `globalThis.__learnkit`, the C++ sources and headers, the exporter's modules whose names start with an underscore, the WebAssembly build's C functions.
- **Performance.** Releases aim to get faster, and the [benchmarks](compared-with-onnx.md) are rerun, but a timing is not a promise.

### 2. Files keep loading

Every model file written by any released learnkit-export, 0.x included, loads and runs in every 1.x runtime and gives the same outputs. A file an app shipped or a server published never needs re-exporting because the library was upgraded.

This is tested, not just intended: the repository keeps files written by every released exporter, each with scikit-learn's outputs, and every change to the runtime is checked against all of them.

The other direction is deliberately not promised: a file written by a newer exporter may use something an older runtime doesn't have. An older runtime refuses such a file with an [`unsupported`](errors.md) error naming what it lacks; it never computes something different. [`inspectModelFile`](api-reference.md) answers "can this runtime run this file?" without loading it, for apps that download models. The rule for how the format may grow is in the spec under [Compatibility](model-format.md#compatibility).

XGBoost's, LightGBM's and CatBoost's own model files are those libraries' formats, which this promise can't speak for; the kinds of file read are listed under [Loading models](loading-models.md#xgboost-lightgbm-and-catboost-files), and a file that loads today keeps loading.

### 3. Parity

Outputs match scikit-learn's by the rule in the spec ([Parity](model-format.md#parity)): bit for bit where scikit-learn's own arithmetic allows, within the stated tolerance where it goes through BLAS or an iterative solver. The rule itself is part of the promise: loosening it would be a breaking change.

A file with a sample carries scikit-learn's outputs, and [`selfTest()`](checking-parity.md) checks the device against them.

When a library changes what a model computes between its own versions, the exporter writes into the file what the version that fitted the model computes, and the runtime follows the file.

### 4. What is supported, and for how long

The versions of React Native, scikit-learn, Python, XGBoost, LightGBM and CatBoost the library works with are listed under [Installation](installation.md#support-policy), and each is a CI job.

Ranges move with the ecosystem: the two latest React Native minors, the last two years of scikit-learn. **Dropping an old version from a range happens in a minor release**, and the changelog says so first. That is not treated as a breaking change, because an app on an old React Native keeps working on the learnkit version it has, and files keep loading whichever scikit-learn wrote them (promise 2).

## What each kind of release contains

| Release | May contain |
|---|---|
| Patch (1.0.x) | Fixes, documentation, support for a new scikit-learn release |
| Minor (1.x.0) | New API, model kinds, options and error codes; deprecations; an old platform version dropped from the support range |
| Major (2.0.0) | Removal of deprecated names; any other breaking change |

A fix that changes an output is a patch when the old output disagreed with scikit-learn: matching scikit-learn is the contract.

## Security fixes

Security fixes go into the latest release. They never require re-exporting: the checks are in the runtime. See [Security](security.md).

## Before 1.0

0.x releases added model kinds quickly and occasionally renamed things. [Migrating to 1.0](migrating-to-1.0.md) lists what changed on the way.
