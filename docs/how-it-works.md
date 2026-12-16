---
title: How it works
group: Internals
---

# How it works

## The file

The exporter reads a fitted pipeline in Python and writes each step's fitted parameters to JSON: means and scales, encoder lookup tables, coefficients, and tree nodes in scikit-learn's own numbering. The file is strict JSON, so Metro can import it: missing values are `null`, and infinities appear only as split thresholds, written as strings. Numbers are written with Python's `repr`, the shortest text that reads back to the same double, so the app sees exactly the fitted values. The format is specified in [Model file format](model-format.md).

## The TurboModule

The package is a pure C++ TurboModule: there is no Java, Kotlin or Objective-C logic. Its codegen spec has one method, `install()`, which installs the JSI bindings on `globalThis.__learnkit`. The TypeScript wrapper calls it on first use. On iOS a module provider registers it; on Android autolinking builds the C++ with the app's CMake.

## Loading

`loadModel` parses the text with the library's own JSON parser, then validates the whole file before building anything. Every field is checked for type and length, step by step, and each step checks its inputs against the step before it, so a bad file fails at load time with a message that names the field. Loading builds:

- the input schema, with a string table for category values;
- the transformer steps, as C++ objects holding flat arrays;
- the estimator: linear coefficients, naive Bayes statistics, or trees as flat node arrays per estimator.

## A row

Each row goes through the steps one at a time, in two scratch buffers:

1. **Reading.** A row object's values are read by feature name. Category strings become ids in the model's string table; a string the model never saw gets a per-call id, so encoders treat it as unknown and `transform` can still return it.
2. **Transformers.** Each step checks the values it can't take (missing or infinite) and then transforms the row, repeating scikit-learn's arithmetic in the same order. The C++ is built with `-ffp-contract=off`, so the compiler doesn't fuse multiply-adds that numpy doesn't fuse.
3. **The estimator.** Trees see the row rounded to float32, as scikit-learn casts it. Sums follow numpy's pairwise summation where scikit-learn uses `np.sum`.

Because every path processes rows the same way, results are bit-identical whether you pass one row or many, objects or a `Float64Array`, sync or async.

## JSI bindings

A loaded model is a JSI host object. Sync methods run on the JS thread, and read a `Float64Array` in place. Async methods copy the input, run on the worker pool, and resolve through React Native's `CallInvoker` on the JS thread. Results are written straight into a new `Float64Array`, and the TypeScript wrapper shapes them into arrays for row-object input.

## Thread safety

A loaded model is read-only. All computation state lives in per-call buffers, so any number of calls, sync or async, can use one model at once. Async calls hold a shared reference to the model, so disposing it during a call is safe. The worker pool is shared by every model and never destroyed, so no work can outlive it at app exit.
