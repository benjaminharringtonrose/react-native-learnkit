---
name: add-step
description: Add support for a scikit-learn class (a transformer, encoder or estimator) to react-native-learnkit end to end - the exporter in python/, the C++ step, both registries, the docs, parity fixtures and tests. Use this whenever the user asks to support a new sklearn step or model ("add PCA", "support KBinsDiscretizer", "can we run TargetEncoder?", "v0.4 transformers"), extend an existing step with a new parameter or option, or when an export fails with UnsupportedStepError for something they want, even if they don't say "step".
---

# Adding a step kind

A step is one scikit-learn class the runtime can run. Supporting one touches
both sides of the file format and the docs, and nothing counts as supported
until parity fixtures pass. CLAUDE.md has the rules ("Rules that are easy to
break"); this is the order to apply them in, with a check after each part so
a mistake shows up where it was made.

Use an existing step of the same shape as the template and follow it
closely:

| Shape | Template |
|---|---|
| Per-column transformer (same columns out) | `MaxAbsScaler`, `RobustScaler` in `cpp/Steps.cpp` |
| Transformer that changes the columns | `SimpleImputer` (`add_indicator`), `OneHotEncoder` in `cpp/Encoders.cpp` |
| Takes string category columns | `OrdinalEncoder` (`acceptsStrings()`) |
| Linear estimator | `makeLinearClassifier` / `makeLinearRegressor` in `cpp/Steps.cpp` |
| Trees | `cpp/Trees.cpp` |
| Naive Bayes | `cpp/NaiveBayes.cpp` |
| Fixed set of columns kept or derived (selectors, `PolynomialFeatures`) | `cpp/Preprocessing.cpp` |
| Matches within tolerance (BLAS, scipy) | `PCA` in `cpp/Decomposition.cpp`, `KMeans` in `cpp/Clustering.cpp` |
| Fills from other rows or columns | `KNNImputer`, `IterativeImputer` in `cpp/Imputers.cpp` |
| Holds whole pipelines (ensembles, wrappers) | `VotingClassifier`, `BaggingRegressor` in `cpp/Ensembles.cpp` (`readNestedPipeline()`) |

## 0. Read scikit-learn first

Find the class's `transform` / `predict` / `predict_proba` /
`decision_function` in the installed scikit-learn
(`.venv/bin/python -c "import sklearn, inspect; from sklearn.X import Y; print(inspect.getsource(Y.transform))"`),
and in each version CI tests (1.6 to 1.10: `.github/workflows/ci.yml`).
Note:

- the fitted attributes it reads, and which version added or renamed them;
- the exact arithmetic and its order: the C++ must repeat it (`x -= mean;
  x /= scale`, not `x * (1/scale)`), because transforms must be
  bit-identical;
- dtype: does it cast to float32 (trees do), or compute in float64?
- missing values (NaN) and unknown categories: what it does with each;
- **BLAS and scipy.** If the result comes from a matrix product (anything
  through `safe_sparse_dot` on 2-D data) or a compiled numpy/scipy routine
  that may fuse multiply-adds on arm64, bit-identical isn't possible. The
  step overrides `exact()` to return false and `magnitude()` to give the
  tolerance's scale (`docs/model-format.md`, "Parity"); follow `PCA`. Where
  ties at a cut-off depend on the rounding (neighbours), mark the row with
  `unsettled()` so `selfTest()` skips it.

Decide the file fields: the smallest set of fitted values that reproduces
the computation, named after scikit-learn's attributes without the
trailing underscore. Derive values from scikit-learn's own outputs (e.g.
call `transform` on probe inputs) rather than private attributes wherever
you can; private attributes change between versions.

## 1. Exporter (`python/learnkit_export/_steps/`)

The step goes in its family's module (`linear.py`, `trees.py`,
`neighbors.py`, ...: named after the C++ file that runs it); a new family
gets a new module, imported in `_steps/__init__.py`.

```python
@register("NewStep")
def _new_step(step):
    return {
        "type": "NewStep",
        "scale": _floats(step.scale_, "NewStep.scale_"),
        # `option` arrived in scikit-learn 1.9.
        "option": bool(getattr(step, "option", False)),
    }
```

- Use the helpers in `_steps/_base.py` (`_floats`, `_optional_floats`,
  ...): they write NaN as `null` and refuse infinities, which keeps the
  file strict JSON.
- A setting the runtime doesn't support raises `ExportError` naming the
  step and the setting, rather than exporting something that would give
  different answers. Go through what the step can be fitted on, not just
  its parameters; these have all slipped through before:
  - float32 data or a float32 target, where scikit-learn then computes in
    float32 (`_float64_coef` refuses it);
  - several target columns, where the runtime expects one (a regressor
    inside a wrapper must predict one value per row);
  - the step inside a wrapper or ensemble (`_nested_pipeline`), or as the
    last step (a selector like `RFE` holds its own `estimator_`:
    `with_final_estimator`);
  - a fit without `n_features_in_` (fitted on something other than an
    array), where the helpers that read input kinds must return None
    rather than fail.
- Never pickle anything, and never read a pickle.

## 2. Runtime

- `cpp/Steps.h`: declare the factory next to the others
  (`std::unique_ptr<Transformer> makeNewStep(const StepInput& in);`).
- The step class in the file for its family, with
  `#pragma clang fp contract(off)` already at the top of that file (add it
  to a new file). The constructor reads every field through `Params.h`
  (`columns`, `optionalColumns`, `integers`, `boolean`, `wholeNumber`, ...),
  which check sizes and name the field in their errors.
- Untrusted files: every count, index or size goes through
  `params::wholeNumber` / `integers` with bounds, and anything that sizes an
  allocation must be backed by arrays actually present in the file (a
  "width" field alone must not allocate a million columns).
- Work one row at a time (`transform(const double* in, double* out)`), so
  batch, single-row and async calls give the same bits.
- A bad input value throws `ValueError` naming the column and the step.
- `cpp/Model.cpp` `stepKinds()`: add `{"NewStep", Role::..., make..., ...}`
  in the group it belongs to.
- If the step needs a new kind of input from the app (as `DictVectorizer`
  needed features a row may leave out, `optionalFeatures`), that's a file
  format and native API change: the "format has two sides" and "Native API
  changes touch seven places" rules in CLAUDE.md apply, web included.
- A new `.cpp` file goes into `cpp/sources.cmake` (`LEARNKIT_CORE_SOURCES`),
  which all four CMake builds include. Keep it C++17.

Check: `npm run test:cpp` builds and passes (no fixtures for it yet).

## 3. Fixtures (`scripts/fixturegen/`)

Add cases in the family's module (`scripts/fixturegen/trees.py`, ...: the
same names as the exporter's), inside its `add_fixtures(add)`, with
`add(name, model, data, extra)`. The datasets and row helpers are in
`fixturegen/data.py`; a helper two families share goes there too, not
inside one `add_fixtures` (a local helper shadowing a `data.py` one is how
the LightGBM pandas fixtures got the wrong sample rows before the split).
A new family module is called from `fixturegen/__init__.py`.

- the defaults on a real dataset (`diabetes()`, `cancer()`, `iris()`, or
  `churn()` for string categories);
- each option that changes the arithmetic, gated by `has_param` when it
  arrived after scikit-learn 1.6;
- missing values (`with_missing()`) if the step accepts them;
- inside a `Pipeline` and, for transformers, inside a `ColumnTransformer`;
- `extra=` rows outside the training range (or unseen categories with
  `unseen`), where clipping or unknown handling shows.

Regenerate with the repository's environment (scikit-learn 1.10), and never
hand-edit a fixture:

```sh
scripts/regen-fixtures.sh   # generates, reverts the noise, lists changed and new files
npm run test:cpp            # parity on every fixture, new ones included
```

The script puts back files whose only change is `exporter_version`, and
the k-means fixtures that differ on every run, so the diff shows only what
your change did. When committing, `git add` every new file it lists:
a fixture often comes with a new `<name>.expected.json`, and leaving that
out passes locally and fails CI.

A parity failure names the fixture, method and row. Compare the
arithmetic order with scikit-learn before touching tolerances: the
tolerances are part of the format's promise (`docs/model-format.md`,
"Parity").

## 4. Tests

- `npm run test:python` (after test:cpp, so the cross-checks run).
  `test_registry_matches_the_runtime` checks that `stepKinds()` and the
  exporter list the same names, and reads `docs/supported-models.md` too,
  so do step 5's docs before expecting it to pass. `tests/test_coverage.py`
  checks every scikit-learn estimator is registered or listed: a class
  that was on `LATER` or `WONT_SUPPORT` in `_steps/coverage.py` (and in the tables at
  the end of `docs/supported-models.md`) comes off both.
  `test_refuses_unsupported_steps_by_name` uses `PCA` as its example of an
  unsupported step: when adding PCA, switch it to a class that's still
  unsupported.
- Exporter tests for the step (what it writes, what it refuses) go in its
  family's file under `python/tests/` (`test_trees.py`, `test_text.py`, ...;
  `test_format.py` for the document as a whole), helpers in
  `python/tests/support.py`.
- Add C++ error tests in the area's file under `test/cpp/` (`steps_test.cpp`,
  `trees_test.cpp`, ...; `throwsWith(...)`, helpers in `TestSupport.h`)
  for each field the constructor checks: wrong length, out-of-range index,
  missing field. Messages name the field.
- Fuzz the new step: build `test/fuzz` and run the standalone mutator over
  the fixtures (command in CLAUDE.md). The fuzzer runs every method on
  every model that loads, so a file that loads must be safe to run.
- `npm run test:jsi` if the step adds an output kind or a method (and
  `npm run test:web` with `EMSDK_PYTHON=$PWD/.venv/bin/python`).
- Older scikit-learn: `scripts/check-old-sklearn.sh` generates the
  fixtures with 1.6 to 1.9 (or the versions given) and checks them, as
  CI's exporter matrix does. The first run makes the environments (a
  minute or two each).

## 5. Docs

- Its family's page under `docs/format/` (`trees.md`, `encoders.md`, ...):
  a `###` heading with the `type`, a `| Field | Meaning |` table (a bullet
  per field where the fields nest), then `**Transform:**` or `**Output:**`
  with the formula, as the steps beside it do.
- `docs/supported-models.md`: a row (component, methods), or extend an
  existing row.
- `CHANGELOG.md` under "Unreleased".
- `npm run docs:build` (fails on broken links).

## Done when

The step exports, loads and matches scikit-learn on its fixtures in every
supported scikit-learn version; error tests and a fuzz run pass; the two
docs pages list it. Report to the user what the step supports, what it
refuses (and the message), and anything scikit-learn does that the runtime
deliberately doesn't.
