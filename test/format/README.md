# Format test files

Hand-written `.lk.json` files that exercise the model file loader
(docs/model-format.md). `classifier_with_sample.lk.json` embeds a parity sample
whose outputs were worked out by hand from the formulas in the spec.

These are not generated fixtures: the parity fixtures are trained and written
by `scripts/generate_fixtures.py` into `test/fixtures/`. Don't hand-edit those.
