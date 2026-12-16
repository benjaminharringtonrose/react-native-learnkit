# Format test files

Hand-written `.lk.json` files that exercise the model file loader
(docs/model-format.md). They hold no fitted parameters, so they stay valid
only while the loader accepts files without steps (M0).

These are not generated fixtures. From M1 on, parity fixtures are trained
and written by `scripts/generate_fixtures.py` into `test/fixtures/`; don't
hand-edit those.
