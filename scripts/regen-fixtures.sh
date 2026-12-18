#!/usr/bin/env bash
# Regenerates test/fixtures with the repository's environment (.venv,
# scikit-learn 1.10), then puts back the files that changed only by noise:
# - a different exporter_version (a development version stamps each file);
# - four k-means fixtures whose fit differs on every run;
# - a binary fixture (<name>.lkb) whose JSON twin went back.
# Then lists the new files, which `git add` must name too (a new fixture
# often comes with a new <name>.expected.json).
set -euo pipefail
cd "$(dirname "$0")/.."

# XGBoost and LightGBM need an OpenMP runtime on macOS; scikit-learn ships one.
DYLD_LIBRARY_PATH="$PWD/.venv/lib/python3.12/site-packages/sklearn/.dylibs${DYLD_LIBRARY_PATH:+:$DYLD_LIBRARY_PATH}" \
  .venv/bin/python scripts/generate_fixtures.py

strip_version() { sed -E 's/"exporter_version":"[^"]+"//'; }
for f in $(git diff --name-only -- test/fixtures | grep -v '\.lkb$'); do
  if git show "HEAD:$f" 2>/dev/null | strip_version | cmp -s - <(strip_version < "$f"); then
    git checkout -q -- "$f"
  fi
done
git checkout -q -- \
  test/fixtures/kbins_onehot_kmeans_logistic.lk.json \
  test/fixtures/kmeans_raw_large.lk.json \
  test/fixtures/kmeans_scaled.lk.json \
  test/fixtures/packed_kmeans.lk.json
# A binary file (<name>.lkb) is its JSON's twin: back with it.
for f in $(git diff --name-only -- 'test/fixtures/*.lkb'); do
  if git diff --quiet -- "${f%.lkb}.lk.json"; then git checkout -q -- "$f"; fi
done

echo "Changed:"
git diff --name-only -- test/fixtures | sed 's/^/  /'
echo "New (git add these too):"
git ls-files --others --exclude-standard -- test/fixtures | sed 's/^/  /'
