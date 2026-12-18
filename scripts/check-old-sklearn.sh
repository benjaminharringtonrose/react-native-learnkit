#!/usr/bin/env bash
# Generates the parity fixtures with older scikit-learn releases and checks
# them against the runtime, as CI's exporter matrix does (1.6 to 1.9; 1.10 is
# the repository's own .venv and test/fixtures).
#
#   scripts/check-old-sklearn.sh            # every version
#   scripts/check-old-sklearn.sh 1.6 1.8    # some
#
# Each version gets a uv environment under $LEARNKIT_SKLEARN_ENVS (default
# ~/.cache/learnkit-sklearn), made on first use. Fixtures go to a temporary
# folder; test/fixtures isn't touched. XGBoost and LightGBM aren't installed,
# so their fixtures are skipped here (CI covers them).
set -euo pipefail
cd "$(dirname "$0")/.."

ENVS="${LEARNKIT_SKLEARN_ENVS:-$HOME/.cache/learnkit-sklearn}"
VERSIONS=("$@")
[ ${#VERSIONS[@]} -gt 0 ] || VERSIONS=(1.6 1.7 1.8 1.9)

cmake -S test/cpp -B build/test -DCMAKE_BUILD_TYPE=Release >/dev/null
cmake --build build/test -j >/dev/null

failed=()
for v in "${VERSIONS[@]}"; do
  env="$ENVS/$v"
  if [ ! -x "$env/bin/python" ]; then
    echo "== scikit-learn $v: making $env"
    uv venv -q --python 3.12 "$env"
    uv pip install -q --python "$env/bin/python" "scikit-learn~=$v.0" pandas
  fi
  out="$(mktemp -d)"
  echo "== scikit-learn $($env/bin/python -c 'import sklearn; print(sklearn.__version__)')"
  DYLD_LIBRARY_PATH="$env/lib/python3.12/site-packages/sklearn/.dylibs" "$env/bin/python" -c "
import pathlib, sys, warnings
warnings.simplefilter('ignore')
sys.path[:0] = ['scripts', 'python']
import generate_fixtures
generate_fixtures.generate(pathlib.Path(sys.argv[1]))
" "$out" 2>"$out.err" || { echo "generating failed: see $out.err"; failed+=("$v"); continue; }
  if ./build/test/learnkit_test --fixtures "$out" | tail -1; then rm -rf "$out" "$out.err"; else failed+=("$v"); echo "fixtures kept in $out"; fi
done

if [ ${#failed[@]} -gt 0 ]; then echo "Failed: ${failed[*]}"; exit 1; fi
echo "All passed."
