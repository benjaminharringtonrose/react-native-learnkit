#!/usr/bin/env bash
# Builds Hermes (once) and runs the JSI binding tests inside it.
#
#   scripts/test-jsi.sh               # uses/creates .hermes/ in the repo
#   HERMES_DIR=/path scripts/test-jsi.sh
#   LEARNKIT_SANITIZE=ON scripts/test-jsi.sh   # ASan + UBSan
#   LEARNKIT_TSAN=ON scripts/test-jsi.sh       # TSan
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
HERMES_DIR="${HERMES_DIR:-$ROOT/.hermes}"
# Hermes release used by the React Native version in devDependencies.
HERMES_TAG="${HERMES_TAG:-$(cat "$ROOT/node_modules/react-native/sdks/.hermesv1version" 2>/dev/null || echo main)}"

if [ ! -f "$HERMES_DIR/build/lib/libhermesvm.so" ] && [ ! -f "$HERMES_DIR/build/lib/libhermesvm.dylib" ]; then
  if [ ! -d "$HERMES_DIR/src" ]; then
    git clone --depth 1 --branch "$HERMES_TAG" https://github.com/facebook/hermes.git "$HERMES_DIR/src"
  fi
  cmake -S "$HERMES_DIR/src" -B "$HERMES_DIR/build" -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DHERMES_UNICODE_LITE=ON -DHERMES_ENABLE_INTL=OFF -DHERMES_ENABLE_TEST_SUITE=OFF
  ninja -C "$HERMES_DIR/build" lib/libhermesvm.so 2>/dev/null || ninja -C "$HERMES_DIR/build" hermesvm
fi

(cd "$ROOT" && npm run build >/dev/null)
cmake -S "$ROOT/test/jsi" -B "$ROOT/build/jsi" -DHERMES_SRC="$HERMES_DIR/src" -DHERMES_BUILD="$HERMES_DIR/build" \
  -DLEARNKIT_SANITIZE="${LEARNKIT_SANITIZE:-OFF}" -DLEARNKIT_TSAN="${LEARNKIT_TSAN:-OFF}"
cmake --build "$ROOT/build/jsi" -j
if [ "${LEARNKIT_TSAN:-OFF}" = "ON" ]; then
  export TSAN_OPTIONS="suppressions=$ROOT/test/jsi/tsan.supp ${TSAN_OPTIONS:-}"
fi
"$ROOT/build/jsi/jsi_host" "$ROOT/test/jsi/jsi_test.js" "$ROOT/test/format" "$ROOT/lib/commonjs"
