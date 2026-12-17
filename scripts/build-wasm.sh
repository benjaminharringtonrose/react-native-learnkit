#!/usr/bin/env bash
# Builds the C++ core as WebAssembly for the package's web entry:
# src/web/learnkit-wasm.js (generated, not committed), one JavaScript file
# with the module embedded, so bundlers need no setup for .wasm files.
#
#   scripts/build-wasm.sh            # uses/creates .emsdk/ in the repo
#   EMSDK=/path/to/emsdk scripts/build-wasm.sh
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
EMSDK_DIR="${EMSDK:-$ROOT/.emsdk}"
EMSCRIPTEN_VERSION="${EMSCRIPTEN_VERSION:-7.0.5}"
OUT="$ROOT/src/web/learnkit-wasm.js"
mkdir -p "$(dirname "$OUT")"

if ! command -v em++ >/dev/null 2>&1; then
  if [ ! -x "$EMSDK_DIR/emsdk" ]; then
    git clone --depth 1 https://github.com/emscripten-core/emsdk.git "$EMSDK_DIR"
  fi
  # emsdk needs Python 3.8 or newer.
  if [ -z "${EMSDK_PYTHON:-}" ] && [ -x "$ROOT/.venv/bin/python" ]; then export EMSDK_PYTHON="$ROOT/.venv/bin/python"; fi
  if [ ! -f "$EMSDK_DIR/upstream/emscripten/emscripten-version.txt" ] ||
    ! grep -q "\"$EMSCRIPTEN_VERSION\"" "$EMSDK_DIR/upstream/emscripten/emscripten-version.txt"; then
    "$EMSDK_DIR/emsdk" install "$EMSCRIPTEN_VERSION"
    "$EMSDK_DIR/emsdk" activate "$EMSCRIPTEN_VERSION" >/dev/null
  fi
  # shellcheck disable=SC1091
  source "$EMSDK_DIR/emsdk_env.sh" >/dev/null 2>&1
fi

# Every core file; the JSI bindings and the TurboModule are React Native's.
SOURCES=()
for f in "$ROOT"/cpp/*.cpp; do
  case "$(basename "$f")" in
    LearnkitJsi.cpp | NativeLearnkitModule.cpp) ;;
    *) SOURCES+=("$f") ;;
  esac
done

# -Oz: the smallest module (408 KB against 694 KB at -O3, at about the same
# speed): on the web it is downloaded.
# -ffp-contract=off: no fused multiply-add, as in every other build.
# -fwasm-exceptions: the core throws std::runtime_error; the C functions catch.
VERSION="$(node -p "require('$ROOT/package.json').version")"
em++ -std=c++17 -Oz -ffp-contract=off -fwasm-exceptions -DLEARNKIT_VERSION="\"$VERSION\"" \
  "${SOURCES[@]}" "$ROOT/cpp/wasm/LearnkitWasm.cpp" \
  -sMODULARIZE=1 -sEXPORT_NAME=createLearnkitWasm -sSINGLE_FILE=1 \
  -sENVIRONMENT=web,worker -sALLOW_MEMORY_GROWTH=1 -sFILESYSTEM=0 \
  -sEXPORTED_FUNCTIONS=_malloc,_free \
  -sEXPORTED_RUNTIME_METHODS=UTF8ToString,HEAPU8,HEAPU32,HEAPF64 \
  -o "$OUT"
echo "wrote $OUT ($(wc -c <"$OUT" | tr -d ' ') bytes)"
