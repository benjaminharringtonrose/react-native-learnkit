#!/usr/bin/env bash
# Runs a learnkit_test build over every test argument in N processes side by
# side (learnkit_test --shard), one per core by default. Prints each shard's
# result, and a failing shard's whole output; fails if any shard fails. CI
# runs the sanitizer builds this way.
#
#   scripts/test-cpp-sharded.sh build/asan [N]
set -u
cd "$(dirname "$0")/.."
bin="$1/learnkit_test"
n="${2:-$(nproc 2>/dev/null || sysctl -n hw.ncpu)}"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
pids=()
for ((i = 0; i < n; i++)); do
  "$bin" --shard "$i/$n" test/format test/fixtures test/library test/compat >"$tmp/$i.log" 2>&1 &
  pids+=($!)
done
status=0
for ((i = 0; i < n; i++)); do
  if wait "${pids[$i]}"; then
    echo "shard $i/$n: $(tail -n 1 "$tmp/$i.log")"
  else
    status=1
    echo "shard $i/$n failed:"
    cat "$tmp/$i.log"
  fi
done
exit $status
