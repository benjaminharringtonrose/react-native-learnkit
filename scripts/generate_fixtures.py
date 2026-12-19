#!/usr/bin/env python3
"""Writes the parity fixtures: one .lk.json per supported configuration.

Each fixture is a fitted scikit-learn model or pipeline exported with
learnkit-export, with a parity sample embedded: input rows and every output
sklearn gave for them. The C++ tests (`learnkit_test --fixtures <dir>`) and
`model.selfTest()` on the device check the runtime against those outputs.

    python scripts/generate_fixtures.py               # writes test/fixtures/
    python scripts/generate_fixtures.py --out DIR     # somewhere else

test/fixtures/ is committed, generated with the scikit-learn version named in
test/fixtures/README.md. CI also regenerates the fixtures with every
supported sklearn version and runs the C++ tests on them
(python/tests/test_fixtures.py). Don't hand-edit the files.

The cases are in scripts/fixturegen/, a module per family (trees.py,
neighbors.py, ...), each adding its own with add(...); data.py holds the
datasets and sample rows, writer.py fits, exports and writes them.
"""

import argparse
import sys
from pathlib import Path

# The package beside this file, also when a test loads this file by its path.
sys.path.insert(0, str(Path(__file__).resolve().parent))

from fixturegen import fixtures  # noqa: E402
from fixturegen.data import ROOT  # noqa: E402
from fixturegen.writer import generate  # noqa: E402

__all__ = ["fixtures", "generate", "main"]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=ROOT / "test" / "fixtures", help="output directory")
    args = parser.parse_args(argv)
    names = generate(args.out)
    print(f"wrote {len(names)} fixtures to {args.out}")


if __name__ == "__main__":
    sys.exit(main())
