"""cpp/Pow5Table.h is what scripts/generate_pow5_table.py writes."""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_pow5_table_is_generated():
    out = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "generate_pow5_table.py")],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    assert out == (ROOT / "cpp" / "Pow5Table.h").read_text(), "regenerate cpp/Pow5Table.h"
