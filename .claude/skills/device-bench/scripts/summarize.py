"""Medians (and ranges) of benchmark runs, per measure, per device.

Each argument is DEVICE=FILE[,FILE...], where a file is one run's results:
the JSON array the app logs after "[learnkit-bench] " (Android, from logcat)
or the {"platform", "version", "sections"} object it writes to
Documents/learnkit-bench.json (iOS). Runs of one device must come from the
same build.

    python summarize.py "Pixel 7=p1.json,p2.json,p3.json" "iPhone 17=i1.json,i2.json,i3.json"

Prints one line per measure: median (min-max) per device, and the range of
"JS thread blocked at most" from the notes where there is one. Skipped
measures (ONNX Runtime on iOS) show as "-".
"""

import json
import re
import statistics
import sys

NUMBER = re.compile(r"[-+]?\d+(?:\.\d+)?(?:e[-+]?\d+)?", re.IGNORECASE)
STALL = re.compile(r"blocked at most ([\d.]+)")


def sections(path):
    with open(path) as f:
        data = json.load(f)
    return data["sections"] if isinstance(data, dict) else data


def measures(runs):
    """{(section title, measure name): (values, unit, stalls)} over the runs."""
    out = {}
    for run in runs:
        for section in run:
            for m in section["measures"]:
                key = (section["title"], m["name"])
                values, unit, stalls = out.setdefault(key, ([], "", []))
                if m["value"] == "skipped":
                    continue
                match = NUMBER.match(m["value"].replace(",", ""))
                if not match:
                    continue
                values.append(float(match.group()))
                unit = m["value"][match.end():].strip()
                out[key] = (values, unit, stalls)
                stalls.extend(float(s) for s in STALL.findall(m.get("note", "")))
    return out


def fmt(x):
    return f"{x:.3g}" if abs(x) < 1000 else f"{x:.0f}"


def describe(values, unit, stalls):
    if not values:
        return "-"
    text = f"{fmt(statistics.median(values))} {unit}".strip()
    if len(values) > 1 and min(values) != max(values):
        text += f" ({fmt(min(values))}-{fmt(max(values))})"
    if stalls:
        text += f", JS blocked {fmt(min(stalls))}-{fmt(max(stalls))} ms"
    return text


def main(argv):
    if not argv:
        print(__doc__)
        return 2
    devices = []
    for arg in argv:
        name, _, files = arg.partition("=")
        devices.append((name, measures([sections(p) for p in files.split(",")])))
    keys = []
    for _, table in devices:
        keys.extend(k for k in table if k not in keys)
    title = None
    for key in keys:
        if key[0] != title:
            title = key[0]
            print(f"\n## {title}")
        cells = [f"{name}: {describe(*table.get(key, ([], '', [])))}" for name, table in devices]
        print(f"  {key[1]} | " + " | ".join(cells))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
