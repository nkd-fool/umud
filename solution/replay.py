"""Rebuild the final submission from the stage-78 geometry cache."""
import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

from inner_border import change_image

COLUMNS = ["image_id", "pa_deg", "fl_mm", "mt_mm"]


def final_fl(trace, raw, baseline):
    if not __debug__:
        raise RuntimeError("Geometry verification needs Python assertions enabled")
    result = change_image(trace, raw)
    old, new = result["baseline"], result["candidate"]
    if old["final"] != float(baseline):
        raise ValueError(f"{trace['image_id']}: baseline FL differs from replay")
    value = new["raw"]
    clipped = float(np.clip(value, 30, 200))
    if new["fallback"] or not math.isfinite(value) or not 10 < value < 300:
        raise ValueError(f"{trace['image_id']}: no valid inner-border measurement")
    if clipped != value and not old["clipped"]:
        raise ValueError(f"{trace['image_id']}: newly clipped FL")
    return float(np.round(clipped, 3))


def write_csv(rows, output):
    with output.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def replay(cache, baseline_csv, output):
    with baseline_csv.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != COLUMNS:
            raise ValueError("Unexpected baseline CSV header")
        rows = list(reader)
    raw = json.loads((cache / "RAW.json").read_bytes())
    ids = [row["image_id"] for row in rows]
    if not ids or len(set(ids)) != len(ids) or [r["image_id"] for r in raw] != ids:
        raise ValueError("Baseline and raw IDs must match in order and be unique")
    for index, (row, measurements) in enumerate(zip(rows, raw)):
        trace = json.loads((cache / f"{index:04d}_geometry.json").read_bytes())
        if trace["image_id"] != row["image_id"]:
            raise ValueError(f"Geometry ID mismatch at row {index}")
        row["fl_mm"] = final_fl(trace, measurements["fl_mm"], row["fl_mm"])
    write_csv(rows, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cache", "baseline_csv", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    replay(args.cache, args.baseline_csv, args.output)
