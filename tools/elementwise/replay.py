"""Recompute paired pilot summaries. Supply source roots to verify actual files too."""
import argparse
import csv
import gzip
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pilot import DRIVER, FIELDS, GRIDS, TARGET, analyze, control_ok, fingerprint, label, manifest


def read(path):
    rows = defaultdict(list)
    with gzip.open(path, "rt") as f:
        reader = csv.reader(f)
        if tuple(next(reader)) != FIELDS:
            raise ValueError(f"unexpected columns in {path}")
        for line in reader:
            row = tuple(x if k in (0, 3, 7, 13, 14) else int(x) for k, x in enumerate(line))
            if len(row) != len(FIELDS):
                raise ValueError(f"bad row {row}")
            rows[row[:4]].append(row)
    return rows


def validate(meta, cases, data, base=None, candidate=None):
    mode = meta["comparison"]
    if (mode not in ("identical", "injected", "candidate")
            or meta["injection"] != (mode == "injected")
            or meta["injection"] and cases != (TARGET,)):
        raise ValueError("invalid comparison mode")
    if (meta["A_sources"] == meta["B_sources"]) != (mode != "candidate"):
        raise ValueError("expected different inputs for candidate, identical inputs for control")
    for side, root in (("A", base), ("B", candidate)):
        files = meta[side + "_files"]
        # Archived pilots hash the original spelling. Never rewrite a hashed path.
        entries = files.keys() & {"src/SIMD.cr", "src/simd.cr"}
        if (len(entries) != 1 or any(not re.fullmatch("[0-9a-f]{64}", h) for h in files.values())
                or meta[side + "_sources"] != fingerprint(files)):
            raise ValueError(f"bad fingerprint for {side}")
        if root and files != manifest(root):
            raise ValueError(f"source mismatch for {side} at {root}")
    for name in DRIVER:
        key = f"tools/elementwise/{name}"
        if key not in meta["A_files"] or meta["A_files"][key] != meta["B_files"].get(key):
            raise ValueError(f"worker drift in {name}")
    if set(meta["routes"]) != {label(c) for c in cases}:
        raise ValueError("missing expected routes")
    for case in cases:
        pair = meta["routes"][label(case)]
        if (len(pair) != 2 or pair[0] != pair[1]
                or (case[1] < 4 or meta["mask"] == "all") and pair[0] != "scalar"):
            raise ValueError(f"impossible route for {case}")
        if any(list(row[-2:]) != pair for row in data.get(case, ())):
            raise ValueError(f"inconsistent route for {case}")


def replay(folder, base=None, candidate=None):
    meta = json.loads((folder / "results.json").read_text())
    raw = folder / "pairs.csv.gz"
    if hashlib.sha256(raw.read_bytes()).hexdigest() != meta["pairs_sha256"]:
        raise ValueError(f"changed pairs in {folder}")
    data = read(raw)
    cases = GRIDS[meta["grid"]]
    validate(meta, cases, data, base, candidate)
    report = analyze(cases, data, meta["blocks"], meta["injection"])
    if report != meta["cases"]:
        raise ValueError(f"could not reproduce results in {folder}")
    print(folder.name, Counter(v["result"] for v in report.values()), report.get(label(TARGET), {}))
    if (meta["comparison"] != "candidate" and TARGET in cases
            and not control_ok(report[label(TARGET)], meta["injection"])):
        raise ValueError(f"failed control in {folder}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folders", nargs="+", type=Path)
    p.add_argument("--base", type=Path)
    p.add_argument("--candidate", type=Path)
    args = p.parse_args()
    for folder in args.folders:
        replay(folder, args.base, args.candidate)
