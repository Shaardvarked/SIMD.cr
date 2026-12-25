"""Read the frozen December 22 study without running any benchmark binary.

python3 -IB replay.py [path/to/study]     # compare CSVs and print counts
python3 -IB replay.py path/to/study --emit NEW_DIR  # regenerate review tables
"""
import argparse
import csv
import hashlib
import io
import itertools
import math
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
STAGES = "entry combo split ordinary next0 next1 next2 next3 handover placement delayed".split()
HEADER = "n x y d rotate both loops sample ns".split()


def read_process(path, cases):
    groups = defaultdict(list)
    order = []
    with path.open() as stream:
        reader = csv.reader(stream)
        assert next(reader) == HEADER
        for row in reader:
            assert len(row) == 9
            key = tuple(map(int, row[:7]))
            value = float(row[8])
            assert int(row[7]) == len(groups[key]) and math.isfinite(value) and value > 0
            groups[key].append(value)
            order.append(key)
    assert set(groups) == set(cases) and order == [k for k in groups for _ in range(7)]
    return {k: median(v) for k, v in groups.items()}


def verify_inputs(root, name, binaries):
    # The portable bundle records the historical executable hashes but omits executables.
    for line in (root / (name + ".sha256")).read_text().splitlines():
        digest, filename = line.split()
        if filename.startswith("bin/"):
            assert binaries.setdefault(filename, digest) == digest
            if not (root / "bin").exists():
                continue
        assert hashlib.sha256((root / filename).read_bytes()).hexdigest() == digest, filename


def series_for(root, name, modes, cases, seed, rounds):
    data = defaultdict(list)
    for i in range(seed, seed + rounds):
        for mode in modes:
            group = read_process(root / name / f"{i}-{mode}.csv", cases)
            if mode == "base":
                reference = list(group)
            assert list(group) == reference
            for key, value in group.items():
                data[mode, key].append(value)
    return data


def ratios(left, right):
    return [a / b for a, b in zip(left, right, strict=True)]


def table(lines):
    out = io.StringIO()
    csv.writer(out, lineterminator="\n").writerows(lines)
    return out.getvalue().encode()


def replay(root):
    assert {file.stem for file in root.glob("*.run")} == set(STAGES)
    sys.path.insert(0, str(root))
    from independent import independent
    binaries, checks, paired = {}, [], []
    counts = Counter()
    unique = defaultdict(set)
    selector_cases = []
    paired.append("stage n x y d rotate pair loops numerator denominator lo median hi first32 last32 wins".split())
    for name in STAGES:
        verify_inputs(root, name, binaries)
        output = subprocess.check_output(
            [sys.executable, "-IB", "suite.py", "analyze", name], cwd=root
        )
        assert output == (root / (name + ".csv")).read_bytes(), name
        reader = csv.reader(io.StringIO(output.decode()))
        header = next(reader)
        if not checks:
            checks.append(["stage", *header])
        assert checks[0][1:] == header
        seed, rounds, *modes = (root / (name + ".run")).read_text().split()
        assert int(rounds) == 64 and modes[:2] == ["base", "copy"]
        cases = [tuple(map(int, s.split(","))) for s in (root / (name + ".cases")).read_text().splitlines()]
        assert all(key[5] == 0 for key in cases)
        if modes[2:] == ["natural", "line"]:
            selector_cases.extend(cases)
        data = series_for(root, name, modes, cases, int(seed), int(rounds))
        rows = list(reader)
        assert len(rows) == len(cases) * (len(modes) - 2)
        for row, (key, mode) in zip(rows, itertools.product(cases, modes[2:]), strict=True):
            assert tuple(map(int, row[:7])) == key and row[7] == mode
            t, b = data[mode, key], data["base", key]
            assert [f"{z:.7f}" for z in (median(b), median(t), median(ratios(t, b)),
                                         median(x - y for x, y in zip(t, b, strict=True)))] == [
                row[i] for i in (8, 9, 14, 17)]
            assert int(row[19]) == sum(x < y for x, y in zip(t, b, strict=True))
            checks.append([name, *row])
            counts[row[-1]] += 1
            if mode == "twin":
                unique[key[:6]].add(row[-1])
        # Post hoc comparisons use the same seed for both binaries in a round.
        # In delayed, put defer in the numerator to quantify the incremental change.
        for a, b in itertools.combinations(modes[2:], 2):
            if name == "delayed":
                a, b = b, a
            for key in cases:
                r = ratios(data[a, key], data[b, key])
                vals = (*independent(r), median(r[:32]), median(r[32:]))
                paired.append([name, *key, a, b, *(f"{v:.7f}" for v in vals), sum(x < 1 for x in r)])
        processes = int(rounds) * len(modes)
        samples = processes * len(cases) * 7
        counts.update(processes=processes, samples=samples, controls=len(cases))
        print(name, processes, "processes", samples, "samples", len(rows), "checks")
    assert (counts["processes"], counts["samples"], len(binaries)) == (3072, 412160, 18)
    assert len(unique) == 72 and sum(v <= {"protected", "gain"} for v in unique.values()) == 68
    # Compare the actual access choices on every timed selector case.
    assert len(selector_cases) == 22
    for _, x, y, *_ in selector_cases:
        natural_word = x % 8 == 0 and y % 8 == 0
        line_word = (x - 1) % 64 >= 7 and (y - 1) % 64 >= 7
        assert natural_word == line_word, (x, y)
    print("Both selectors chose the same width on all 22 cases")
    print(dict(counts))
    print(len(checks) - 1, "original checks and", len(paired) - 1, "exploratory comparisons")
    return {"checks.csv": table(checks), "contrasts.csv": table(paired)}


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Assertions must be enabled")
    sys.dont_write_bytecode = True
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", nargs="?", type=Path, default=HERE / "study")
    parser.add_argument("--emit", type=Path, help="write both tables in a new directory")
    args = parser.parse_args()
    tables = replay(args.study.resolve())
    if args.emit:
        args.emit.mkdir()
    for filename, content in tables.items():
        if args.emit:
            (args.emit / filename).write_bytes(content)
        else:
            assert (HERE / filename).read_bytes() == content, filename
            print(filename, "reproduced byte for byte")
