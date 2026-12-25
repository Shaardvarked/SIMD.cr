"""Check the portable medians and search paths with Python 3.10+.

Run python3 -IB replay.py. No compiler, debugger or timer is launched.
"""
from collections import Counter, defaultdict
from csv import DictReader
from math import comb, isclose
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent


def records(name):
    with (ROOT / name).open(newline="") as stream:
        return list(DictReader(stream))


def middle_ranks(n):
    """Count bootstrap draws yielding each pair of central order statistics."""
    m = n // 2
    assert n == m * 2
    for i in range(n):
        for j in range(i, n):
            if i == j:
                # Fewer than m observations strictly on each side of rank i.
                weight = sum(
                    comb(n, a) * comb(n - a, b) * i**a * (n - i - 1)**b
                    for a in range(m) for b in range(m)
                )
            else:
                # Choose m draws ending at i and m draws starting at j.
                weight = comb(n, m) * ((i + 1)**m - i**m) * ((n - j)**m - (n - j - 1)**m)
            yield i, j, weight


def interval(ratios, ranks):
    values = sorted(ratios)
    total = len(values)**len(values)
    distribution = sorted(((values[i] + values[j]) / 2, mass) for i, j, mass in ranks)
    accumulated, low = 0, None
    for value, mass in distribution:
        accumulated += mass
        if accumulated * 40 >= total and low is None:
            low = value
        if accumulated * 40 >= 39 * total:
            return low, median(values), value
    raise AssertionError("incomplete bootstrap distribution")


def controls():
    def key(row):
        assert (row["n"], row["d"], row["loops"]) == ("16384", "3", "5000")
        return tuple(int(row[k]) for k in ("shift", "x", "y", "layout", "both"))

    expected = {(s, x, y, layout, caller) for s in (0, 44)
                for x, y in ((0, 0), (8, 8), (131, 133))
                for layout in range(3 if x == 131 else 2) for caller in (0, 1)}
    paired = defaultdict(dict)
    for row in records("medians.csv"):
        group = paired[key(row)]
        seed = int(row["seed"])
        assert seed not in group
        # The probe reports integer elapsed nanoseconds over 80,000 calls.
        ns = [float(row[k]) for k in ("base_ns", "copy_ns")]
        elapsed = tuple(round(v * 80000) for v in ns)
        assert all(v > 0 for v in elapsed)
        assert [d / 80000 for d in elapsed] == ns
        group[seed] = elapsed
    assert set(paired) == expected
    ranks = list(middle_ranks(48))
    assert sum(w for _, _, w in ranks) == 48**48
    held = []
    for row in records("pilot.csv"):
        k = key(row)
        expected.remove(k)
        pairs = paired[k]
        assert set(pairs) == set(range(66001, 66049))
        # Repeat the judge's per-call division before taking ratios. Ratios
        # of integer elapsed times can differ in the last bit of the result.
        result = interval([(c / 80000) / (b / 80000) for b, c in pairs.values()], ranks)
        elapsed_result = interval([c / b for b, c in pairs.values()], ranks)
        for value, elapsed_value, column in zip(
            result, elapsed_result, ("ctrl_low", "ctrl", "ctrl_high"), strict=True
        ):
            assert value == float(row[column])
            assert isclose(value, elapsed_value, rel_tol=1e-14)
        valid = result[0] >= 0.95 and result[2] <= 1.05
        assert valid == (elapsed_result[0] >= 0.95 and elapsed_result[2] <= 1.05)
        assert row["decision"] == ("pass" if valid else "noisy_control")
        assert row["stage"] == "pilot" and not row["test_ns"]
        if not valid:
            held.append(k)
            print("Outside the control band", k, result)
    assert not expected and held == [(0, 0, 0, 1, 0)]
    print("Pilot held after 27 of 28 controls passed")


def paths():
    expected = {f"a-BL-{caller}-{layout}" for caller in ("reverse", "conditional")
                for layout in ("fixed", "spread", "split")}
    expected.update(("c-BL-conditional-fixed", "a-SP-conditional-fixed"))
    expected.update(("hit", "second", "equal"))
    runs = {}
    common = {}
    for row in records("paths.csv"):
        case, mode = row["case"], row["build"]
        assert case in expected and (case, mode) not in runs
        caller = row["caller"]
        sequence = []
        label = None
        for token in row["unit"].split():
            if token in (caller, "wrapper", "neon"):
                label = token
                continue
            offset = int(token, 16)
            assert label and offset % 4 == 0
            sequence.append((label, offset))
        assert sequence[0] == (caller, 0)
        counts = Counter(f for f, _ in sequence)
        assert counts == {caller: int(row["caller_count"]), "wrapper": int(row["wrapper_count"]),
                          "neon": int(row["neon_count"])}
        assert len(sequence) == int(row["total"]) and int(row["checked_blocks"]) == 3
        assert sequence.count(("neon", 0x64 if mode == "R" else 0x58)) == int(row["windows"])
        assert int(row["windows"]) == (2 if case in ("equal", "second") else 1)
        if mode in "BL" and "-" in case:
            assert common.setdefault((mode, caller), sequence) == sequence
        runs[case, mode] = sequence
    for case in expected:
        a, b = case.split("-")[1] if "-" in case else "BR"
        old, new = runs[case, a], runs[case, b]
        if b == "P":
            assert old == new and old.count(("wrapper", 0x78)) == 1
        else:
            changed = "neon" if b == "R" else "wrapper"
            assert [k for k in old if k[0] != changed] == [k for k in new if k[0] != changed]
            delta = 3 if case == "equal" else (-3 if b == "R" else -20)
            assert len(new) - len(old) == delta
    assert len(runs) == 2 * len(expected)
    print("Checked", len(runs), "selected one-call paths")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Enable Python assertions")
    controls()
    paths()
