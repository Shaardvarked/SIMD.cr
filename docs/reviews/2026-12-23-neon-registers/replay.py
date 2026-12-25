"""Recompute the paired intervals and sampled rates with Python 3.10 or later."""
from collections import Counter, defaultdict
from csv import DictReader
from functools import cache
from math import comb, isfinite
from pathlib import Path
from statistics import median
import sys

HERE = Path(__file__).resolve().parent


def read(name):
    with (HERE / name).open(newline="") as f:
        return list(DictReader(f))


@cache
def middle_weights(n):
    """Count resamples with each ordered pair of middle ranks, using integer arithmetic."""
    m = n // 2
    assert n == 2 * m
    weights = []
    for i in range(n):
        for j in range(i, n):
            if i == j:
                count = sum(comb(n, k) * comb(n-k, l) * i**k * (n-i-1)**l
                            for k in range(m) for l in range(m))
            else:
                count = comb(n, m) * ((i+1)**m - i**m) * ((n-j)**m - (n-j-1)**m)
            weights.append((i, j, count))
    assert sum(w for _, _, w in weights) == n**n
    return weights


def interval(xs):
    a = sorted(xs)
    n = len(a)
    mass = 0
    low = None
    for v, w in sorted(((a[i]+a[j])/2, w) for i, j, w in middle_weights(n)):
        mass += w
        if low is None and mass * 40 >= n**n:
            low = v
        if mass * 40 >= 39 * n**n:
            return low, median(a), v
    raise AssertionError("missing probability mass")


def inside(x):
    return x[0] >= .95 and x[2] <= 1.05


def compare(group, rounds, tests, display=True):
    """The pairing unit is a slot or an image inside one round, or one whole-process pair."""
    assert len(rounds) in (24, 32, 48, 56)
    for name, units in rounds.items():
        assert len(units) in (1, 6), name

    def series(fn):
        return [median(fn(values) for values in units.values()) for units in rounds.values()]

    def ratio(unit, expr):
        x, y = expr.split("/")
        return unit[x][1] / unit[y][1]

    programs = next(iter(next(iter(rounds.values())).values())).keys()
    marginal = []
    for program in sorted(programs):
        low, _, high = interval(series(lambda v: v[program][0]))
        assert .98 <= low <= high <= 1.02, (group, program, "instruction interval", low, high)
        if display:
            cycles = median(series(lambda v: v[program][1]))
            marginal.append(f"{program}={cycles:.2f}")
    if display:
        print(group, "cycles", *marginal)
    judgments = {}
    for label, controls in tests:
        if ":" in label:
            first, second = label.split(":")
            xs = series(lambda v: ratio(v, first)/ratio(v, second))
        else:
            xs = series(lambda v: ratio(v, label))
        lo, mid, hi = interval(xs)
        if not all(judgments[c] == "inside" for c in controls):
            verdict = "hold"
        elif inside((lo, mid, hi)):
            verdict = "inside"
        elif hi < .95:
            verdict = "below"
        elif lo > 1.05:
            verdict = "above"
        else:
            verdict = "unresolved"
        judgments[label] = verdict
        if display:
            print(group, label, f"{mid:.5f} [{lo:.5f}, {hi:.5f}]", verdict)
    return judgments


def put_counts(unit, key, row, calls, model):
    instructions, cycles = int(row["instructions"]), int(row["cycles"])
    assert key not in unit and min(instructions, cycles) > 0, (key, row["round"])
    unit[key] = instructions / (calls * model), cycles / calls


def instruction_model(mode, conditional=True):
    # Caller, wrapper and NEON path, plus 15.5 instructions in the surrounding loop.
    if mode in "BC":
        return 146.5 if conditional else 84.5
    assert mode in "LT"
    return 126.5 if conditional else 64.5


def wrapper_tests(layouts):
    tests, controls = [], {}
    for layout in layouts:
        controls[layout] = [f"{layout}C/{layout}B", f"{layout}T/{layout}L"]
        tests.extend((label, []) for label in controls[layout])
        tests.append((f"{layout}L/{layout}B", controls[layout]))
    return tests, controls


def calls():
    params = {"save": (73001, 24, "SCPRZJKATFGH"), "base": (75001, 24, "SFLB"),
              "caller": (79001, 32, "ODXY")}
    data = defaultdict(lambda: defaultdict(dict))
    for r in read("calls.csv"):
        test, pos, key = r["test"], r["program"][0], r["program"][1:]
        predicted = instruction_model(key[-1]) if test == "caller" else 136.5
        put_counts(data[test, pos][int(r["round"])], key, r, 16_000_000, predicted)
    assert set(data) == {(k, p) for k in params for p in "ac"}
    for (test, pos), rows in data.items():
        start, n, groups = params[test]
        assert set(rows) == set(range(start, start+n))
        if test == "save":
            keys = set(groups)
            tests = [("C/S", []), ("T/A", [])]
            redirects = ("P/S", "R/S", "Z/S", "J/S", "K/S", "R/P", "Z/P", "J/P", "K/P", "J/K")
            tests += [(t, ["C/S"]) for t in redirects]
            tests += [(t, ["T/A"]) for t in ("F/H", "G/A", "F/A", "G/H", "H/A")]
        else:
            caller = test == "caller"
            keys = {g+m for g in groups for m in ("BCLT" if caller else "SCP")}
            if caller:
                tests, checks = wrapper_tests(groups)
            else:
                checks = {g: [f"{g}C/{g}S"] for g in groups}
                tests = [(checks[g][0], []) for g in groups]
                tests += [(f"{g}P/{g}S", checks[g]) for g in groups]
            for g, h in (["DO", "XD", "YD", "YX"] if caller else ["FS", "LS", "BS"]):
                both = checks[g] + checks[h]
                tests.extend((f"{g}{m}/{h}{m}", both) for m in ("BL" if caller else "SP"))
                if caller:
                    tests.append((f"{g}L/{g}B:{h}L/{h}B", both))
                else:
                    tests.append((f"{g}P/{g}S:{h}P/{h}S", both))
        assert all(set(v) == keys for v in rows.values())
        compare(test+"-"+pos, {k: {0: v} for k, v in rows.items()}, tests)
        if test == "save":
            diff = median(v["F"][1] - v["H"][1] for v in rows.values())
            print(test, pos, "F minus H", f"{diff:.5f}", "cycles")


def nested(path):
    rows = read(path)
    names = ("NS", "NC", "NP", "DS", "DC", "DP")
    assert len(rows) == 3456
    for row in rows:
        image, slot = int(row["image"]), int(row["slot"])
        assert image in range(6) and slot in range(6)
        assert row["program"] == names[(image + slot) % 6], "inconsistent slot assignment"
        for k in ("instructions", "cycles"):
            value = float(row[k])
            assert value > 0 and isfinite(value), k
    for test, start in (("inner", 77001), ("outer", 80001)):
        by_slot = Counter()
        for case in "EV":
            for view in ("slot", "image"):
                paired = defaultdict(lambda: defaultdict(dict))
                for r in rows:
                    if r["values"] != case or r["test"] != test:
                        continue
                    unit = paired[int(r["round"])][int(r[view])]
                    assert r["program"] not in unit
                    unit[r["program"]] = float(r["instructions"])/39, float(r["cycles"])
                assert set(paired) == set(range(start, start+24))
                for units in paired.values():
                    assert set(units) == set(range(6))
                    assert all(set(u) == set(names) for u in units.values())
                controls = ["NC/NS", "DC/DS"]
                tests = [(c, []) for c in controls]
                tests.extend([("NP/NS", controls[:1]), ("DP/DS", controls[1:])])
                tests += [(t, controls) for t in ("DS/NS", "DP/NP", "DP/DS:NP/NS")]
                if test == "outer":
                    tests += [(t, controls) for t in ("DP/NS", "DS/NP")]
                group = f"{test}-{case}-{view}"
                compare(group, paired, tests)
                if view == "slot":
                    for index in range(6):
                        one = {seed: {index: slots[index]} for seed, slots in paired.items()}
                        subset = compare(f"{group}-{index}", one, tests, display=False)
                        for label in controls:
                            by_slot["duplicate", subset[label]] += 1
                        for label in ("DP/NS", "DS/NP") if test == "outer" else ("DP/DS:NP/NS",):
                            by_slot[label, subset[label]] += 1
        for (label, decision), count in sorted(by_slot.items()):
            print(test, "individual slots", label, decision, count)


def layouts():
    data = defaultdict(lambda: defaultdict(dict))
    jobs = ("H", "W", "C0", "C1", "C2", "F0", "F1", "F2")
    for r in read("layouts.csv"):
        pos, mode = r["program"]
        counts = data[pos][int(r["round"])]
        key = r["layout"] + mode
        put_counts(counts, key, r, 480_000, instruction_model(mode))
    assert set(data) == {"a", "c"}
    for pos, rounds in data.items():
        assert set(rounds) == set(range(81001, 81049))
        assert all(set(v) == {j+m for j in jobs for m in "BCLT"} for v in rounds.values())
        tests, controls = wrapper_tests(jobs)
        for pair in ("C0/H", "C2/C0", "F0/C0", "C1/C0", "F1/F0", "F2/C2", "F2/F0", "F1/C1", "F2/W"):
            x, y = pair.split("/")
            both = controls[x] + controls[y]
            tests.extend((f"{x}{m}/{y}{m}", both) for m in "BL")
            tests.append((f"{x}L/{x}B:{y}L/{y}B", both))
        compare("layout-" + pos, {k: {0: v} for k, v in rounds.items()}, tests)


def offsets():
    data = defaultdict(lambda: defaultdict(dict))
    for r in read("offsets.csv"):
        pos, layout, mode = r["program"]
        key = layout + mode
        caller = int(r["caller"])
        unit = data[pos, caller][int(r["round"])]
        put_counts(unit, key, r, 480_000, instruction_model(mode, caller))
    assert set(data) == {(p, c) for p in "ac" for c in (0, 1)}
    groups = "1248XAZ"
    keys = {k+m for k in groups for m in "BCLT"}
    for (position, caller), rounds in data.items():
        assert set(rounds) == set(range(83001, 83057))
        assert all(set(values) == keys for values in rounds.values())
        tests, checks = wrapper_tests(groups)
        for group in groups[1:]:
            both = checks[group] + checks["1"]
            tests.extend((f"{group}{m}/1{m}", both) for m in "BL")
        title = "conditional" if caller else "reverse"
        compare(f"{title}-{position}", {k: {0: v} for k, v in rounds.items()}, tests)


def pages():
    paths = {"p00": "136/136", "p01": "8/136", "p02": "8/8", "fix": "shared", "spr": "spread"}
    rows = read("pages.csv")
    expected = {(k, m, s) for k in paths for m in ("B" if k.startswith("p") else "BL")
                for s in ("stack", "leaf", "main")}
    for row in rows:
        layout, mode, sel = row["layout"], row["program"], row["selection"]
        expected.remove((layout, mode, sel))
        modeled = instruction_model(mode, not layout.startswith("p"))
        n = int(row["instructions"])
        total = int(row["expected_instructions"])
        main = int(row["main_instructions"])
        assert main / total == float(row["coverage"]) and 0 < n <= main
        assert min(int(row["cross_page"]), int(row["l1_load_misses"])) >= 0
        if sel == "stack" or layout == "fix":
            assert int(row["rows"]) >= 100
            print(paths[layout], mode, sel, "cross-page", f'{int(row["cross_page"]) * modeled / n:.8f}',
                  "L1 misses", f'{int(row["l1_load_misses"]) * modeled / n:.6f}',
                  "main", f"{main/total:.2%}", "selected", f"{n/total:.2%}")
    assert not expected


def rates():
    groups = defaultdict(dict)
    coverage = {}
    splits = defaultdict(dict)
    flags = {}
    totals = ("rows", "instructions", "other", "recovery", "branch", "ordering", "from_store", "cycles")
    for row in read("events.csv"):
        key = tuple(row[k] for k in ("period_us", "position", "test", "layout", "selection", "core"))
        us, pos, test, layout, view, core = key
        mode = row["program"]
        assert mode not in groups[key] and int(row["rows"]) >= 100
        assert int(row["instructions"]) > 0 and all(int(row[k]) >= 0 for k in totals)
        assert row["warning"] in ("0", "1")
        recording = (us, pos, test, layout, mode)
        value = float(row["coverage"])
        assert isfinite(value) and 0 < value == coverage.setdefault(recording, value)
        assert flags.setdefault(recording, row["warning"]) == row["warning"]
        if (us, layout, view) == ("100", "shared", "same"):
            splits[pos, mode][core] = {k: int(row[k]) for k in totals}
        model = 136.5 if test == "pairing" else instruction_model(mode)
        groups[key][mode] = [int(row[k])*model/int(row["instructions"]) for k in ("other", "recovery")]
    assert len(coverage) == 36 and len(splits) == 6
    for key, classes in sorted(splits.items()):
        assert set(classes) == {"P", "S", "all"}
        for f in totals:
            assert classes["P"][f] + classes["S"][f] == classes["all"][f]
        share = classes["S"]["instructions"] / classes["all"]["instructions"]
        print("100 us shared", *key, "S Core fraction of selected instructions", f"{share:.2%}")
    for period in ("100", "1000"):
        values = [v for k, v in coverage.items() if k[0] == period]
        assert len(values) == 18
        print(period, "us coverage", median(values), "passing", sum(.95 <= x <= 1.05 for x in values))
    for job, status in sorted(flags.items()):
        if status == "1":
            print("Recorder warning", *job)
    expected = set()
    for us in ("100", "1000"):
        for pos in "ac":
            for test, layout in (("driver", "shared"), ("driver", "spread"), ("pairing", "spread")):
                for selection in ("main", "stack", "same"):
                    expected.add((us, pos, test, layout, selection, "all"))
            for core in "PS":
                expected.add(("100", pos, "driver", "shared", "same", core))
    assert set(groups) == expected
    for key, group in sorted(groups.items()):
        names = "SCP" if key[2] == "pairing" else "BCL"
        assert set(group) == set(names)
        ref, copy, test = (group[k] for k in names)
        rising = [z - x > abs(y - x) for x, y, z in zip(ref, copy, test, strict=True)]
        print(*key, names, "other", *(round(v[0], 6) for v in (ref, copy, test)),
              "recovery", *(round(v[1], 4) for v in (ref, copy, test)),
              "both increases exceed copy gaps", all(rising))


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Enable Python assertions")
    if len(sys.argv) == 2:
        nested(Path(sys.argv[1]).resolve())
    elif len(sys.argv) == 1:
        calls()
        nested("nested.csv")
        layouts()
        offsets()
        pages()
        rates()
    else:
        raise SystemExit("Use python3 -IB replay.py [NEW_DIRECTORY/nested.csv]")
