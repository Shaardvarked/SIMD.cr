"""Audit the portable 2% calibration with Python 3.10+ and no packages.

Run python3 -IB replay.py from any directory. No timing or build commands.
"""
import csv
import hashlib
from collections import defaultdict
from decimal import Decimal as D, getcontext
from itertools import product
from math import comb, prod
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
ROLES = ("UD", "UE", "VD", "VE")
MODES = ("X", "Y", "AB")
JOBS = ("E17", "H3", "H3r", "I3", "I3r", "S3", "S3r", "I3s")
PRIMARY = {"C": "E17", "D": "H3"}
ORDERS = ("ABBA", "BAAB")
getcontext().prec = 60


def verify_inputs():
    # A change outside a selected block need not move its median. Check every file.
    files = {"primary.csv", "placements.csv", "screen.csv", "comparisons.csv",
             "missed.csv", "limits.csv"}
    for line in (HERE / "SHA256SUMS").read_text().splitlines():
        expected, name = line.split("  ")
        assert name in files
        files.remove(name)
        if hashlib.sha256((HERE / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Calibration file changed: {name}")
    assert not files
    print("PASS all six input checksums")


def records(name):
    with (HERE / name).open(newline="") as f:
        yield from csv.DictReader(f)


def ranks(n=48):
    """Bootstrap mass at each pair of central order statistics, zero-based."""
    h = n // 2
    for i in range(n):
        for j in range(i, n):
            if i == j:
                mass = sum(
                    comb(n, a) * comb(n-a, b) * i**a * (n-i-1)**b
                    for a in range(h) for b in range(h)
                )
            else:
                mass = comb(n, h) * ((i+1)**h-i**h) * ((n-j)**h-(n-j-1)**h)
            yield i, j, mass


WEIGHTS = tuple(ranks())
TOTAL = 48**48


def interval(values):
    x = sorted(values)
    assert len(x) == 48
    mass, low = 0, None
    for v, w in sorted(((x[i]+x[j])/2, w) for i, j, w in WEIGHTS):
        mass += w
        if mass*40 >= TOTAL and low is None:
            low = v
        if mass*40 >= 39*TOTAL:
            return low, median(x), v
    raise ArithmeticError("incomplete distribution")


def samples(r, name, sequence):
    values = [int(r[f"{name}_{sequence}{i}"]) for i in range(1, 5)]
    assert min(values) > 0
    return list(map(D, values))


def contrast(r, name, order, method):
    # Cut each quartet into consecutive pairs. Always divide B by A.
    ratios = []
    for seq in ORDERS if order == "both" else (order,):
        x = samples(r, name, seq)
        for i in (0, 2):
            a, b = x[i:i+2]
            assert min(a, b) > 0
            ratios.append(b/a if seq[i] == "A" else a/b)
    if method == "mid" and order == "both":
        ratios = sorted(ratios)[1:3]
    result = prod(ratios).sqrt()
    return result if len(ratios) == 2 else result.sqrt()


def effects(r, order, method):
    null = contrast(r, "same", order, method)
    plus = contrast(r, "extra", order, method)
    if r["longer"] == "B":
        return null, plus, plus/null
    assert r["longer"] == "A"
    return null, 1/plus, null/plus


def signed_widths(rows):
    """Full interval widths of the equal-work difference, ps per visit."""
    means, centers = [], []
    for row in rows:
        differences = []
        for seq in ORDERS:
            a, b, c, d = samples(row, "same", seq)
            sign = 1 if seq[0] == "A" else -1
            differences.extend((sign*(b-a), sign*(c-d)))
        means.append(sum(differences)/4)
        centers.append(median(differences))
    for values in (means, centers):
        lo, _, hi = interval(values)
        yield (hi-lo)*1000/80000


def near(a, b):
    # Only the CSV display is rounded. Pass/fail always uses the unrounded values.
    assert abs(D(a)-D(b)) < D("5.01e-10"), (a, b)


def check_role(rows, ref, method):
    null, direct, adjusted = zip(*(effects(r, "both", method) for r in rows))
    lo, m, hi = interval(null)
    raw, corrected = interval(direct)[0], interval(adjusted)[0]
    for key, value in (("null_ratio_lo", lo), ("null_ratio_hi", hi),
                       ("raw_ratio_lo", raw), ("incremental_ratio_lo", corrected)):
        near(value, ref[method+"_"+key])
    p = D(".02")
    checks = [lo >= 1-p, hi <= 1+p, m >= 1-p/2, m <= 1+p/2,
              (1+p)*lo > 1, (1-p)*hi < 1, raw > 1, corrected > 1]
    groups = [zip(*(effects(r, o, method) for r in rows)) for o in ORDERS]
    for i in (0, 16, 32):
        groups.append((null[i:i+16], direct[i:i+16], adjusted[i:i+16]))
    for group in groups:
        n, a, b = map(median, group)
        checks.extend((n >= 1-p, n <= 1+p, a > 1, b > 1))
    assert len(checks) == 28 and all(checks) == bool(int(ref[method+"_pass"]))
    return [max(x, 1/x) for x in null], hi/lo


def check_both(rows, ref):
    assert len(rows) == 48
    assert len({r["longer"] for r in rows}) == 1
    (base, w1), (adj, w2) = (check_role(rows, ref, name) for name in ("all", "mid"))
    assert (w2 < w1) == bool(int(ref["narrower"]))
    limits = interval([x/y for x, y in zip(adj, base)])
    for key, v in zip(("gap_lo", "gap_ratio", "gap_hi"), limits):
        near(v, ref[key])
    assert (limits[2] < 1) == bool(int(ref["gap_smaller"]))


def check_primary(details, screen):
    groups = defaultdict(dict)
    for row in records("primary.csv"):
        caller, job, mode, role = (row[k] for k in ("caller", "job", "mode", "role"))
        assert PRIMARY[caller] == job and mode in MODES and role in ROLES
        seed = int(row["seed"])
        dest = groups[caller, mode, role]
        assert seed not in dest
        dest[seed] = row
    selected = {}
    for caller, job in PRIMARY.items():
        widths = []
        seeds = sorted(groups[caller, "AB", "UD"])
        assert [(s-72001)//6 for s in seeds] == list(range(48))
        assert len({r["longer"] for (c, _, _), g in groups.items() if c == caller for r in g.values()}) == 1
        for mode, role in product(MODES, ROLES):
            group = groups[caller, mode, role]
            assert sorted(group) == seeds
            ref = details[caller, "2", job, mode, role]
            rows = [group[s] for s in seeds]
            check_both(rows, ref)
            if mode == "AB":
                widths.append(tuple(signed_widths(rows)))
        selected[caller] = seeds
        assert fresh(caller, seeds, groups) == int(screen[caller, "2", job]["process_ok"])
        print(caller, job, "AB equal-work interval widths (ps per visit), all four then middle two",
              *(f"{min(col):.2f}–{max(col):.2f}" for col in zip(*widths)))
    assert len(groups) == 24
    assert all(abs(d-c) == 1 and (d-72001)//2 == (c-72001)//2
               for d,c in zip(selected["D"], selected["C"]))
    print("PASS 18,432 durations, 1,344 checks, 24 paired error intervals, 16 process intervals")
    return groups


def clock(row, label=None):
    return median(x for seq in ORDERS for arm, x in zip(seq, samples(row, "same", seq))
                  if label is None or arm == label)


def fresh(caller, seeds, groups):
    def agrees(numerator, denominator, mode, swap):
        def t(role, seed, label):
            return clock(groups[caller, mode, role][seed], label if swap else None)
        lo, _, hi = interval([t(numerator, s, "B")/t(denominator, s, "A") for s in seeds])
        return lo >= D(".95") and hi <= D("1.05")

    ok = 0
    for slot in "XY":
        for side in "UV":
            ok += agrees(side+"E", side+"D", slot, False)
        for build in "DE":
            a, b = ("VU" if slot == "X" else "UV")
            ok += agrees(a+build, b+build, "AB", True)
    return ok


def placements(groups):
    table = defaultdict(dict)
    for row in records("placements.csv"):
        c, role, seed = row["caller"], row["role"], int(row["seed"])
        assert c in PRIMARY and role in ROLES
        assert all(row[name] == "1" for name in ("same_I", "same_S", "same_Sr"))
        series = table[c, role]
        assert seed not in series
        series[seed] = {k: D(row[k]) for k in JOBS}
        assert min(series[seed].values()) > 0
        assert series[seed][PRIMARY[c]] == 2*clock(groups[c, "AB", role][seed])
    assert len(table) == 8
    print("2% schedule, AB equal-work time (ns per visit), range across four role medians")
    for c in "DC":
        for job in JOBS:
            # Stored counts are twice the median batch ns, so half ns remain exact.
            times = [median(r[job] for r in table[c, role].values())/(2*80000) for role in ROLES]
            print(c, job, f"{min(times):.3f}–{max(times):.3f}")
    print("2% schedule, AB equal-work time ratios and pointwise 95% intervals")
    for c, (x, y) in product("DC", (("I3r","I3s"), ("S3","H3"), ("S3r","H3r"))):
        labels = []
        for role in ROLES:
            series = table[c, role]
            assert series.keys() == groups[c, "AB", role].keys()
            lo, mid, hi = interval([r[x]/r[y] for r in series.values()])
            labels.append(f"{role} {mid:.3f} [{lo:.3f},{hi:.3f}]")
        print(c, x+"/"+y, *labels)


def screens():
    details, totals = {}, {}
    for r in records("comparisons.csv"):
        key = tuple(r[k] for k in ("caller", "extra_pct", "job", "mode", "role"))
        assert key not in details
        assert all(r[k] in ("0", "1") for k in ("all_pass", "mid_pass", "gap_smaller", "narrower"))
        for method in ("all", "mid"):
            lo, hi = (D(r[f"{method}_null_ratio_{s}"]) for s in ("lo", "hi"))
            assert 0 < lo <= hi
            assert min(D(r[method+"_"+s+"_ratio_lo"]) for s in ("raw","incremental")) > 0
        lower, center, upper = (D(r["gap_"+s]) for s in ("lo","ratio","hi"))
        assert 0 < lower <= center <= upper
        if upper != 1:
            assert (upper < 1) == bool(int(r["gap_smaller"]))
        # Keep an explicit bit for differences below the display precision.
        gap = D(r["all_null_ratio_hi"])/D(r["all_null_ratio_lo"]) - D(r["mid_null_ratio_hi"])/D(r["mid_null_ratio_lo"])
        if abs(gap) > D("0.00000001"):
            assert (gap > 0) == bool(int(r["narrower"]))
        details[key] = r
    for r in records("screen.csv"):
        k = (r["caller"], r["extra_pct"], r["job"])
        assert k not in totals and 0 <= int(r["process_ok"]) <= 8
        for mode in MODES:
            group = [details[k+(mode,role)] for role in ROLES]
            for method in ("all", "mid"):
                assert sum(int(v[method+"_pass"]) for v in group) == int(r[method+"_"+mode])
        both_files = [details[k+("AB",role)] for role in ROLES]
        assert sum(int(v["gap_smaller"]) for v in both_files) == int(r["smaller_gap_AB"])
        assert sum(int(v["narrower"]) for v in both_files) == int(r["tighter_AB"])
        totals[k] = r
    assert set(totals) == set(product("DC", "125", JOBS)) and len(details) == 576
    print("PASS screen counts from 576 role summaries across 48 caller, increment and input groups")
    return details, totals


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    verify_inputs()
    assert sum(w for _, _, w in WEIGHTS) == TOTAL
    placements(check_primary(*screens()))
