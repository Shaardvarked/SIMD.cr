"""Retrospective check of all ten missed adjusted-work tests at 2% extra work.

Run python3 -IB resolution.py. The original judgments never change. This asks
how much *favorable* timestamp error could suffice for one comparison at a time.
"""
import sys
from collections import defaultdict
from decimal import Decimal as D
from fractions import Fraction
from itertools import chain
from pathlib import Path
from statistics import median

sys.path.insert(0, str(Path(__file__).resolve().parent))
from replay import ORDERS, PRIMARY, TOTAL, WEIGHTS, check_both, interval, records, verify_inputs


def pairs(row, name, order):
    # Return (longer label, shorter label), using the extra-work assignment
    # for equal work as well. Each quartet contributes two pairs.
    for seq in ORDERS if order == "combined" else [order]:
        for i in (1, 3):
            first, second = (int(row[f"{name}_{seq}{j}"]) for j in (i, i+1))
            yield (first, second) if seq[i-1] == row["longer"] else (second, first)


def squared(batch, change):
    values = []
    for longer, shorter in batch:
        assert min(longer, shorter) > abs(change)
        values.append(Fraction(longer+change, shorter-change))
    assert len(values) in (2, 4)
    a, b = sorted(values) if len(values) == 2 else sorted(values)[1:3]
    return a*b


def increased(x, y):
    # (sqrt(x) + sqrt(y))/2 > 1, exact at the decision boundary.
    d = 4 - x - y
    return d < 0 or 4*x*y > d*d


def above(values, lower):
    ordered = sorted(values)
    if lower:
        # A lower 2.5th percentile above one requires less than 2.5% mass
        # at or below one. Maintain exact integer masses for all pairs.
        assert len(values) == 48
        at_most = sum(w for i, j, w in WEIGHTS if not increased(ordered[i], ordered[j]))
        return at_most * 40 < TOTAL
    n = len(values)//2
    return increased(ordered[n-1], ordered[n])


def root(x):
    return (D(x.numerator) / x.denominator).sqrt()


def analyze(rows, order, window, criterion):
    assert order in ("combined", *ORDERS) and len(rows) == 48
    if window != "full":
        assert window in ("block1", "block2", "block3") and order == "combined"
        pos = (int(window[-1])-1)*16
        rows = rows[pos:pos+16]
    lower = criterion == "work"
    assert lower == (window == "full" and order == "combined")
    inputs = [(tuple(pairs(r,"extra",order)), tuple(pairs(r,"same",order))) for r in rows]

    def adjust(margin):
        return [squared(extra,margin)/squared(same,-margin) for extra,same in inputs]

    def score(values):
        effects = [root(x) for x in values]
        value = interval(effects)[0] if lower else median(effects)
        assert (value > 1) == above(values, lower)
        return value

    center = score(adjust(0))
    assert center <= 1
    low, high = 0, 1
    while not above(adjust(high),lower):
        low, high = high, high*2
    while high-low > 1:
        mid = (low+high)//2
        if above(adjust(mid),lower):
            high = mid
        else:
            low = mid
    checks = [score(adjust(i)) for i in (-84,-42,0,42,84)]
    assert checks == sorted(checks)
    assert all((v > 1) == (i >= high) for i,v in zip((-84,-42,0,42,84),checks))
    return center, checks, high


def main():
    table = defaultdict(dict)
    for row in chain(records("primary.csv"), records("missed.csv")):
        key = (row["caller"],row["job"],row["mode"],row["role"])
        seed = int(row["seed"])
        assert seed not in table[key] and row["longer"] in ("A", "B")
        table[key][seed] = row
    assert len(table) == 32 and all(len(g) == 48 for g in table.values())
    misses = {(r["caller"],r["job"],r["mode"],r["role"]): r for r in records("comparisons.csv")
              if r["extra_pct"] == "2" and r["mid_pass"] == "0"}
    assert len(misses) == 9
    for k, ref in misses.items():
        main_group = table[k[0], PRIMARY[k[0]], k[2], k[3]]
        assert table[k].keys() == main_group.keys()
        check_both([r for _, r in sorted(table[k].items())], ref)
    print("PASS 48-round checks for all nine affected combinations")
    seen = set()
    thresholds = []
    print("caller job file role order window check | observed | best +42 ns | best +84 ns | minimum ns")
    for r in records("limits.csv"):
        key = tuple(r[k] for k in ("caller", "job", "mode", "role"))
        series = [row for _,row in sorted(table[key].items())]
        field = tuple(r[k] for k in ("order","window","criterion"))
        assert field[2] in ("work", "stable_work")
        assert (key,field) not in seen and key in misses
        seen.add((key,field))
        center, checks, first = analyze(series, *field)
        assert abs(center-D(r["observed"])) < D("1e-22")
        print(*key,*field,"|", *(f"{v:.8f}" for v in checks[2:]),"|",first)
        thresholds.append(first)
    assert len(seen) == 10 and {k for k, _ in seen} == set(misses)
    for n in (42, 84):
        print(f"At ±{n} ns per duration, {sum(b>n for b in thresholds)}/10 misses remain even with favorable signs.")
    first = [r for _,r in sorted(table["C","E17","Y","UD"].items())[:16]]
    extra = [squared(pairs(r,"extra","combined"),0) for r in first]
    same = [squared(pairs(r,"same","combined"),0) for r in first]
    print("First 16 rounds, conditional E17 on Y, UD",
          sum(x>1 for x in extra),"positive direct,",sum(x>y for x,y in zip(extra,same)),"after adjustment")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    verify_inputs()
    main()
