#!/usr/bin/env python3
"""Apply Gate 1 of docs/MASKED-ACCESS-PLAN.md to runs of benchmark-masked-candidates.

    python3 tools/judge-masked-candidates.py run.*

Prints the medians of all runs, then the rule each call ends in, first with
every side and then with only those that leave inactive `src` elements unread.
"""
import collections
import statistics
import sys

KINDS = ["10%", "50%", "90%", "runs", "all on", "all off"]
JUDGED = [(n, kind) for n in (64, 1000) for kind in KINDS[:-1]]

runs = collections.defaultdict(list)
for path in sys.argv[1:]:
    with open(path) as lines:
        next(lines)
        for line in lines:
            call, elements, count, kind, side, core, value = line.rstrip("\n").split("\t")
            runs[call, int(elements), int(count), kind, side, core].append(float(value))
cores = [core for core in ("fast", "slower", "any") if any(key[5] == core for key in runs)]
if cores not in (["fast", "slower"], ["any"]):
    sys.exit(f"INCOMPLETE: runs on {cores}, not on both kinds of core or on one server")
for call in ("load", "store", "gather", "scatter"):
    for side in {key[4] for key in runs if key[0] == call}:
        for core in cores:
            for n, kind in JUDGED:
                found = runs.get((call, 1024, n, kind, side, core), [])
                if len(found) != 5 or not all(0 < one < float("inf") for one in found):
                    sys.exit(f"INCOMPLETE: {call}, {side}, {n}, {kind}, {core}: {len(found)} runs, not 5")
    for group in ("neon", "plain", "c ", "existing", "usual"):
        if not any(key[0] == call and key[4].startswith(group) for key in runs):
            sys.exit(f"INCOMPLETE: no {group.strip()} version of {call}")
value = {key: statistics.median(values) for key, values in runs.items()}
least = 0.2 if cores == ["any"] else 0.8  # ns, or cycles on a Mac


def at(call, side, n, kind, core, elements=1024):
    return value.get((call, elements, n, kind, side, core), float("nan"))


def slower(call, a, b, all_on):
    """The judged cases in which `a` takes more than 10% longer than `b`."""
    found = []
    for core in cores:
        for n, kind in JUDGED:
            if kind == "all on" and not all_on:
                continue
            x, y = at(call, a, n, kind, core), at(call, b, n, kind, core)
            if x > 1.1 * y and x - y > least:
                found.append(f"{core} {n} {kind} {x / y:.2f}x")
    return found


def judge(call, sides):
    def best(prefix):
        group = [side for side in sides if side.startswith(prefix) and not side.endswith("again")]
        return min(group, key=lambda side: at(call, side, 1000, "50%", cores[0])) if group else None

    kernel, plain, c, existing = best("neon"), best("plain"), best("c "), best("existing")
    print(f"  best kernel: {kernel}; plain: {plain}; C: {c}; existing calls: {existing or 'none keeps the rule'}")

    def beats_usual(side):
        return all(at(call, side, n, "50%", core) <= 0.8 * at(call, "usual", n, "50%", core) for core in cores for n in (64, 1000))

    def failures(side, others):
        lost = [] if beats_usual(side) else ["does not beat the usual loop"]
        for other in others:
            if cases := slower(call, side, other, all_on=other == "usual"):
                lost.append(f"slower than {other}: {', '.join(cases)}")
        return lost

    if existing:
        if not (lost := slower(call, existing, kernel, all_on=True)):
            return "rule 1: write a recipe"
        print(f"  not rule 1: {existing} is slower than {kernel} in {len(lost)} of {len(JUDGED) * len(cores)} cases")
    if not (lost := failures(plain, [kernel, c, "usual"])):
        return "rule 2: use plain Crystal"
    print(f"  not rule 2: {plain} {lost[0][:110]}")
    if not (lost := failures(kernel, [c, plain, "usual"])):
        return f"rule 3: build {kernel}"
    return "rule 4: do not add. " + "; ".join(lost)


for call in ("load", "store", "gather", "scatter"):
    sides = list(dict.fromkeys(key[4] for key in value if key[0] == call))
    for core in cores:
        print(f"\n{call}, {core} cores".ljust(25) + "".join(f"{n} {kind}".rjust(13) for n in (64, 1000) for kind in KINDS))
        for side in sides:
            print(side.ljust(24) + "".join(f"{at(call, side, n, kind, core):13,.1f}" for n in (64, 1000) for kind in KINDS))
    print("with every side")
    print(" ", judge(call, sides))
    print("with only the sides that keep the read rule")
    print(" ", judge(call, [side for side in sides if not side.endswith("*")]))

again = [(at("load", "neon offset", n, kind, core), at("load", "neon offset again", n, kind, core)) for core in cores for n, kind in JUDGED]
print(f"\ntwo copies of the same code differ by at most {max(max(pair) / min(pair) for pair in again) - 1:.1%}")
