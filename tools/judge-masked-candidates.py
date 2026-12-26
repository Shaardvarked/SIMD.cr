#!/usr/bin/env python3
"""Apply the gates of docs/MASKED-ACCESS-PLAN.md to runs of benchmark-masked-candidates.

    python3 tools/judge-masked-candidates.py DIRECTORY...

Each directory holds the runs of one machine, five or a multiple of five for
each kind of core. Give it the machines of one architecture. It prints the
medians, then for each call the worst ratio of every version and the rule.

The start of a side's name says what it is: `usual`, `existing`, `plain`, `neon`
or `avx2`, and `c ` for C of the same level. `avx512` and `c512 ` go together,
and so do `sve` and `csve `. A name that ends in `*` breaks the contract and is
only printed. One that ends in ` again` is a second copy, to show the noise.
"""
import collections
import os
import statistics
import sys

KINDS = ["10%", "50%", "90%", "runs", "all on", "all off"]
JUDGED = [(n, kind) for n in (64, 1000) for kind in KINDS[:-1]]
HIGHER = {"avx512": "c512 ", "sve": "csve "}

runs = collections.defaultdict(list)
for machine in sys.argv[1:]:
    for name in sorted(os.listdir(machine)):
        with open(os.path.join(machine, name)) as lines:
            next(lines)
            for line in lines:
                call, elements, count, kind, side, core, value = line.rstrip("\n").split("\t")
                if elements == "1024":
                    place = (os.path.basename(os.path.normpath(machine)), core)
                    runs[call, side, place, int(count), kind].append(float(value))
time = {key: statistics.median(values) for key, values in runs.items()}


def named(names, *starts):
    return [name for name in names if name.startswith(starts)]


def places(call, side=None):
    return sorted({key[2] for key in runs if key[0] == call and side in (None, key[1])})


def least(place):
    return 0.2 if place[1] == "any" else 0.8  # ns on a server, cycles on a Mac


def worst(call, side, others):
    """The largest ratio of `side` to the fastest of `others`, where, and how many are above 1.1."""
    found = []
    for place in places(call, side):
        for n, kind in JUDGED:
            rivals = [name for name in others if (call, name, place, n, kind) in time]
            if kind == "all on":
                rivals = named(rivals, "usual", "existing")
            mine = time[call, side, place, n, kind]
            fastest = min([mine] + [time[call, name, place, n, kind] for name in rivals])
            ratio = mine / fastest if mine - fastest > least(place) else 1.0
            found.append((ratio, f"{' '.join(place)} {n} {kind}"))
    ratio, where = max(found)
    return ratio, where, sum(one > 1.1 for one, _ in found)


def beats_usual(call, side):
    return all(
        time[call, side, place, n, "50%"] <= 0.8 * time[call, "usual", place, n, "50%"]
        for place in places(call, side)
        for n in (64, 1000)
    )


def check(call, sides):
    for place in places(call):
        here = [side for side in sides if place in places(call, side)]
        for start in ("usual", "plain", "c "):
            if not named([side for side in here if not side.endswith("*")], start):
                sys.exit(f"INCOMPLETE: no {start.strip()} version of {call} on {' '.join(place)}")
        for side in here:
            for n, kind in JUDGED:
                found = runs.get((call, side, place, n, kind), [])
                if not found or len(found) % 5 or not all(0 < one < float("inf") for one in found):
                    sys.exit(f"INCOMPLETE: {call}, {side}, {n}, {kind}, {' '.join(place)}: {len(found)} runs")


def judge(call, sides):
    sides = [side for side in sides if not side.endswith(("*", " again"))]
    base = [side for side in sides if not named([side], *HIGHER, *HIGHER.values())]
    for side in base:
        if places(call, side) != places(call):
            sys.exit(f"INCOMPLETE: {call}, {side} is missing on a machine")
    score = {side: worst(call, side, base) for side in base}
    good = [side for side in base if score[side][0] <= 1.1 and beats_usual(call, side)]
    for side in sorted(base, key=score.get):
        ratio, where, count = score[side]
        once = ", time that case again" if count == 1 else ""
        print(f"  {side:20} {ratio:5.2f}x at {where:26} above 1.10x in {count}{once}")
    chosen = None
    rules = (1, ["existing"], "write a recipe for"), (2, ["plain"], "use"), (3, ["neon", "avx2"], "build")
    for rule, starts, verdict in rules:
        if fits := named(good, *starts):
            chosen = min(fits, key=score.get)
            print(f"  rule {rule}: {verdict} {chosen}")
            break
    else:
        if any(beats_usual(call, side) for side in named(base, "existing", "plain", "neon", "avx2")):
            print("  rule 4: ask the owner")
        else:
            print("  rule 5: do not add, nothing beats the usual loop")
    for start, rival in HIGHER.items():
        for side in named(sides, start):
            if chosen is None:
                print(f"  {side}: no version was chosen to compare it with, ask the owner")
                continue
            if not named(sides, rival):
                sys.exit(f"INCOMPLETE: no {rival.strip()} version of {call}")
            long, short = (
                max(time[call, side, place, n, kind] / time[call, chosen, place, n, kind]
                    for place in places(call, side) for kind in KINDS[:4])
                for n in (1000, 64)
            )
            ratio, where, _ = worst(call, side, named(sides, rival))
            fits = long <= 0.9 and ratio <= 1.1
            print(f"  {side}: {'add' if fits else 'do not add'}. At most {long:.2f}x the time of {chosen} at 1,000 "
                  f"and {short:.2f}x at 64, {ratio:.2f}x C at {where}")


calls = [call for call in ("load", "store", "gather", "scatter") if places(call)]
if not calls:
    sys.exit("INCOMPLETE: no runs")
noise = []
for call in calls:
    sides = list(dict.fromkeys(key[1] for key in runs if key[0] == call))
    check(call, sides)
    for place in places(call):
        cases = [(n, kind) for n in (64, 1000) for kind in KINDS]
        print(f"\n{call}, {' '.join(place)}".ljust(25) + "".join(f"{n} {kind}".rjust(13) for n, kind in cases))
        for side in sides:
            if place not in places(call, side):
                continue
            print(side.ljust(24) + "".join(f"{time.get((call, side, place, *case), float('nan')):13,.1f}" for case in cases))
            if side.endswith(" again"):
                pairs = [(time[call, side, place, *case], time[call, side[:-6], place, *case]) for case in JUDGED]
                noise.append((max(max(pair) / min(pair) for pair in pairs) - 1, " ".join(place)))
    judge(call, sides)
print()
for most, place in noise:
    print(f"two copies of the same code differ by at most {most:.1%} on {place}")
