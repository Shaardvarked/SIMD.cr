#!/usr/bin/env python3
"""Compare the library's masked calls with C in job logs of the Masked calls workflow.

    python3 tools/judge-masked-calls.py LOGS

LOGS holds one log file for each job. Jobs on the same CPU model are pooled. Values
are ns per call, medians of all runs. `call - kernel` is what the public call adds
to the kernel it runs. A case is over the limit if the call takes more than 1.1 times
as long as the fastest C on that CPU and more than 0.2 ns longer.
"""
import collections
import os
import re
import statistics
import sys

KERNELS = {
    "load": ["avx512", "avx2 maskmov", "sve", "neon flags", "plain blocks"],
    "store": ["avx512", "avx2 maskmov", "sve", "plain blocks"],
    "gather": ["avx2 cmov", "plain blocks"],
    "scatter": ["avx2 cmov", "neon flags", "plain blocks"],
}
LIMITED = [(n, kind) for n in (64, 1000) for kind in ("10%", "50%", "90%", "runs", "all on")]

runs, off, jobs = collections.defaultdict(list), collections.defaultdict(list), collections.Counter()
for name in sorted(os.listdir(sys.argv[1])):
    with open(os.path.join(sys.argv[1], name), encoding="utf-8-sig") as lines:
        text = [re.sub(r"^\S+Z ", "", line.rstrip("\n")) for line in lines]
    cpu = next((m[1].strip() for line in text if (m := re.match(r"CPU Model name: *(.*)", line))), None)
    found = 0
    for line in text:
        if (m := re.match(r"([TW])\d+ (\w+)\t(\d+)\t(-?\d+)\t([^\t]+)\t([^\t]+)\t\w+\t([\d.]+)$", line)) and cpu:
            place = runs if m[1] == "T" else off
            place[cpu, m[2], int(m[3]), int(m[4]), m[5], m[6]].append(float(m[7]))
            found += 1
    print(f"{name}: {cpu}, {found} timings")
    jobs[cpu] += bool(found)
time = {key: statistics.median(values) for key, values in runs.items()}
without = {key: statistics.median(values) for key, values in off.items()}

for cpu in [cpu for cpu in jobs if jobs[cpu]]:
    print(f"\n===== {cpu}, {jobs[cpu]} job(s)")
    apart = [max(a, b) / min(a, b) - 1 for key, a in time.items()
             if key[0] == cpu and key[5] == "library" and (b := time.get((*key[:5], "library again")))]
    print(f"two copies of the call differ by {statistics.median(apart):.1%} at the median, {max(apart):.1%} at most")
    for call, kernels in KERNELS.items():
        cases = [key[2:5] for key in time if key[0] == cpu and key[1] == call and key[5] == "library"]
        at = lambda side, case: time.get((cpu, call, *case, side))
        sides = {key[5] for key in time if key[0] == cpu and key[1] == call}
        rivals = [side for side in sides if side.startswith(("c ", "c512 ", "csve ")) and not side.endswith("*")]
        kernel = next(side for side in kernels if side in sides)
        fixed = [side for side in ("library avx2", "library sve", "library neon", "scalar library") if side in sides]
        print(f"\n{call:8} kernel: {kernel}")
        print("  lanes  mask      call       C   call/C   usual  call-kernel  " + "".join(f"{side:>15}" for side in fixed) + "   vpmaskmovd off")
        for elements, n, kind in sorted(cases, key=lambda case: (case[0], abs(case[1]), case[1] < 0, case[2])):
            case = elements, n, kind
            mine, best = at("library", case), min(at(side, case) for side in rivals)
            over = (n, kind) in LIMITED and elements == 1024 and mine > 1.1 * best and mine - best > 0.2
            lanes = "1-31" if n == -31 else str(n) + ("L" if elements != 1024 else "")
            changed = without.get((cpu, call, *case, "library avx2"))
            print(f"  {lanes:>5}  {kind:7}{mine:8.1f}{best:8.1f}{mine / best:8.2f}{at('usual', case):9.1f}{mine - at(kernel, case):+11.1f}    "
                  + "".join(f"{at(side, case):15.1f}" for side in fixed) + (f"{changed:15.1f}" if changed else "") + ("   OVER" if over else ""))
