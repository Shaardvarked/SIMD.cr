#!/usr/bin/env python3
"""Sort job logs of the Masked candidates workflow into folders for judge-masked-candidates.py.

    python3 tools/sort-masked-logs.py LOGS OUT

LOGS holds one log file for each job. Each kind of CPU gets a folder in OUT: the
same model, features, vector length and gather_data_sampling state. Prints which
jobs went where, and says which logs have no timings.
"""
import collections
import os
import re
import sys

logs, out = sys.argv[1:]
kinds = collections.defaultdict(list)
for name in sorted(os.listdir(logs)):
    about, runs = {}, collections.defaultdict(list)
    with open(os.path.join(logs, name), encoding="utf-8-sig") as lines:
        for line in lines:
            line = re.sub(r"^\S+Z ", "", line.rstrip("\n"))
            if found := re.match(r"CPU (Model name|features|SVE vectors|gather_data_sampling): *(.*)", line):
                about[found[1]] = found[2].strip()
            elif found := re.match(r"T(\d+) (.*\t.*)", line):
                runs[int(found[1])].append(found[2])
    sizes = {len(lines) for lines in runs.values()}
    if len(runs) != 5 or len(sizes) != 1:
        print(f"{name}: NO COMPLETE TIMINGS, {len(runs)} runs of {sorted(sizes)} lines")
        continue
    kinds[tuple(sorted(about.items()))].append((name, runs))

models = collections.Counter()
for about, jobs in kinds.items():
    facts = dict(about)
    slug = re.sub(r"[^A-Za-z0-9]+", "-", facts.get("Model name", "unknown")).strip("-")
    models[slug] += 1
    folder = os.path.join(out, slug if models[slug] == 1 else f"{slug}-{models[slug]}")
    os.makedirs(folder)
    print(folder, *(f"  {key}: {value}" for key, value in about), sep="\n")
    for name, runs in jobs:
        print(f"  job: {name}")
        for number, lines in runs.items():
            with open(os.path.join(folder, f"{os.path.splitext(name)[0]}.{number}"), "w") as file:
                file.write("\n".join(lines) + "\n")
