"""Compares the output of tools/generated-matches.cr for several trees.

    python3 -I tools/compare-generated-matches.py FIRST=files... SECOND=files...

Each cell is a time in ns for the first tree and the ratio of every other tree
to it, from the median over the runs of the mean of the four places.
"""
import collections, statistics, sys

data = collections.OrderedDict()
names = []
for argument in sys.argv[1:]:
    name, files = argument.split("=")
    names.append(name)
    for path in files.split(","):
        for line in open(path):
            part = line.split()
            if len(part) == 8:
                data.setdefault(tuple(part[:4]), {}).setdefault(name, []).append(statistics.mean(map(float, part[4:])))
groups = collections.OrderedDict()
for key, runs in data.items():
    groups.setdefault(key[:3], []).append((key[3], [statistics.median(runs[n]) for n in names if n in runs]))
for key, cells in groups.items():
    print("CMP", *key)
    for label, times in cells:
        print("CMP   ", label.ljust(20), f"{times[0]:10.2f}", *(f"{t:10.2f} {t / times[0]:6.3f}" for t in times[1:]))
