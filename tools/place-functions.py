#!/usr/bin/env python3
"""Only on this bench branch. Makes every function in LLVM's assembly start at one place in its cache line.

  tools/place-functions.py SOURCE.s TARGET.s OFFSET    offset in bytes, 0 to 63

Versions are only comparable when the same function starts at the same place in both: identical
code was up to 43% slower at another one. `nop`s in front do not reach a function that follows
an alignment inside a kernel.
"""
import re, sys

source, target, offset = sys.argv[1], sys.argv[2], int(sys.argv[3])
lines = open(source).read().split("\n")
placed = 0
for i, line in enumerate(lines):
    if not re.match(r"\t\.type\t.*,@function$", line):
        continue
    # LLVM writes .globl, .p2align and .type before a function, in either order.
    for j in range(max(i - 3, 0), i + 4):
        if re.match(r"\t\.p2align\t4(, 0x90)?$", lines[j]):
            lines[j] = "\t.p2align\t6, 0x90" + (f"\n\t.skip\t{offset}, 0x90" if offset else "")
            placed += 1
            break
open(target, "w").write("\n".join(lines))
print(f"{placed} functions start at {offset}")
