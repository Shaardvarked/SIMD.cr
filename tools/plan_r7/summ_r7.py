"""Summarize pinscan_r7.py output for several builds.

Usage: python3 -I summ_r7.py dir tag...
Per build and kind/tier: one letter per op (add, mul, sqrt, absbits):
z/y/x = widest vector register used, C = makes calls, - = scalar.
"""
import os
import re
import subprocess
import sys

d = sys.argv[1]
here = os.path.dirname(os.path.abspath(sys.argv[0]))
ops = ["add_f32", "mul_i32", "sqrt_f32", "absbits_f32"]
tiers = ["base", "sse41", "avx2", "avx512", "avx512w"]
print("build    " + " ".join(f"{k}/{t}".ljust(13) for t in tiers for k in ("ord", "prim")))
for tag in sys.argv[2:]:
    out = subprocess.run(["python3", "-I", f"{here}/pinscan_r7.py", f"{d}/{tag}.s", "_f32_", "_i32_"],
                         capture_output=True, text=True).stdout
    res = {}
    for line in out.splitlines():
        m = re.match(r"(\w+)\s+xmm=\s*(\d+) ymm=\s*(\d+) zmm=\s*(\d+) calls=(\d+)", line)
        if not m:
            continue
        name, x, y, z, c = m.group(1), *map(int, m.group(2, 3, 4, 5))
        res[name] = "C" if c else "z" if z else "y" if y else "x" if x else "-"
    cells = []
    for t in tiers:
        for k in ("ord", "prim"):
            cells.append("".join(res.get(f"{k}_{op}_{t}", "?") for op in ops).ljust(13))
    print(tag.ljust(8) + " " + " ".join(cells))
print("(letters per op: add_f32, mul_i32, sqrt_f32, absbits_f32; z/y/x widest vector register, C calls, - scalar)")
