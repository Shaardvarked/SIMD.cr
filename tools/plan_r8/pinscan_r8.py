"""Per function in an x86 asm file: vector-register use, and calls and
external tail calls (a `jmp` to a symbol rather than a local label).

Usage: python3 -I pinscan_r8.py file.s [name-substring ...]
Prints one line per matching function: xmm, ymm and zmm operand counts on
packed instructions, and the call targets.
"""
import re
import sys

path = sys.argv[1]
wanted = sys.argv[2:]
label = re.compile(r'^"?([^"\s]+(?:<[^>]*>)?[^"]*)"?:\s*$')
func = None
stats = {}
order = []
for line in open(path):
    m = re.match(r'^"([^"]+)":', line) or re.match(r'^([A-Za-z_*][^\s:]*):', line)
    if m and not line.startswith((".", "\t")) and not m.group(1).startswith(".L"):
        func = m.group(1)
        if func not in stats:
            stats[func] = {"xmm": 0, "ymm": 0, "zmm": 0, "calls": []}
            order.append(func)
        continue
    if func is None or not line.startswith("\t"):
        continue
    ins = line.strip()
    if not ins or ins.startswith("."):
        continue
    op = ins.split()[0]
    if op == "jmp" and " " in ins and not ins.split(None, 1)[1].startswith(".L"):
        stats[func]["calls"].append(ins.split(None, 1)[1])
        continue
    if op.startswith("call"):
        stats[func]["calls"].append(ins.split(None, 1)[1] if " " in ins else "")
        continue
    # packed or vector ops only: skip scalar ss/sd forms
    if re.search(r"(ss|sd)$", op) and not op.startswith(("vpsrl", "vpsll", "psll", "psrl")):
        continue
    for r in ("xmm", "ymm", "zmm"):
        stats[func][r] += len(re.findall(r"%" + r + r"\d+", ins))

for f in order:
    if wanted and not any(w in f for w in wanted):
        continue
    s = stats[f]
    short = re.sub(r"<.*", "", f.lstrip("*"))
    calls = sorted(set(re.sub(r"@PLT", "", c) for c in s["calls"]))
    calls = [re.sub(r"<.*", "", c.strip('"*')) for c in calls]
    print(f"{short:28s} xmm={s['xmm']:3d} ymm={s['ymm']:3d} zmm={s['zmm']:3d} calls={len(s['calls'])} {calls}")
