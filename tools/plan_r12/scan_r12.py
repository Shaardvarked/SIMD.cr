"""Per function in an x86-64 or AArch64 asm file: vector instructions,
masked vector memory operations, and calls (including a `jmp`/`b` to
another function, a tail call).

r12 fixes two things in scan_r10.py: operands are split on any whitespace
(LLVM separates them with a tab, and r10 looked for a space, so it missed
a tail `jmp` to a symbol with no space in its name), and Darwin's local
labels (`L...`, `ltmp...`) don't start a new function.

Usage: python3 -I scan_r10.py file.s [name-substring ...]
"""
import re
import sys

path = sys.argv[1]
wanted = sys.argv[2:]
stats = {}
order = []
func = None
for line in open(path):
    m = re.match(r'^"([^"]+)":', line) or re.match(r'^([A-Za-z_*][^\s:]*):', line)
    if m and not m.group(1).startswith((".L", "L", "l_", "ltmp")):
        func = m.group(1)
        if func not in stats:
            stats[func] = {"vec": 0, "masked": 0, "insns": 0, "calls": []}
            order.append(func)
        continue
    if func is None or not line.startswith("\t"):
        continue
    ins = line.strip()
    if not ins or ins.startswith(".") or ins.startswith("//") or ins.startswith("#"):
        continue
    s = stats[func]
    s["insns"] += 1
    op = ins.split()[0]
    parts = ins.split(None, 1)
    rest = parts[1] if len(parts) > 1 else ""
    if op in ("call", "callq", "bl", "blr"):
        s["calls"].append(rest)
        continue
    if op in ("jmp", "b") and rest and not rest.startswith(".L") and not rest.startswith("*%") :
        s["calls"].append(rest)
        continue
    # x86 vector: packed ops on xmm/ymm/zmm, not the scalar ss/sd forms
    if re.search(r"%[xyz]mm\d+", ins):
        if not re.search(r"(ss|sd)$", op) and op not in ("movd", "movq", "vmovd", "vmovq", "cvtsi2sd", "cvtsi2ss"):
            s["vec"] += 1
        if op.startswith("vpmaskmov") or op.startswith("vmaskmov") or "{%k" in ins:
            s["masked"] += 1
        continue
    # AArch64 vector: an arrangement such as v0.16b, or a q register
    if re.search(r"\bv\d+\.\d*[bhsd]\b", ins) or re.search(r"\bq\d+\b", ins):
        s["vec"] += 1

for f in order:
    if wanted and not any(w in f for w in wanted):
        continue
    s = stats[f]
    short = re.sub(r"<.*", "", f.lstrip("*"))
    calls = sorted(set(re.sub(r"@PLT", "", c).strip('"*') for c in s["calls"]))
    calls = [re.sub(r"<.*", "", c) for c in calls]
    print(f"{short:34s} insns={s['insns']:4d} vec={s['vec']:3d} masked={s['masked']:2d} calls={len(s['calls'])} {calls}")
