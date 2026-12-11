"""Summarise each probe function in a Crystal --emit asm file:
calls, vector register widths and a few telling instructions."""
import re
import sys

text = open(sys.argv[1]).read()
funcs = {}
cur = None
for line in text.splitlines():
    m = re.match(r'^"([^"]+)":\s*(#.*)?$', line) or re.match(r'^([A-Za-z_$][\w.$]*):\s*(#.*)?$', line)
    if m and not line.startswith(('.', '\t', ' ')):
        name = m.group(1)
        cur = None
        for key in ("neg_sse2_idx", "neg_sse2_prim", "neg_sse2_shl", "neg_avx2_prim",
                    "pos_avx512_prim", "neg_neon_idx", "neg_neon_prim", "plain_base",
                    "pos_avx2_idx", "pos_sse41_shl", "plain_idx"):
            if name.startswith(("*" + key + "<", key + "<")):
                cur = key
                funcs.setdefault(cur, [])
        continue
    if cur and line.startswith(("\t", " ")):
        funcs[cur].append(line.strip())

for name, body in funcs.items():
    ins = [l for l in body if l and not l.startswith((".", "#", "//", ";"))]
    calls = [l for l in ins if re.match(r"(callq?|bl)\s", l)]
    zmm = sum("zmm" in l for l in ins)
    ymm = sum("ymm" in l for l in ins)
    xmm = sum("xmm" in l for l in ins)
    q4s = sum(bool(re.search(r"\.4s|\bq\d", l)) for l in ins)
    zsv = sum(bool(re.search(r"\bz\d+\.", l)) for l in ins)
    tell = sorted({l.split()[0] for l in ins if re.match(r"(v?addps|v?paddb|shlx|shll|sall|vpsllvd|fadd|addss|vaddss)", l)})
    print(f"{name:16} insns={len(ins):4} calls={len(calls)} zmm={zmm} ymm={ymm} xmm={xmm} neon_q/4s={q4s} sve_z={zsv} {tell}")
    for c in calls[:3]:
        print(f"{'':16}   {c}")
