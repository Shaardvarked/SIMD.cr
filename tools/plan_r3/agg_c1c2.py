"""Recompute C1 and C2 two ways (finding X6/F16), and C2 restricted to
cells where Auto runs the AVX2 kernel (finding F7).
A: per (CPU model, op, n) median over runners; min/med/max over (CPU, op).
B: min/med/max over (runner, op) of per-runner values."""
import collections
import glob
import os
import statistics
import sys

root = sys.argv[1]
per_runner = collections.defaultdict(dict)  # (runner, op, n) -> {variant: ns}
cpu_of = {}
for f in sorted(glob.glob(os.path.join(root, "bench-*", "autovec.txt"))):
    runner = os.path.basename(os.path.dirname(f))
    lines = open(f).read().splitlines()
    cpu_of[runner] = lines[0].split(": ", 1)[1]
    for line in lines[2:]:
        p = line.split()
        if len(p) < 3 or "=" not in p[2]:
            continue
        per_runner[(runner, p[0], int(p[1]))] = {k: float(v) for k, v in (kv.split("=") for kv in p[2:])}

lens = sorted({k[2] for k in per_runner})
ops = sorted({k[1] for k in per_runner})
# Bytes per element, and the lengths at which Auto selects the AVX2 kernel
# (2V elements, V = 16 bytes / element size). AVX-512 may take over from
# ELEMENTWISE_AVX512_MIN = 256 bytes on CPUs with AVX-VNNI or AVX512-FP16.
size = {"add_f32": 4, "mul_f32": 4, "add_u8": 1, "add_i32": 4, "mul_i16": 2, "min_u8": 1,
        "adds_u8": 1, "avg_u8": 1, "eqmask_u8": 1, "mul_i32": 4}
avx512_cpu = lambda cpu: "6975P" in cpu or "8573C" in cpu  # Granite / Emerald Rapids


def fmt(xs):
    xs = sorted(xs)
    return f"{xs[0]:.2f} / {statistics.median(xs):.2f} / {xs[-1]:.2f} ({len(xs)})"


for ratio, num, den in (("C1 K=avx2/kernel", "avx2", "kernel"), ("C2 C=simd/kernel", "simd", "kernel")):
    print(ratio)
    for n in lens:
        a_vals, b_vals, c_vals = [], [], []
        by_cpu = collections.defaultdict(list)
        for (runner, op, m), d in per_runner.items():
            if m != n or den not in d:
                continue
            b_vals.append(d[num] / d[den])
            by_cpu[(cpu_of[runner], op)].append(d)
        for (cpu, op), ds in by_cpu.items():
            med = {k: statistics.median(x[k] for x in ds) for k in (num, den)}
            r = med[num] / med[den]
            a_vals.append(r)
            v = 16 // size[op]
            # equal_mask has no AVX-512 kernel (src/simd/ops/numeric.cr:93, no wide: true).
            wide = op != "eqmask_u8"
            auto_avx2 = n >= 2 * v and not (wide and avx512_cpu(cpu) and n * size[op] >= 256)
            if auto_avx2:
                c_vals.append(r)
        line = f"  n={n:>5}  A(cpu,op) {fmt(a_vals)}   B(runner,op) {fmt(b_vals)}"
        if num == "simd":
            line += f"   A, Auto=AVX2 only: {fmt(c_vals) if c_vals else '-'}"
        print(line)
