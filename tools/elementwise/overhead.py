"""Audit the M5 probe's linked call sites or reduce three raw paired runs.

    overhead.py --check-m5 CONTROL TIMED1 TIMED2 TIMED3
    overhead.py raw-1.csv raw-2.csv raw-3.csv
"""

import csv
import gzip
from itertools import product
import re
from statistics import median
import subprocess
import sys

OPS = ("add", "select_bits")
ORDERS = ("AB", "BA", "BA", "AB") * 2
LENGTHS = (1, 2, 4, 8, 16, 33, 16384)


def read(path):
    rows = {}
    expected = {
        (op, n, offset, ref, scale, i)
        for op, n, offset, i in product(OPS, LENGTHS, (0, 8), range(8))
        for ref in (("direct", "bare") if n <= 16 else ("direct",))
        for scale in ((1, 2) if n <= 16 else (1,))
    }
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", newline="") as f:
        for row in csv.reader(f):
            op, n, offset, ran, other, scale, i, order, reps, public, ref = row
            n, offset, scale, i, reps, public, ref = map(int, (n, offset, scale, i, reps, public, ref))
            kind = "direct" if ran == other else other
            key = (op, n, offset, kind, scale, i)
            if (key not in expected or order != ORDERS[i] or reps < 1 or
                    min(public, ref) < 50000 or other not in (ran, "bare") or
                    ran not in ("scalar", "neon", "sse2", "avx2", "avx512")):
                raise ValueError(f"{path}: unexpected or duplicate row {row}")
            expected.remove(key)
            rows[key] = (ran, reps, (public - ref) / reps)
    if expected:
        raise ValueError(f"{path}: missing {len(expected)} pairs")
    for (op, n, offset, kind, scale, i), (ran, reps, _) in rows.items():
        if ran != rows[op, n, offset, "direct", 1, 0][0]:
            raise ValueError(f"{path}: inconsistent route")
        if reps != scale * rows[op, n, offset, kind, 1, 0][1]:
            raise ValueError(f"{path}: inconsistent repetition count")
    return rows


def report(builds):
    if any(len({b[k][0] for b in builds}) != 1 for k in builds[0]):
        raise ValueError("dispatch changed across builds")
    print("op offset reference order duration lengths median_ns min_ns max_ns")
    for op, offset, kind, order, scale in product(OPS, (0, 8), ("direct", "bare"), ("AB", "BA"), (1, 2)):
        groups = [(1,), (2,), (4, 8, 16)]
        if kind == "direct" and scale == 1:
            groups += [(4, 8, 16, 33), (16384,)]
        for lengths in groups:
            scores = [
                median(median(b[op, n, offset, kind, scale, i][2]
                              for i, run in enumerate(ORDERS) if run == order)
                       for n in lengths)
                for b in builds
            ]
            print(op, offset, kind, order, scale, ",".join(map(str, lengths)),
                  *(f"{x:.4f}" for x in (median(scores), min(scores), max(scores))))


def disassemble(path):
    # llvm-objdump on the actual ARM64 executable, without Crystal --emit.
    asm = subprocess.check_output(["llvm-objdump", "-d", "--no-show-raw-insn", path], text=True)
    return {m[1]: m[2] for m in re.finditer(
        r"^[0-9a-f]+ <_\*Overhead@Overhead::(\w+)<.*>:\n((?:[^\n]+\n)+)", asm, re.M)}


def audit(control, path):
    def opcodes(s):
        return re.findall(r"^[0-9a-f]+:\s+(\S+)", s, re.M)

    methods = disassemble(path)
    for op, entry in product(OPS, ("public", "bare", "neon", "scalar")):
        name = f"{entry}_{op}"
        timer = methods["time_" + name]
        edges = re.findall(r"^([0-9a-f]+):\s+b\.ne\s+0x([0-9a-f]+)", timer, re.M)
        loops = [(int(s, 16), int(e, 16)) for e, s in edges if int(s, 16) < int(e, 16)]
        if len(loops) != 1:
            raise ValueError(f"{path}: expected one counted loop in time_{name}")
        start, end = loops[0]
        calls = [insn for addr, insn in re.findall(r"^([0-9a-f]+):\s+(blr?\s+.*)", timer, re.M)
                 if start <= int(addr, 16) < end]
        if len(calls) != 1 or not re.fullmatch(
                rf"bl\s+0x[0-9a-f]+ <_\*Overhead@Overhead::{name}<[^+]+>", calls[0]):
            raise ValueError(f"{path}: expected one loop call to {name}")
        body = methods[name]
        for line in body.splitlines():
            if re.search(r"\s(bl|blr|br|b)\s", line) and not any(allowed in line for allowed in
                    (f"Overhead::{name}<", "SIMD::trace_", "SIMD::CPU::reject_resolution<",
                     "raise", "Error::new", "String::interpolation")):
                raise ValueError(f"{path}: unexpected transfer in {name}: {line}")
        if entry == "public":
            if opcodes(body) != opcodes(control[name]):
                raise ValueError(f"{path}: removing direct callers changed {name}")
            print(path, name, len(opcodes(body)), "instructions, same opcodes as public-only control")
        if ("fadd" if op == "add" else "bsl") not in body:
            raise ValueError(f"{path}: missing operation in {name}")


if __name__ == "__main__":
    if len(sys.argv) == 6 and sys.argv[1] == "--check-m5":
        control = disassemble(sys.argv[2])
        if any(name.startswith(("time_scalar_", "time_neon_")) for name in control):
            raise ValueError("control contains direct callers, rebuild with -Doverhead_control")
        for path in sys.argv[3:]:
            audit(control, path)
    elif len(sys.argv) == 4:
        if len(set(sys.argv[1:])) != 3:
            sys.exit("supply three independently built runs")
        report([read(path) for path in sys.argv[1:]])
    else:
        sys.exit(__doc__)
