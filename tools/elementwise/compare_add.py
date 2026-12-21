"""Time the existing AVX2 add against one substituted body at a time.

Run on Linux x86-64 with python3 -I tools/elementwise/compare_add.py OUT.
--check exercises every route and buffer without retaining timings.
"""
import argparse
import csv
import hashlib
import os
import platform
import random
import re
import shutil
import subprocess
import sys
import tempfile
from contextlib import ExitStack
from itertools import product
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
from pilot import ORDER, calibrate, worker

LENGTHS = (7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 255, 256, 257, 4096)
GRIDS = {"u8": ("UInt8", "&+"), "f32": ("Float32", "+")}
KERNEL = Path("src/simd/backends/x86/avx2/numeric.cr")
FLAGS = ["--release", "--no-debug", "--single-module", "--mcpu=x86-64"]
HAND = """      elementwise_loops {{type}}, {{lanes}}, {{load}}, {{opcode}}, {{store}}
      SIMD::Loops.numeric_tail({{name}}, {{type}}, {{lanes}}, dest, left, right, i, n)"""


def prepare(dest, variant):
    """Only the temporary source copy can change. Retain the pin and pointer ABI."""
    shutil.copytree(ROOT / "src", dest / "src")
    tools = dest / "tools/elementwise"
    tools.mkdir(parents=True)
    for name in ("add_probe.cr", "arena.cr", "comparison.cr"):
        shutil.copyfile(HERE / name, tools / name)
    if variant == "hand":
        return
    lane, operator = GRIDS[variant]
    text = (dest / KERNEL).read_text()
    if text.count(HAND) != 1:
        raise ValueError("unexpected numeric_kernel template")
    body = """      {% if name.stringify == "add" && type.stringify == "LANE" %}
        while i < n
          x = SIMD::Unaligned.load(left + i, {{type}})
          y = SIMD::Unaligned.load(right + i, {{type}})
          SIMD::Unaligned.store(dest + i, {{type}}, x OP y)
          i &+= 1_i64
        end
        SIMD::X86.finish_win64_avx
      {% else %}
ORIGINAL
      {% end %}"""
    body = body.replace("LANE", lane).replace(" OP ", f" {operator} ").replace("ORIGINAL", HAND)
    (dest / KERNEL).write_text(text.replace(HAND, body))


def build(work, out, variant):
    dest = work / variant
    prepare(dest, variant)
    cmd = ["crystal", "build", "tools/elementwise/add_probe.cr", *FLAGS, "-o", "add"]
    subprocess.run(cmd, cwd=dest, env=dict(os.environ, CRYSTAL_CACHE_DIR=str(dest / "cache")), check=True)
    exe = dest / "add"
    asm = subprocess.check_output([os.getenv("LLVM_OBJDUMP", "objdump"), "-d", "--no-show-raw-insn", exe], text=True)
    sections = re.split(r"(?m)(?=^[0-9a-f]+ <)", asm)
    code = [s for s in sections if any(k in s.split("\n", 1)[0] for k in
            ("SIMD::X86::AVX2::add_avx2<", "SIMD::add<Slice(", "Addition::time_"))]
    if sum("::add_avx2<" in s.split("\n", 1)[0] for s in code) != 2:
        raise ValueError("expected two AVX2 add kernels")
    (out / f"{variant}.asm").write_text("".join(code))
    print(variant, hashlib.sha256(exe.read_bytes()).hexdigest(), flush=True)
    return exe


def compare(exes, lane, build_id, writer, check):
    for restart in range(1 if check else 5):
        with ExitStack() as stack:
            run = {side: stack.enter_context(worker(exes[name], {}))
                   for side, name in zip("AB", ("hand", lane))}
            cases = list(product(LENGTHS, (0, 8)))
            random.Random(build_id * 10 + restart).shuffle(cases)
            for n, offset in cases:
                forms = [(lane, n, offset, form) for form in ("public", "direct")]
                reps = 3 if check else max(calibrate(run, c, 300, "AB") for c in forms)
                for i, order in enumerate(ORDER[:1] if check else ORDER):
                    for case in forms[::(-1 if (i + restart) % 2 else 1)]:
                        pair = {s: run[s](case, reps) for s in order}
                        a, b = pair["A"], pair["B"]
                        if a[1:] != b[1:] or a[1] != reps or (not check and min(a[0], b[0]) < 50000):
                            raise ValueError((case, a, b))
                        if not check:
                            writer.writerow([*case, a[2], build_id, restart, i, order, reps, a[0], b[0]])
        print(lane, build_id, restart, "complete", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    if not args.check and (platform.system(), platform.machine()) != ("Linux", "x86_64"):
        p.error("native Linux x86-64 required for measurements")
    os.environ["SIMD_DISABLE_FEATURES"] = "avx512"
    os.environ.pop("SIMD_TRACE_DISPATCH", None)
    if hasattr(os, "sched_setaffinity"):
        cpu = min(os.sched_getaffinity(0))
        os.sched_setaffinity(0, {cpu})
        print("pinned CPU", cpu)
    print("flags", *FLAGS, flush=True)
    subprocess.run(["crystal", "--version"], check=True)
    args.out.mkdir(parents=True)
    with (args.out / "pairs.csv").open("x", newline="") as raw:
        writer = csv.writer(raw)
        writer.writerow("type n offset form route build restart round order reps hand_ns loop_ns".split())
        for which, variants in enumerate((("hand", "u8", "f32"), ("f32", "u8", "hand")), 1):
            out = args.out / str(which)
            out.mkdir()
            with tempfile.TemporaryDirectory() as work:
                exes = {v: build(Path(work), out, v) for v in variants}
                for lane in GRIDS:
                    compare(exes, lane, which, writer, args.check)
                    raw.flush()
            if args.check:
                break


if __name__ == "__main__":
    main()
