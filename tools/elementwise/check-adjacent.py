#!/usr/bin/env python3
"""Inspect the mixed-width, mask, reduction and byte-scan probes.

Most operations inline into their public wrapper. Non-default CPU flags
can instead leave calls to Crystal's Slice, Pointer and integer helpers.
Inspect the reachable callees too. Keep these roots separate from the
same-width elementwise inventory.
"""

import argparse
import os
from importlib import import_module
from pathlib import Path
import platform
import re
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
codegen = import_module("check-code-generation")

SCANS = {"byte_position", "first_non_ascii", "count_byte"}
SHORT = "short_count_byte_popcnt"
AVX2 = '"*SIMD::X86::AVX2::'
AVX512 = '"*SIMD::X86::AVX512::'
# Overloads have different input and output types. Match the whole
# parameter list so a duplicate or different overload cannot fill a gap.
KERNELS = {
    "validate_mask_lanes!<Slice(UInt16)>",
    "pack_mask_u16<Slice(UInt8), Slice(UInt16)>",
    "sum_widened<Slice(Int16)>", "sum_widened<Slice(UInt8)>",
    "first_non_ascii<Slice(UInt8)>", "byte_position<Slice(UInt8), UInt8>",
    "byte_position_over_64<Slice(UInt8), UInt8>",
    "count_byte<Slice(UInt8), UInt8>", SHORT + "<Slice(UInt8), UInt8>",
}
ROOTS = {"find_byte", "first_non_ascii", "count_byte",
         "pack_mask_u16", "unpack_mask_u16", "select_mask_packed_u16",
         "sum_Int16", "sum_UInt8", "sum_Float32", "sum_Float64"}
for sign in ("Int", "UInt"):
    ROOTS.update((f"mul_widened_{sign}16", f"narrow_saturating_{sign}16"))
    KERNELS.update((f"mul_widened<Slice({sign}32), Slice({sign}16), Slice({sign}16)>",
                    f"narrow_saturating<Slice({sign}8), Slice({sign}16)>"))
for fp in ("Float32", "Float64"):
    KERNELS.add(f"sum_avx2<Pointer({fp}), Int64, Int64, Pointer({fp})>")

# `SIMD.byte_position` holds these two searches itself. The AVX2 one runs only after a test of
# `CPU.direct_avx2_max`, which is 0 on a CPU without AVX2. The AVX-512 one runs only for an input
# longer than `CPU.direct_avx512_over`, and without AVX-512 no input is.
IN_CALLER = ("vmovq vpbroadcastb vpcmpeqb vpcmpeqb vpmovmskb vpmovmskb vzeroupper".split(),
             "vpbroadcastb movq vpcmpeqb vpcmpeqb kortestq je kmovq tzcntq addq kmovq tzcntq cmovaeq".split())
HOLDS_SEARCH = ("check_find_byte", '"*SIMD::byte_position<')

SYMBOL = r'("[^"\n]+"|[\w.]+)'
FUNCTION = re.compile(r'^define [^\n]*?@' + SYMBOL + r'\([^\n]*?#(\d+)[^\n]*\n(.*?)^\}', re.M | re.S)
SECTION = re.compile(r'^(check_\w+|"\*[^"\n]+"):(.*?)^\.Lfunc_end', re.M | re.S)
SSA = r'%[\w.$-]+'
# Non-data callees take dispatch metadata or construct errors.
OTHER = ('"*SIMD::trace_', '"*SIMD::CPU::', '"*raise<', '"*ArgumentError::new',
         '"*IndexError::new', '"*String::interpolation<', '__crystal_raise_overflow')
HELPER = ('"*SIMD::', '"*Slice(', '"*Pointer(', '"*Int', '"*UInt', '"*String#to_unsafe:')


def check_accesses(name, body):
    # Only exempt known stack storage and addresses derived directly from it.
    # Loading a pointer out of a local Slice descriptor does not make that
    # pointer local. This matters for outlined Indexable accessors.
    local = set(re.findall(r'^  (' + SSA + r') = alloca ', body, re.M))
    if name.startswith('"*Slice('):
        local.add("%self")  # the Slice header, not its data field
    accesses = 0
    for line in body.splitlines():
        if " asm " in line:
            continue
        gep = re.match(r'  (' + SSA + r') = getelementptr .*?, ptr (' + SSA + r'),', line)
        if gep and gep[2] in local:
            local.add(gep[1])
        if codegen.FAST.search(line):
            raise ValueError(f"fast math: {line.strip()}")
        mem = codegen.MEMORY.search(line)
        if mem:
            count = 1 if mem[1] == "memset" else 2
            operands = mem[2].split(",", count)[:count]
        elif codegen.LANE.search(line):
            operands = [line.rsplit(", ptr ", 1)[-1]]
        else:
            continue
        for operand in operands:
            address = re.search(SSA, operand)
            if operand.lstrip().startswith("@") or (address and address[0] in local):
                continue
            if not codegen.BYTE_ALIGN.search(operand):
                raise ValueError(f"caller alignment: {line.strip()}")
            accesses += 1
    return accesses


def callees(body):
    for line in body.splitlines():
        if " asm " in line or not re.search(r'\b(call|invoke) ', line):
            continue
        call = re.search('@' + SYMBOL + r'\(', line)
        if not call:
            raise ValueError(f"indirect call: {line.strip()}")
        name = call[1]
        if name.startswith("llvm."):
            if "ptr " in line and not (codegen.MEMORY.search(line) or name.startswith("llvm.lifetime.")):
                raise ValueError(f"unclassified pointer intrinsic: {name}")
            continue
        if name.startswith(OTHER):
            if "Slice(" in name or "Pointer(" in name:
                raise ValueError(f"unexpected buffer argument: {name}")
            continue
        if not name.startswith(HELPER):
            raise ValueError(f"unclassified call: {name}")
        yield name


def without_search(name, code):
    """Drop the two blocks allowed in `SIMD.byte_position`, matched by their instructions."""
    if not name.startswith(HOLDS_SEARCH):
        return code

    def keep(block):
        lines = [line.split()[0] for line in block[1].splitlines() if line.strip()]
        # A block without `vzeroupper` may use the registers from 16 on only.
        low = "vzeroupper" not in lines and re.search(r'%[xyz]mm(?:\d|1[0-5])\b', block[1])
        return "" if [op for op in lines if not op.endswith(":")] in IN_CALLER and not low else block[0]
    return re.sub(r'#APP\n(.*?)#NO_APP', keep, code, flags=re.S)


def check_instructions(name, code, generic):
    # The v3 build's ordinary Crystal helpers inherit the build target.
    # The attributed AVX2 bodies always have the exact pin checked below.
    pinned = name.startswith(AVX2)
    whole, code = code, without_search(name, code)
    for insn in codegen.EXTRA.findall(code):
        if insn.strip().startswith("popcnt") and name.startswith(AVX2 + SHORT + "<"):
            continue
        if pinned or generic:
            raise ValueError(f"unexpected instruction: {insn.strip()}")
    if re.search(r'%(?:zmm|k\d)', code):
        raise ValueError("unexpected AVX-512 register")
    if generic and not pinned:
        if (re.search(r'^\s*v\w+|%ymm', code, re.M)
                or codegen.SSE3_SSSE3.search(code) or codegen.SSE4.search(code)):
            raise ValueError("instruction outside x86-64 baseline")
    for block in re.findall(r'#APP\n(.*?)#NO_APP', whole, re.S):
        if codegen.ALIGNED_MOVE.search(block):
            raise ValueError("aligned move in inline assembly")


def inspect(ir, asm, arch, generic=True):
    attrs = dict(re.findall(r"^attributes #(\d+) = (.+)$", ir, re.M))
    functions = {name: (attr, body) for name, attr, body in FUNCTION.findall(ir)}
    sections = dict(SECTION.findall(asm))
    pending = [name for name in functions if name.startswith("check_")]
    roots = {name[6:] for name in pending}
    if roots != ROOTS:
        raise ValueError(f"public wrapper mismatch: {roots ^ ROOTS}")
    seen = set()
    kernels = set()
    scans = set()
    accesses = blocks = 0
    while pending:
        name = pending.pop()
        if name in seen:
            continue
        seen.add(name)
        if name not in functions or name not in sections:
            raise ValueError(f"missing helper definition: {name}")
        attr, body = functions[name]
        try:
            accesses += check_accesses(name, body)
            pending.extend(callees(body))
            if arch == "aarch64":
                blocks += codegen.check_neon(sections[name])
                continue
            if name.startswith(AVX512):
                # These three scans share the public wrappers. LLVM 20 can
                # reject their ZMM operands if they inherit a v3 build CPU.
                op = name[len(AVX512):].split("<")[0]
                extra = {"count_byte": ",+popcnt", "byte_position": ",-vzeroupper"}
                features = codegen.FEATURES["AVX512"] + ",+bmi2" + extra.get(op, "")
                if (op not in SCANS or op in scans or "asm sideeffect" not in body or
                        '"target-cpu"="x86-64"' not in attrs[attr] or
                        f'"target-features"="{features}"' not in attrs[attr]):
                    raise ValueError(f"unexpected AVX-512 scanner or pin: {attrs[attr]}")
                scans.add(op)
                continue
            check_instructions(name, sections[name], generic)
            if name.startswith(AVX2):
                signature = name[len(AVX2):].split(">:")[0] + ">"
                if signature in kernels or signature not in KERNELS or "asm sideeffect" not in body:
                    raise ValueError("unexpected, duplicate or empty kernel")
                extra = {SHORT: ",+popcnt", "byte_position_over_64": ",-vzeroupper"}
                features = "+avx2" + extra.get(signature.split("<")[0], "")
                if ('"target-cpu"="x86-64"' not in attrs[attr] or
                        f'"target-features"="{features}"' not in attrs[attr]):
                    raise ValueError(f"incorrect AVX2 pin: {attrs[attr]}")
                kernels.add(signature)
        except ValueError as exc:
            raise ValueError(f"{name}: {exc}") from exc
    if arch == "x86_64" and scans != SCANS:
        raise ValueError(f"incomplete AVX-512 scans: {SCANS - scans}")
    missing = not blocks if arch == "aarch64" else kernels != KERNELS
    if not accesses or missing:
        raise ValueError(f"incomplete {arch} coverage: {accesses} accesses, {blocks} blocks, missing {KERNELS - kernels}")
    detail = f"{blocks} NEON blocks" if blocks else f"{len(kernels)} pinned AVX2 functions, {len(scans)} AVX-512 scans"
    print(f"{arch}: {len(roots)} adjacent wrappers, {accesses} align-1 accesses, {detail}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    native = "aarch64" if platform.machine() in ("arm64", "aarch64") else "x86_64"
    parser.add_argument("--arch", choices=("x86_64", "aarch64"), default=native)
    arch = parser.parse_args().arch
    with tempfile.TemporaryDirectory() as tmp:
        dest = Path(tmp) / "adjacent"
        variants = [()]
        if arch == "x86_64":
            variants += [("--mattr=+popcnt",), ("--mcpu=x86-64-v3", "--mattr=-avx2")]
        # Without garbage collection, because Crystal 1.22.3 can destroy the LLVM
        # target machine while LLVM still uses it, which crashed two CI runs here.
        environment = dict(os.environ, GC_DONT_GC="1")
        for flags in variants:
            subprocess.run(["crystal", "build", HERE / "adjacent.cr", "--release", "--no-debug",
                            "--cross-compile", "--target", arch + "-unknown-linux-gnu",
                            "--emit", "llvm-ir,asm", *flags, "-o", dest],
                           check=True, stdout=subprocess.DEVNULL, env=environment)
            print(" ".join(flags) or "generic", end=" ")
            inspect(dest.with_suffix(".ll").read_text(), dest.with_suffix(".s").read_text(), arch, not flags)
        if arch == native == "x86_64":
            binary = Path(tmp) / ("count.exe" if os.name == "nt" else "count")
            subprocess.run(["crystal", "build", HERE / "short-count.cr", "-o", binary], check=True)
            for mask in ("", "popcnt"):
                subprocess.run([binary], env=dict(os.environ, SIMD_DISABLE_FEATURES=mask), check=True)


if __name__ == "__main__":
    main()
