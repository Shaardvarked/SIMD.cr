#!/usr/bin/env python3
"""Check optimized elementwise code without linking or running cross builds.

Use Linux targets for consistent assembly labels. The IR checks cover lane
accesses outside inline asm. The assembly checks screen specific regressions,
not all ISA requirements or all control-flow paths.
"""

import argparse
from collections import Counter
from pathlib import Path
import platform
import re
import subprocess
import tempfile


FEATURES = {
    "SSSE3": "+ssse3",
    "SSE41": "+sse4.1",
    "AVX2": "+avx2",
    "AVX512": "+avx512f,+avx512bw,+avx512dq,+avx512vl",
}
EXPECTED = {"AVX2": 149, "AVX512": 66, "SSSE3": 1, "SSE41": 6}
# The consumer and the compile-only wrappers share the signature inventory.
# Scan both wrappers and outlined SIMD methods (including Scalar).
NAME = r'(check_\w+|"\*SIMD::[^"\n]+")'
FUNCTION = re.compile(r'^define [^\n]*?@' + NAME + r'\([^\n]*?#(\d+)[^\n]*\n(.*?)^\}', re.M | re.S)
SECTION = re.compile(r'^' + NAME + r':(.*?)^\.Lfunc_end', re.M | re.S)
LANE = re.compile(r'\b(?:load|store) (?:atomic |volatile )*(?:<\d+ x )?(?:float|double|i\d+)\b')
MEMORY = re.compile(r'@llvm\.(memcpy|memmove|memset)\.[^(]+\((.*)\)')
BYTE_ALIGN = re.compile(r'\balign 1\b')
FAST = re.compile(r'\b(?:fast|nnan|ninf|nsz|afn|reassoc|arcp|contract)\b')
EXTRA = re.compile(
    r'^\s*(?:popcnt|tzcnt|lzcnt|andn|bextr|bzhi|blsi|blsr|blsmsk|mulx|movbe|pdep|pext|'
    r'rorx|shlx|sarx|shrx|vfm\w*|vfnm\w*|vcvtph2ps|vcvtps2ph)[qlw]?\b', re.M)
SSE3_SSSE3 = re.compile(r'^\s*(?:(?:addsub|hadd|hsub)p[sd]|lddqu|mov(?:d|sh|sl)dup|'
                        r'p(?:abs[bwd]|alignr|h(?:add|sub)(?:sw|w|d)|maddubsw|mulhrsw|shufb|sign[bwd]))\b', re.M)
SSE4 = re.compile(r'^\s*(?:p(?:min|max)(?:sb|uw|sd|ud)|pmulld|pmuldq|pblend\w*|ptest|'
                  r'pmov[sz]x\w*|packusdw|pcmpeqq|p(?:extr|insr)[bdq]|blend\w*|dpp[sd]|'
                  r'(?:extract|insert)ps|round[ps][sd]|phminposuw|movntdqa|mpsadbw|'
                  r'pcmpgtq|pcmp[ei]str[im]|crc32[bwlq]?)\b', re.M)
ALIGNED_MOVE = re.compile(r'^\s*v?mov(?:dqa(?:32|64)?|ap[sd])\s+[^\n]*\((?!%r(?:sp|ip)\))', re.M)


def check_memory(body):
    accesses = 0
    for line in body.splitlines():
        if " asm " in line:
            continue
        if FAST.search(line):
            raise ValueError(f"fast math: {line.strip()}")
        # Skip global dispatch fields and strings. Their alignment says
        # nothing about the caller's pointers.
        if "@" not in line and LANE.search(line):
            if not BYTE_ALIGN.search(line):
                raise ValueError(f"lane alignment: {line.strip()}")
            accesses += 1
        mem = MEMORY.search(line)
        if mem:
            count = 1 if mem[1] == "memset" else 2
            operands = mem[2].split(",", count)[:count]
            if len(operands) != count or not all(BYTE_ALIGN.search(arg) for arg in operands):
                raise ValueError(f"intrinsic alignment: {line.strip()}")
            accesses += count
    return accesses


def check_division(code, instruction):
    # The main loop divides full memory vectors. Only the tail divides
    # two registers whose inactive lanes were both zeroed on load.
    divides = re.findall(r'^\s*' + instruction + r'\s+([^\n]+)', code, re.M)
    tails = [args for args in divides if args.startswith("%zmm")]
    if not tails or not all(re.search(r'\{\s*%k1\s*\}', args) for args in tails):
        raise ValueError(f"missing masked {instruction} tail")
    if len(tails) == len(divides) or any("{" in args for args in divides if "(" in args):
        raise ValueError(f"expected unmasked full vectors for {instruction}")


def check_wide_blocks(name, body, trial=None):
    """Match each expanded block, including the two mixed-width kernels."""
    tier = name.split("::")[2]
    manual = trial != tier
    split = "::xor!<" in name or "::greater_mask_avx2<Pointer(UInt16)" in name
    blocks = re.findall(r'asm sideeffect "([^"]+)", "([^"]+)"', body)
    if len(blocks) != (2 + int(manual) if split else 1) or body.count(' asm ') != len(blocks):
        raise ValueError("missing, extra or nonvolatile assembly block")
    widths = []
    for code, constraints in blocks:
        cleanup = code.count("vzeroupper")
        if cleanup != int(manual and (not split or code == "vzeroupper")) or (
                cleanup and not code.endswith("vzeroupper")):
            raise ValueError("missing or premature inline cleanup")
        operands = constraints.split(",")
        vector = re.compile(r"~\{(?:[xyz]mm|k)\d+\}")
        registers = [s[2:-1] for s in operands if vector.fullmatch(s)]
        rest = [s for s in operands if not vector.fullmatch(s)]
        # A wide declaration covers the narrower aliases of the same register.
        used = set(re.findall(r"%((?:[xyz]mm|k)\d+)", code))
        if cleanup:
            used.update(("zmm" if tier == "AVX512" else "ymm") + str(i) for i in range(16))
        for reg in list(used):
            if reg.startswith(("ymm", "zmm")):
                used.discard("x" + reg[1:])
        if len(registers) != len(used) or set(registers) != used:
            raise ValueError("incorrect vector or mask clobbers")
        if code == "vzeroupper":
            if rest:
                raise ValueError("unexpected cleanup operands")
            continue
        widths.append("zmm" if "%zmm" in code else "ymm" if "%ymm" in code else "xmm")
        if split:
            expected = ["r"] * (2 if "::xor!<" in name else 3)
        elif "::first_invalid_clamp_bound<" in name:
            expected = ["=&r"] * 2 + ["r"] * 3 + ["~{cc}"]
        else:
            inputs = 7 if tier == "AVX512" else 8 if len(rest) == 11 else 6
            expected = ["=&r"] + ["r"] * inputs + ["~{cc}"]
        if rest != expected + ["~{memory}"]:
            raise ValueError("incorrect output, input, flags or memory constraints")
    if sorted(widths) != (["xmm", "ymm"] if split else ["zmm" if tier == "AVX512" else "ymm"]):
        raise ValueError("missing width in expanded kernel")
    return len(widths)


def check_cleanup(code):
    """Trace dirty upper lanes to every transfer, including cold error paths."""
    ins, labels = [], {}
    for row in code.splitlines():
        line = row.partition("#")[0].strip()
        if line.endswith(":"):
            labels[line[:-1]] = len(ins)
        elif line and not line.startswith("."):
            op, *args = line.split(None, 1)
            ins.append((op, args[0] if args else ""))
    pending, seen = [(0, False, 0)], set()
    while pending:
        i, dirty, cleared = pending.pop()
        if (i, dirty, cleared) in seen:
            continue
        seen.add((i, dirty, cleared))
        if i == len(ins):
            raise ValueError("unexpected fallthrough")
        op, args = ins[i]
        if op == "vzeroupper":
            dirty = False
            cleared = 0xffff
        if re.search(r"%[yz]mm\d+", args):
            dirty = True
            # AT&T destination last. A zero idiom has no source dependency.
            dest = re.search(r",\s*%[yz]mm(\d+)(?:\s*\{%k\d+\}\s*\{z\})?$", args)
            sources = args[:dest.start()] if dest else args
            reads = re.findall(r"%[yz]mm(\d+)", sources)
            zero = op.startswith(("vpxor", "vxor", "vpcmpeq")) and len(reads) == 2 and reads[0] == reads[1]
            if not zero and any(cleared & (1 << int(r)) for r in reads):
                raise ValueError("wide source consumed after cleanup: " + op)
            if dest:
                cleared &= ~(1 << int(dest[1]))
        if dirty and (op.startswith(("call", "ret")) or ("%xmm" in args and not op.startswith("v"))):
            raise ValueError("dirty upper lanes before " + op)
        if op.startswith("ret") or op in ("int3", "ud2") or (op.startswith("call") and "NoReturn" in args):
            continue
        if op.startswith("j"):
            if args not in labels:
                raise ValueError("unknown jump " + args)
            pending.append((labels[args], dirty, cleared))
            if op in ("jmp", "jmpq"):
                continue
        pending.append((i + 1, dirty, cleared))


def check_x86(tier, attributes, body, code):
    # Outlined SSE2 kernels inherit the probe's x86-64 baseline.
    if tier in FEATURES:
        if '"target-cpu"="x86-64"' not in attributes or f'"target-features"="{FEATURES[tier]}"' not in attributes:
            raise ValueError(f"incorrect {tier} pin: {attributes}")
    elif tier != "SSE2":
        raise ValueError(f"unknown x86 tier: {tier}")
    if "asm sideeffect" not in body or "vector.body" in body:
        raise ValueError("expected hand kernel with bounded scalar tail")
    for call in re.findall(r'^.*\b(?:call|invoke) .*$', body, re.M):
        if not any(marker in call for marker in (" asm ", "@llvm.", '"*raise<String>')):
            raise ValueError(f"unexpected kernel call: {call.strip()}")
    # A cold clamp disagreement raises, and a large zero fill can lower
    # to memset. All other branch targets must stay inside the kernel.
    for target in re.findall(r'^\s*(?:callq?|j\w+)\s+([^\n]+)', code, re.M):
        if not target.startswith((".L", '"*raise<String>', "memset@PLT")):
            raise ValueError(f"unexpected kernel transfer: {target}")
    leak = (EXTRA.search(code) or (tier in ("SSE2", "SSSE3") and SSE4.search(code))
            or (tier == "SSE2" and SSE3_SSSE3.search(code)))
    if leak:
        raise ValueError(f"unexpected {tier} instruction: {leak[0].strip()}")
    if ALIGNED_MOVE.search(code):
        raise ValueError("aligned memory move")
    if tier != "AVX512" and re.search(r'%(?:zmm|k\d)', code):
        raise ValueError("unexpected AVX-512 register")
    if tier in ("SSE2", "SSSE3", "SSE41"):
        if re.search(r'^\s*v\w+|%ymm', code, re.M):
            raise ValueError("unexpected AVX instruction")
    else:
        if "vzeroupper" not in code or re.search(r'%[yz]mm', code.rsplit("vzeroupper", 1)[-1]):
            raise ValueError("missing final vzeroupper")
        check_cleanup(code)
        if tier == "AVX512" and not all(token in code for token in ("%zmm", "%k1", "{z}")):
            raise ValueError("missing masked AVX-512 tail")


def check_neon(code):
    # Only inside inline asm. LLVM can legitimately save and restore
    # nonvolatile registers in the surrounding dispatcher.
    blocks = re.findall(r'//APP\n(.*?)//NO_APP', code, re.S)
    for block in blocks:
        if re.search(r'\b[vdqshb](?:[89]|1[0-5])\b', block):
            raise ValueError("nonvolatile NEON register in inline asm")
        for branch in re.findall(r'^\s*(?:b(?:\.\w+)?|bl|blr|br|[ct]bn?z)\s+([^\n]+)', block, re.M):
            if not branch.split(",")[-1].strip().startswith(".L"):
                raise ValueError(f"external branch in inline asm: {branch}")
    return len(blocks)


def inspect(ir, asm, arch, trial=None):
    attrs = dict(re.findall(r"^attributes #(\d+) = (.+)$", ir, re.M))
    sections = dict(SECTION.findall(asm))
    tiers = Counter()
    roots = accesses = blocks = 0
    for name, attr, body in FUNCTION.findall(ir):
        roots += name.startswith("check_")
        if name not in sections:
            raise ValueError(f"{name}: missing assembly")
        try:
            accesses += check_memory(body)
            if name.startswith('"*SIMD::X86::'):
                tier = name.split("::")[2]
                check_x86(tier, attrs[attr], body, sections[name])
                if tier in ("AVX2", "AVX512"):
                    blocks += check_wide_blocks(name, body, trial)
                if "::div_avx512<" in name:
                    check_division(sections[name], "vdivps" if "Float32" in name else "vdivpd")
                if tier in FEATURES:
                    tiers[tier] += 1
            elif arch == "aarch64":
                blocks += check_neon(sections[name])
        except (KeyError, ValueError) as exc:
            raise ValueError(f"{name}: {exc}") from exc
    missing = (tiers != EXPECTED or blocks != 217) if arch == "x86_64" else not blocks
    if roots != 176 or not accesses or missing:
        raise ValueError(f"incomplete {arch} coverage: {roots} wrappers, {accesses} accesses, {tiers}, {blocks} blocks")
    kernels = f"{sum(tiers.values())} pinned kernels, {blocks} wide blocks" if tiers else f"{blocks} inline NEON blocks"
    print(f"{arch}: {roots} elementwise wrappers, {accesses} align-1 accesses, {kernels}")


def check_mul_handoff(ir):
    """Follow each public multiply separately. Scalar may autovectorize too."""
    functions = {name: body for name, _, body in FUNCTION.findall(ir)}
    for lane in ("Int32", "UInt32"):
        root = f"check_mul_{lane}_binary"
        pending, seen = [root], set()
        while pending:
            name = pending.pop()
            if name in seen:
                continue
            seen.add(name)
            body = functions.get(name, "")
            if any("asm sideeffect" in line and all(token in line for token in
                   ("mul v0.4s, v0.4s, v1.4s", "mul v2.4s, v2.4s, v3.4s",
                    "ldr q27", "mul v27.4s, v27.4s, v28.4s", "str q27"))
                   for line in body.splitlines()):
                break
            for callee in re.findall(r'\b(?:call|invoke) [^@\n]*@' + NAME + r'\(', body):
                if callee.startswith(('"*SIMD::mul<', '"*SIMD::ARM::NEON::mul')):
                    pending.append(callee)
        else:
            raise ValueError(f"{root}: no reachable handwritten NEON multiplication")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", choices=("x86_64", "aarch64"),
                        default="aarch64" if platform.machine() in ("arm64", "aarch64") else "x86_64")
    parser.add_argument("--with-debug-info", action="store_true", help="retain release DWARF metadata")
    parser.add_argument("--neon-mul32", action="store_true", help="require both ADV-1 handoffs")
    parser.add_argument("--compiler-cleanup", choices=("AVX2", "AVX512"),
                        help="require an isolated trial for exactly one x86 tier")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        output = Path(tmp) / "codegen"
        subprocess.run(["crystal", "build", str(Path(__file__).with_name("codegen.cr")),
                        "--release", "--cross-compile", "--target", f"{args.arch}-unknown-linux-gnu",
                        "--emit", "llvm-ir,asm", "-o", str(output),
                        *([] if args.with_debug_info else ["--no-debug"])],
                       check=True, stdout=subprocess.DEVNULL)
        ir = output.with_suffix(".ll").read_text()
        inspect(ir, output.with_suffix(".s").read_text(), args.arch, args.compiler_cleanup)
        if args.neon_mul32:
            check_mul_handoff(ir)


if __name__ == "__main__":
    main()
