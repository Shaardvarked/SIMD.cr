"""Match the release COFF probes to Win64 unwind records, exit by exit.

This is a checker for the assembly shapes emitted by these probes. Reject
unknown frames and transfers instead of silently dropping their coverage.
Native mode additionally asks the Windows unwinder about the linked image.
Use --native --ci-default-gate for the unfiltered codegen, adjacent and
distance recovery gate. The legacy object interface checks the first two.
Use --static-matrix as the first argument for the separate W1b analysis.
That mode builds all three probes and makes predictions only.
"""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

HERE = Path(__file__).resolve().parent
NATIVE = HERE.parent / "probes" / "win64_unwind"
COUNTS = {"codegen": {"AVX2": 149, "AVX512": 66}, "adjacent": {"AVX2": 14, "AVX512": 3}}
ANCHORS = {"codegen": "check_add_Float32_binary", "adjacent": "check_count_byte"}
REGS = ("rbx", "rbp", "rsi", "rdi", "r12", "r13", "r14", "r15") + tuple(f"xmm{i}" for i in range(6, 16))
HEADER = re.compile(r"^([0-9a-f]+) <(.+)>:$", re.M)
INSTRUCTION = re.compile(r"^\s*([0-9a-f]+):\s+((?:[0-9a-f]{2} )*[0-9a-f]{2})\s+(\S.*)$", re.M)
RELOC = re.compile(r"^\s*([0-9a-f]+):\s+IMAGE_REL_AMD64_REL32\s+(\S+)", re.M)
MOVE = r"v?mov(?:aps|dqa|ups|dqu)"
MEM = r"(0x[0-9a-f]+|\d+)?\(%rsp\)"


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def decode(s):
    return re.sub(r"\.([0-9A-F]{2})\.", lambda m: chr(int(m[1], 16)), s)


def frame(ins, record):
    if record is None:
        return 0, [], {}, 0
    require("Version: 1" in record and "FrameRegister: -" in record and
            "Flags [ (0x0)" in record, "unsupported frame or handler")
    end = int(re.search(r"PrologSize: (\d+)", record)[1])
    entries = re.findall(r"0x(\w+): ([A-Z_0-9]+ [^\n]+)", record)
    codes = {int(at, 16): s.strip() for at, s in entries}
    require(len(codes) == len(entries) and end in codes, "bad unwind offsets")
    pushed, slots, size = [], {}, 0
    for (off, op, _), (after, _, _) in zip(ins, ins[1:]):
        if off >= end:
            break
        code = codes.pop(after, None)
        if m := re.fullmatch(r"pushq %(\w+)", op):
            reg = m[1]
            require(not size and reg in REGS[:8] and reg not in pushed and
                    code == "PUSH_NONVOL reg=" + reg.upper(), "push mismatch")
            pushed.append(reg)
        elif m := re.fullmatch(r"subq \$(\w+), %rsp", op):
            require(not size and not slots, "duplicate stack allocation")
            size = int(m[1], 0)
            require(code in (f"ALLOC_SMALL size={size}", f"ALLOC_LARGE size={size}"), "stack mismatch")
        elif m := re.fullmatch(MOVE + r" %(xmm\d+), " + MEM, op):
            reg, slot = m[1], int(m[2] or "0", 0)
            require(reg in REGS[8:] and reg not in slots and slot not in slots.values()
                    and slot % 16 == 0 and slot + 16 <= size, "invalid spill")
            require(code == f"SAVE_XMM128 reg={reg.upper()}, offset=0x{slot:X}", "spill mismatch")
            slots[reg] = slot
        else:
            raise ValueError("unrecognized prologue " + op)
    require(not codes, "unmatched unwind codes")
    # Windows permits unaligned frames that make no calls. The narrow
    # greater-mask trial saves just RSI and RDI with two pushes.
    if (size + 8 * len(pushed)) % 16 != 8:
        require(pushed and not size and not any(op.startswith("call") for _, op, _ in ins),
                "unaligned frame with calls or local storage")
    return end, pushed, slots, size


def analyze(ins, record, tails):
    end, pushed, slots, size = frame(ins, record)
    depth = size + 8 * len(pushed)
    saves = {reg: depth - slot for reg, slot in slots.items()}
    saves.update({reg: 8 * (i + 1) for i, reg in enumerate(pushed)})
    paths, covered = [], set()
    addresses = {offset for offset, _, _ in ins}
    for i, (offset, op, _) in enumerate(ins):
        if op != "retq" and offset not in tails:
            continue
        j = i
        while j and re.fullmatch(r"popq %\w+|addq \$\w+, %rsp|vzeroupper|" +
                                 MOVE + " " + MEM + r", %xmm\d+", ins[j-1][1]):
            j -= 1
        left, stack, pending = depth, pushed.copy(), slots.copy()
        states, bad = [], []
        for pc, step, raw in ins[j:i+1]:
            covered.add(pc)
            states.append(dict(pc=pc, instruction=step, raw=raw, depth=left,
                               pending=list(stack) + sorted(pending)))
            if step == "vzeroupper":
                if left != depth:
                    bad.append(pc)
            elif m := re.fullmatch(MOVE + " " + MEM + r", %(xmm\d+)", step):
                require(left == depth and pending.pop(m[2], None) == int(m[1] or "0", 0),
                        "reload mismatch")
            elif step.startswith("addq "):
                require(not pending and left == depth and size and
                        int(step.split("$")[1].split(",")[0], 0) == size, "wrong stack adjustment")
                left -= size
            elif step.startswith("popq "):
                require(not pending and left == len(stack)*8 and stack and
                        stack.pop() == step.split("%")[1], "wrong pop")
                left -= 8
        require(not pending and not stack and left == 0, "incomplete teardown")
        paths.append(dict(exit=offset, target=tails.get(offset, "return"), violations=bad, states=states))
    require(paths and len(paths) == len(tails) + sum(op == "retq" for _, op, _ in ins),
            "missing exits")
    interior = {s["pc"] for path in paths for s in path["states"][1:]}
    for offset, op, _ in ins:
        if offset < end or offset in covered:
            continue
        if op.startswith("call"):
            require(record is not None and size >= 32, "call without shadow space")
        if op.startswith("j"):
            m = re.match(r"j\w+ (0x[0-9a-f]+)", op)
            require(m and int(m[1], 16) in addresses - interior and int(m[1], 16) >= end,
                    "unknown jump or jump into teardown " + op)
        require(not re.match(r"push|popq|leave|ret|.*,[ ]*%[er]sp$", op), "unexpected stack change")
        dest = re.search(r", %([xyz]mm\d+|\w+)(?:\{.*\})?$", op)
        if dest and not op.startswith(("cmp", "test")):
            reg = re.sub(r"^[yz]mm", "xmm", dest[1])
            reg = {"esi": "rsi", "edi": "rdi", "ebx": "rbx", "ebp": "rbp"}.get(reg, reg)
            reg = re.sub(r"^(r1[2-5])[dwb]$", r"\1", reg)
            require(reg not in REGS or reg in saves, "unsaved register write " + op)
        if op.endswith("(%rsp)"):
            m = re.search(r", " + MEM + "$", op)
            require(m and op.startswith("movq ") and int(m[1] or "0", 0) + 8 <= min(slots.values(), default=size),
                    "possible spill overwrite " + op)
    return dict(saves=saves, leaf=record is None, paths=paths)


def inventory(probe, dis, unwind):
    records = {}
    for entry in unwind.split("RuntimeFunction {")[1:]:
        match = re.search(r"StartAddress: (\S+) ", entry)
        if match and match[1].startswith(".2A.SIMD.3A..3A.X86."):
            require(match[1] not in records, "duplicate unwind entry")
            records[match[1]] = entry
    headers = list(HEADER.finditer(dis))
    anchor, = [int(m[1], 16) for m in headers if m[2] == ANCHORS[probe]]
    results = {}
    for index, header in enumerate(headers):
        name = decode(header[2])
        if not name.startswith(("*SIMD::X86::AVX2::", "*SIMD::X86::AVX512::")):
            continue
        require(name not in results, "duplicate symbol " + name)
        start = int(header[1], 16)
        body = dis[header.end():headers[index+1].start() if index+1 < len(headers) else len(dis)]
        relocations = {int(at, 16)-1: decode(target) for at, target in RELOC.findall(body)}
        ins, tails = [], {}
        for addr, raw, op in INSTRUCTION.findall(body):
            at = int(addr, 16)
            op = " ".join(op.split("#")[0].split(" <")[0].split())
            if op.startswith("j"):
                if at in relocations:
                    target = relocations[at]
                    require(op.startswith("jmp ") and target.startswith(("*SIMD::X86::SSE2::sum_widened<",
                            "*SIMD::X86::AVX2::short_count_byte_popcnt<")), "unexpected external jump")
                    tails[at-start] = target
                    raw = raw.split()[0]
                else:
                    op = re.sub(r"0x[0-9a-f]+", lambda m: hex(int(m[0], 16)-start), op)
            ins.append((at-start, op, raw.replace(" ", "")))
        try:
            require(ins and ins[0][0] == 0, "missing instructions")
            result = analyze(ins, records.get(header[2]), tails)
        except ValueError as error:
            raise ValueError(f"{name}: {error}") from error
        results[name] = dict(delta=start-anchor, **result)
    counts = Counter(name.split("::")[2] for name in results)
    require(counts == COUNTS[probe], f"{probe} incomplete kernel inventory: {counts}")
    return results


def inspect(probe, obj):
    dis = subprocess.check_output(["llvm-objdump", "-dr", obj], text=True)
    unwind = subprocess.check_output(["llvm-readobj", "--unwind", obj], text=True)
    return inventory(probe, dis, unwind)


def main():
    if "--ci-default-gate" in sys.argv[1:]:
        sys.path.insert(0, str(NATIVE))
        from w1c import main as strict
        raise SystemExit(strict(sys.argv[1:]))
    if sys.argv[1:2] == ["--static-matrix"]:
        sys.path.insert(0, str(NATIVE))
        from w1b import main as static_matrix
        raise SystemExit(static_matrix(sys.argv[2:]))
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--native", action="store_true")
    p.add_argument("--crystal", default="crystal")
    p.add_argument("--objects", type=Path, help="prefix before -codegen.obj and -adjacent.obj")
    p.add_argument("--report-only", action="store_true", help="record known baseline epilogs")
    args = p.parse_args()
    dest = args.out.resolve()
    dest.mkdir(parents=True, exist_ok=False)
    if args.native:
        require(os.name == "nt" and not args.objects, "requires native Windows builds")
        sys.path.insert(0, str(NATIVE))
        import native
    bad = errors = 0
    for probe in COUNTS:
        prefix = dest / probe
        obj = prefix.with_suffix(".obj")
        if args.objects:
            obj = Path(f"{args.objects}-{probe}.obj")
        elif args.native:
            native.build(args.crystal, prefix, ANCHORS[probe])
        else:
            subprocess.run([args.crystal, "build", HERE / (probe + ".cr"), "--release", "--no-debug",
                            "--single-module", "--cross-compile", "--target", "x86_64-pc-windows-msvc",
                            "-o", prefix], check=True, stdout=subprocess.DEVNULL)
        data = inspect(probe, obj)
        paths = [p for f in data.values() for p in f["paths"]]
        bad += sum(len(p["violations"]) for p in paths)
        report = dict(probe=probe, object_sha256=hashlib.sha256(obj.read_bytes()).hexdigest(), functions=data)
        print(probe, len(data), "functions,", len(paths), "exits,",
              sum(len(p["states"]) for p in paths), "boundaries,",
              sum(bool(p["violations"]) for p in paths), "invalid exits", flush=True)
        prefix.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
        if args.native:
            errors += native.verify(prefix, data, REGS)
    if (bad or errors) and not args.report_only:
        raise SystemExit(f"{bad} illegal teardown instructions, {errors} native mismatches")


if __name__ == "__main__":
    main()
