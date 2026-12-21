"""One-shot Win64 qualification of the release spec executable."""

import os
from pathlib import Path
import re
import subprocess
import sys

sys.path.insert(0, str(Path.cwd() / "tools"))

from probes.win64_unwind import native
from elementwise.check_win64_unwind import HEADER, INSTRUCTION, REGS, require

ROOT = Path.cwd()
ANCHOR = "simd_suite_anchor"
PRELUDE = """fun simd_suite_anchor : Void
end

lib LibFrameProbe
  fun check_frames : Int32
end

# Native unwind mode returns before Spec registers the examples.
exit LibFrameProbe.check_frames if ENV["SIMD_FRAME_PROBE"]? == "1"

"""


def build(prefix):
    prefix.parent.mkdir(exist_ok=False)
    source = prefix.with_suffix(".cr")
    specs = sorted((ROOT / "spec").rglob("*_spec.cr"))
    require(specs, "missing spec inputs")
    source.write_text(
        PRELUDE
        + "".join(f'require "{p.relative_to(ROOT).with_suffix("").as_posix()}"\n' for p in specs),
        encoding="utf-8",
    )
    base = subprocess.check_output(["crystal", "env", "CRYSTAL_PATH"], text=True).strip()
    os.environ["CRYSTAL_PATH"] = str(ROOT) + os.pathsep + base
    native.build("crystal", prefix, ANCHOR, source)


def paths(name, ins):
    """Reconstruct each state from the instructions still to execute.

    The caller's nonvolatile XMM values have already been reloaded at the
    first stack adjustment. Each remaining pop still needs its saved slot.
    """
    exits = []
    saves = None
    for i, (pc, op, raw) in enumerate(ins):
        tail = op.startswith(("jmp ", "jmpq "))
        if not tail and op != "retq":
            continue
        j = i - 1
        slots = {}
        states = [dict(pc=pc, raw=raw[:2] if tail else raw, depth=0, pending=[])]
        while j >= 0 and ins[j][1].startswith("popq "):
            at, pop, code = ins[j]
            reg = pop.split("%")[-1]
            require(reg in REGS[:8] and reg not in slots, name + " unexpected " + pop)
            slots[reg] = len(slots) * 8 + 8
            states.append(dict(pc=at, raw=code, depth=slots[reg], pending=list(slots)))
            j -= 1
        add = j >= 0 and re.fullmatch(r"addq \$(\w+), %rsp", ins[j][1])
        if tail and not slots and not add:
            continue  # a branch in the body
        require(add and (saves is None or saves == slots), name + " unexpected teardown")
        depth = 8 * len(slots) + int(add[1], 0)
        require(0 < depth <= 1024, name + " frame outside the native probe")
        states.append(dict(pc=ins[j][0], raw=ins[j][2], depth=depth, pending=list(slots)))
        saves = slots
        exits.append(dict(exit=pc, states=states[::-1]))
    require(exits, name + " missing exits")
    return dict(saves=saves, paths=exits, leaf=False)


def inventory(obj):
    # One COFF code section, linked without folding or dead stripping.
    # check.c independently checks the linked PC bytes and function start.
    results = {}
    anchor = None
    sections = 0
    name = base = None
    ins = []
    avx = False
    with subprocess.Popen(
        ["llvm-objdump", "-d", "--disassemble-zeroes", obj],
        stdout=subprocess.PIPE,
        text=True,
        encoding="utf-8",
    ) as process:
        for line in process.stdout:
            if line.startswith("Disassembly of section "):
                sections += 1
            if label := HEADER.match(line):
                if avx:
                    require(name not in results, "duplicate symbol")
                    results[name] = dict(delta=base, **paths(name, ins))
                base = int(label[1], 16)
                name = label[2]
                if name == ANCHOR:
                    require(anchor is None, "duplicate anchor")
                    anchor = base
                ins, avx = [], False
            elif match := INSTRUCTION.match(line):
                require(base is not None, "unlabeled code before first symbol")
                op = " ".join(match[3].partition("#")[0].split())
                avx |= op == "vzeroupper"
                ins.append((int(match[1], 16) - base, op, match[2].replace(" ", "")))
        if avx:
            require(name not in results, "duplicate symbol")
            results[name] = dict(delta=base, **paths(name, ins))
        require(
            process.wait() == 0 and sections == 1 and anchor is not None and results,
            "missing disassembly, unique text section, anchor or AVX functions",
        )
    for f in results.values():
        f["delta"] -= anchor
    print(
        "Release suite:",
        len(results),
        "functions containing vzeroupper,",
        sum(len(f["paths"]) for f in results.values()),
        "exits,",
        sum(len(p["states"]) for f in results.values() for p in f["paths"]),
        "boundaries",
        flush=True,
    )
    return results


if __name__ == "__main__":
    prefix = Path(sys.argv[2]).resolve() / "suite"
    if sys.argv[1] == "build":
        build(prefix)
    elif sys.argv[1] == "unwind":
        data = inventory(prefix.with_suffix(".obj"))
        os.environ["SIMD_FRAME_PROBE"] = "1"
        require(not native.verify(prefix, data, REGS), "Windows returned the wrong caller state")
    else:
        raise SystemExit("expected build or unwind")
