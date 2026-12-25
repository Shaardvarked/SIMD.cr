"""Check Win64 epilogues in every executable section of x64 COFF objects.

With no arguments, cross-compile all specs together to instantiate the actual
kernels, including user-defined compiler families. This checks instruction
placement. The native Windows test separately checks unwind metadata and
caller recovery.
"""

import argparse
import os
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
FORMAT = re.compile(r"^.*:\s+file format (\S+)\s*$")
LABEL = re.compile(r"^([0-9a-fA-F]+) <(.*)>:$")
INSTRUCTION = re.compile(r"^\s*([0-9a-f]+):\s+((?:[0-9a-f]{2} )*[0-9a-f]{2})\s+(\S.*)$")
RELOCATION = re.compile(r"^\s*[0-9a-f]+:\s+IMAGE_REL_AMD64_")
RIP_LEA = re.compile(r"leaq\s+(0x[0-9a-f]+|\d+)\(%rip\),")
ADJUST = re.compile(
    r"(?:addq\s+\$(?:0x[\da-f]+|\d+)|leaq\s+-?(?:0x[\da-f]+|\d+)?\(%r\w+\)),\s*%rsp$"
)
POP = re.compile(r"popq\s+%r(?:[abcd]x|[ds]i|bp|[89]|1[0-5])$")
RET = re.compile(r"(?:rep\s+)?retq(?:\s+\$\S+)?$")
INDIRECT = re.compile(r"jmpq?\s+\*(?:%r\w+|\(%r\w+\)|-?(?:0x[0-9a-f]+|\d+)\(%rip\))$")
SAVE_STACK = re.compile(r"movq\s+%rsp,\s*(\(%r\w+\))$")
LOAD_STACK = re.compile(r"movq\s+(\(%r\w+\)),\s*%rsp$")
TIB = re.compile(r"pushq\s+(%gs:(?:0x[0-9a-f]+|\d+))$")


def check_tables(address, data, references, starts):
    """LLVM 15 emits relative jump tables after the code, inside .text.

    Require an unrelocated RIP-relative reference to each table, backward
    32-bit offsets to decoded instructions and only alignment NOPs after it.
    A bad entry or an unrecognized trailer must not hide executable code.
    """
    base = address
    pos = 0
    while pos + 4 <= len(data):
        if address + pos in references:
            base = address + pos
        dest = base + int.from_bytes(data[pos : pos + 4], "little", signed=True)
        if not (0 <= dest < address and dest < len(starts) and starts[dest]):
            break
        pos += 4
    # Four-byte alignment leaves 0, 4, 8 or 12 bytes up to a 16-byte boundary.
    if not pos or data[pos:].hex() not in (
        "",
        "0f1f4000",
        "0f1f840000000000",
        "662e0f1f8400000000006690",
        "6666662e0f1f840000000000",
    ):
        raise ValueError(f"unrecognized inline data at 0x{address + pos:x}")


def disassembly(lines):
    """Read llvm-objdump -dr, keeping relocations attached to instructions."""
    coff = False
    section = 0
    owner = "<anonymous>"
    starts = bytearray()
    references = set()
    table = None
    data = bytearray()
    # A relocation immediately follows its instruction in llvm-objdump.
    lines = (s for s in lines if s.strip() and not s.lstrip().startswith("#"))
    line = next(lines, "")
    while line:
        current, line = line, next(lines, "")
        if "file format " in current and (match := FORMAT.match(current)):
            if coff or match[1] != "coff-x86-64":
                raise ValueError("expected one AMD64 COFF object")
            coff = True
            continue
        label = LABEL.match(current)
        if label or current.startswith("Disassembly of section "):
            if table is not None:
                # A bogus instruction decoded from data can straddle the next symbol.
                if label:
                    del data[int(label[1], 16) - table :]
                check_tables(table, data, references, starts)
                data.clear()
                table = None
            if label:
                owner = label[2]
            else:
                section += 1
                owner = current.strip()
                starts.clear()
                references.clear()
            continue
        match = INSTRUCTION.match(current)
        if not match or not coff or not section:
            raise ValueError(f"unrecognized disassembly: {current.strip()}")
        pc = int(match[1], 16)
        raw, asm = match[2], match[3].partition("#")[0].strip()
        relocated = bool(RELOCATION.match(line))
        if relocated:
            line = next(lines, "")
        if pc in references and table is None:
            table = pc
        if table is not None:
            if relocated:
                raise ValueError(f"unexpected relocation in jump table at 0x{pc:x}")
            data.extend(bytes.fromhex(raw))
            continue
        if asm.startswith(("<unknown>", "(bad)")):
            raise ValueError(f"undecoded instruction in {owner} at 0x{pc:x}")
        if pc >= len(starts) + 65536:
            raise ValueError(f"unexpected disassembly gap at 0x{pc:x}")
        if pc >= len(starts):
            starts.extend(bytes(65536))
        starts[pc] = 1
        if not relocated and (lea := RIP_LEA.match(asm)):
            target = pc + len(bytes.fromhex(raw)) + int(lea[1], 0)
            if target % 4 == 0:
                references.add(target)
        yield section, owner, pc, asm, relocated
    if table is not None:
        check_tables(table, data, references, starts)


def scan(lines):
    """After stack teardown starts only register pops and the exit may follow.

    Scan forward so an unexpected instruction cannot hide the start of the
    epilogue. Keep the state across local labels. A tail jump ends it too.
    """
    instructions = returns = teardowns = 0
    pending = saved_stack = previous = None
    swapped = False
    saved_tib = []
    errors = []
    for section, owner, pc, asm, relocated in disassembly(lines):
        if previous != (section, owner):
            if pending and previous[0] != section:
                errors.append(f"{pending}: missing exit")
                pending = None
            previous = section, owner
            saved_stack = None
            swapped = False
            saved_tib.clear()
        instructions += 1
        if asm.startswith(("retq", "rep")) and RET.fullmatch(asm):
            returns += 1
            pending = None
            continue
        # Crystal's naked context switch transfers to another stack and
        # restores the thread information block. Require paired GS slots
        # in reverse order. Never exclude the symbol or its other code.
        if "%gs:" in asm and (slot := TIB.fullmatch(asm)):
            saved_tib.append(slot[1])
        if "%rsp" in asm and asm.startswith("movq"):
            if store := SAVE_STACK.fullmatch(asm):
                saved_stack = store[1]
            elif saved_stack and (load := LOAD_STACK.fullmatch(asm)):
                swapped = load[1] != saved_stack
        pop = asm.startswith("popq") and POP.fullmatch(asm)
        if pending:
            if pop:
                continue
            if swapped and saved_tib and asm.split() == ["popq", saved_tib[-1]]:
                saved_tib.pop()
                continue
            # COFF direct tail calls carry a relocation. A local branch
            # must not hide more code between the adjustment and return.
            if not ((relocated and re.match(r"jmpq?\s+0x", asm)) or INDIRECT.fullmatch(asm)):
                errors.append(f"{pending}: 0x{pc:x} {asm}")
            pending = None
            continue
        if pop or ("%rsp" in asm and ADJUST.fullmatch(asm)):
            teardowns += 1
            pending = f"{owner} at 0x{pc:x}"
            if "(%rsp)" in asm:
                errors.append(f"{pending}: use add for an RSP-relative deallocation")
        elif asm.startswith(("leave", "popq", "popw")) or (
            asm.endswith(", %rsp") and asm.startswith(("addq", "leaq", "movq")) and not swapped
        ):
            errors.append(f"{owner} at 0x{pc:x}: unexpected stack restore {asm}")
    if pending:
        errors.append(f"{pending}: missing exit")
    if not instructions:
        raise ValueError("expected disassembled x64 COFF code")
    return instructions, returns, teardowns, errors


def inspect(path, objdump):
    cmd = [objdump, "-dr", "--disassemble-zeroes", path]
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True, errors="replace") as proc:
        try:
            counts = scan(proc.stdout)
        finally:
            proc.stdout.close()
        if proc.wait():
            raise ValueError(f"{objdump} failed on {path}")
    instructions, returns, teardowns, errors = counts
    for reason in errors:
        print(re.sub(r"\.([A-F0-9]{2})\.", lambda m: chr(int(m[1], 16)), reason))
    print(
        f"{path.name}: {instructions} instructions, {returns} returns, "
        f"{teardowns} teardown sequences, {len(errors)} violations",
        flush=True,
    )
    return counts


def build(folder, compiler, debug):
    specs = sorted((ROOT / "spec").rglob("*_spec.cr"))
    if not specs:
        raise ValueError("no spec consumers")
    source = folder / "consumers.cr"
    source.write_text(
        "".join(f'require "{p.relative_to(ROOT).with_suffix("").as_posix()}"\n' for p in specs)
    )
    env = dict(os.environ, CRYSTAL_CACHE_DIR=str(folder / "cache"))
    path = subprocess.check_output([compiler, "env", "CRYSTAL_PATH"], text=True).strip()
    env["CRYSTAL_PATH"] = str(ROOT) + os.pathsep + path
    cmd = [
        compiler,
        "build",
        source,
        "--target=x86_64-pc-windows-msvc",
        "--cross-compile",
        "--single-module",
        "--no-debug",
        "-o",
        "suite",
    ]
    if not debug:
        cmd.append("--release")
    print(f"Compiling {len(specs)} specs for Win64", flush=True)
    subprocess.run(cmd, cwd=folder, env=env, check=True, stdout=subprocess.DEVNULL)
    return folder / "suite.obj"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("objects", nargs="*", type=Path)
    parser.add_argument("--crystal", default="crystal")
    parser.add_argument("--objdump", default=os.getenv("LLVM_OBJDUMP", "llvm-objdump"))
    parser.add_argument("--debug", action="store_true", help="build the unoptimized suite")
    args = parser.parse_args()
    if args.objects:
        errors = sum(len(inspect(obj, args.objdump)[-1]) for obj in args.objects)
    else:
        with TemporaryDirectory(prefix="simd-win64-") as directory:
            obj = build(Path(directory), args.crystal, args.debug)
            _, returns, teardowns, problems = inspect(obj, args.objdump)
            if not returns or not teardowns:
                raise ValueError("missing suite epilogues")
            errors = len(problems)
    if errors:
        raise SystemExit(f"{errors} Win64 epilogue violations")


if __name__ == "__main__":
    main()
