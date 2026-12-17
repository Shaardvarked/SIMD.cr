"""Bind the standalone direct launcher to its COFF inputs before use and replay."""
from pathlib import Path
import struct
import sys

import iced_x86 as ix

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import calibration
from w1a_binary import EXECUTE, WRITE, i32, read_coff, require, span
from w1a_map import unique


def _text(path, entry):
    sec = unique((s for s in read_coff(path) if s.flags & EXECUTE and s.size), path.name + " text")
    public = [(s.name, s.offset) for s in sec.symbols if s.storage == 2]
    require(sec.name == ".text" and all(s.function for s in sec.symbols)
            and public == [(entry, 0)] and 0 in sec.frames, "launcher text ownership " + entry)
    return sec


def _tables(sec, shim, fixtures):
    """Reconstruct the two shim.h arrays independently of the compiler and linker."""
    symbols = {s.name: s for s in shim.symbols}
    require(all(n in symbols for n in fixtures), "missing launcher fixture")
    rows = b"".join(struct.pack("<II", s.offset, s.limit() - s.offset)
                    for s in (symbols[n] for n in fixtures))
    for name, expected in (("expected", shim.data), ("fixtures", rows)):
        ref = unique({s for _, s in sec.relocs.values() if s.name == name}, "launcher " + name)
        data = ref.section
        require(data and data.name == ".rdata" and not data.flags & (EXECUTE | WRITE)
                and not data.relocs and span(data.data, ref.offset, len(expected)) == expected,
                "launcher table " + name)


def _references(image, public, sec):
    """Use the direct link's static map too, including for writable storage.

    bind() checks a consistent placement for every reference to a section.
    An entire BSS contribution has no literal bytes to anchor its placement.
    Check a field for each named destination against the owning MAP row.
    """
    base = public.address(unique((s for s in sec.symbols if s.storage == 2), "launcher entry"))
    targets = {dest: (at, kind) for at, (kind, dest) in sec.relocs.items()}
    for dest, (at, kind) in targets.items():
        if dest.section is not None:
            linked = image.read(base + at, 4, code=True)
            rva = base + at + kind + i32(linked, 0) - i32(sec.data, at)
            require(public.address(dest) == rva, "launcher placement " + dest.name)
        elif dest.name.startswith("__imp_"):
            slot, _ = public.public_row(dest.name)
            require(image.import_name(slot)[1] == dest.name[6:], "launcher import " + dest.name)


def _measurement(image, public, locations):
    """The launcher takes its own MXCSR_MASK sample, separate from both drivers."""
    start, end = locations["main"]["start"], locations["main"]["end"]
    ops = list(ix.Decoder(64, image.read(start, end - start, code=True), ip=start))
    require(all(not op.is_invalid for op in ops), "invalid launcher instruction")
    pos = unique((i for i, op in enumerate(ops) if op.mnemonic == ix.Mnemonic.FXSAVE64),
                 "launcher FXSAVE64")
    save = ops[pos]
    require(save.memory_base == ix.Register.RSP and save.memory_index == ix.Register.NONE
            and save.memory_displacement % 16 == 0 and pos + 1 < len(ops), "launcher save area")
    load = ops[pos+1]
    require(load.mnemonic == ix.Mnemonic.MOV and load.op1_kind == ix.OpKind.MEMORY
            and load.memory_base == ix.Register.RSP and load.memory_index == ix.Register.NONE
            and load.memory_displacement == save.memory_displacement + 28
            and ix.MemorySizeExt.size(load.memory_size) == 4, "launcher MXCSR_MASK load")
    calls = [(op.ip, op.near_branch_target) for op in ops if op.mnemonic == ix.Mnemonic.CALL
             and op.op0_kind == ix.OpKind.NEAR_BRANCH64]
    if "w4_identify" in locations:
        first = unique((at for at, target in calls if target == locations["w4_identify"]["start"]),
                       "launcher identification call")
        require(first < save.ip, "late launcher identification")
    for name in ("w4_sample", "w4_observe", "w4_sequence"):
        rva, _ = public.public_row(name)
        sites = [at for at, target in calls if target == rva]
        require(sites and min(sites) > load.ip, "launcher calls " + name)


def verify(root, image, public, shim, fixtures):
    sections = {"direct": _text(root / "direct.obj", "main")}
    # The original offline captures predate the separate identity object.
    identity = root / "identity.obj"
    references = {s.name for _, s in sections["direct"].relocs.values()}
    require(identity.is_file() == ("w4_identify" in references), "launcher identity object")
    if "w4_identify" in references:
        sections["identity"] = _text(identity, "w4_identify")
    _tables(sections["direct"], shim, fixtures)
    locations, _ = calibration.bind(image, public, sections)
    for sec in sections.values():
        _references(image, public, sec)
    _measurement(image, public, locations)
    return {name: locations[name]["start"] for name in ("main", "w4_identify") if name in locations}
