"""Verify paired companion ownership and derive a layout for independent review.

A compiled diagnostic has Windows EH/CRT and callback paths beyond the
ordinary consumers. Only a reviewed layout may reach the launch boundary.
"""
from pathlib import Path

import iced_x86 as ix

import calibration
from image_reloc import check_relocations
from inventory import digest, encode, require
import layout
from w1a_binary import EXECUTE, PublicMap, i32, read_coff, span
from w1b_graph import decode, padding

WIDEN = "*W4Widen::sample<"
REDUCE = "*W4Prerequisite@W4Prerequisite::observe<"
INVOKE = "*W4Prerequisite@W4Prerequisite::invoke<"
CONVERT = "*SIMD::HalfFloatDetail::fp16_to_f32_vcvtph2ps"
TAIL = "<UInt16>:Float32"


def _mapped(public, bases, sym, ranges):
    """Check all code and relocation bytes with independent bases in the image."""
    section = sym.section
    start = bases[section] + sym.offset
    image = public.image
    frame = section.frames.get(sym.offset)
    unwind = b""
    if frame:
        end, info, pos = frame
        require(start in image.frames, "missing companion frame")
        stop, record, pdata = image.frames[start]
        # The handler records carry a separate EH descriptor. Check the
        # contiguous unwind slots here, keep the EH review separate.
        flag, _, slots, _ = span(info.data, pos, 4)
        require(flag in (1, 0x19), "unknown companion unwind flags")
        unwind = span(info.data, pos, 4+4*((slots+1)//2))
        require(record % 4 == 0 and stop == start+end-sym.offset
                and image.read(record, len(unwind)) == unwind, "companion unwind program")
        ranges.extend(((record, "xdata", len(unwind)), (pdata, "pdata", 12)))
    else:
        end = sym.limit()
        require(start not in image.frames, "unexpected companion leaf frame")
    require(sym.offset < end <= sym.limit(), "overlapping companion functions")
    code = section.data[sym.offset:end]
    ranges.append((start, "code", len(code)))
    linked = bytearray(image.read(start, len(code), code=True))
    relocs = []
    for offset, (kind, dest) in sorted(section.relocs.items()):
        if not sym.offset <= offset < end:
            continue
        at = offset-sym.offset
        require(4 <= kind <= 9 and offset+4 <= end and (not relocs or relocs[-1][0]+4 <= at),
                "companion relocation ownership")
        addend = i32(code, at)
        rva = start+at+kind+i32(linked, at)-addend
        if dest.section and dest.section.flags & EXECUTE and dest.section not in bases:
            bases[dest.section] = layout._placed(image, public, dest.section, dest.section.path.name)
        layout._reference(public, bases, dest, rva)
        linked[at:at+4] = code[at:at+4]
        relocs.append([at, kind, dest.name, addend])
    require(linked == code, "companion code changed")
    return dict(rva=start, size=len(code), shape=digest(encode([digest(code), relocs, unwind.hex()])))


def _conversion(ops, side):
    conversions = [op for op in ops if op.mnemonic == ix.Mnemonic.VCVTPH2PS]
    kind = ix.EncodingKind.VEX if side == "H0" else ix.EncodingKind.EVEX
    require(len(conversions) == 1 and conversions[0].encoding == kind
            and not conversions[0].suppress_all_exceptions and conversions[0].op_mask == ix.Register.NONE,
            "direct observer conversion")
    return conversions[0].ip


def _window(sym, ops, lower, upper):
    calls = []
    for op in ops:
        if not lower < op.ip < upper or op.mnemonic != ix.Mnemonic.CALL:
            continue
        field = sym.offset + op.next_ip - 4
        require(op.code == ix.Code.CALL_REL32_64 and field in sym.section.relocs
                and sym.section.relocs[field][0] == 4 and not i32(sym.section.data, field),
                "unresolved sample call")
        target = decode(sym.section.relocs[field][1].name)
        # In unoptimized modes LLVM lays the rejection path between the samples.
        if target != "*raise<String>:NoReturn":
            calls.append(target)
    return calls


def _outlined(target, side):
    section, start = target.section, target.offset
    frame = section.frames.get(start)
    end = frame[0] if frame else target.limit()
    require(start < end <= target.limit(), "outlined conversion extent")
    ops = list(ix.Decoder(64, section.data[start:end]))
    require(all(not op.is_invalid and op.mnemonic != ix.Mnemonic.CALL for op in ops),
            "outlined conversion body")
    _conversion(ops, side)
    if not frame:
        # M2/M3 materialize a Win64 leaf. Keep the aligned tail separate
        # from the four actual instructions. No calls, spills or extra exits.
        require(len(ops) >= 4 and not any(start <= f < end for f in section.relocs)
                and section.data[start:start+7] == bytes.fromhex("0fb7c1 c5f96ec0")  # movzx eax,cx / vmovd xmm0,eax
                and ops[2].mnemonic == ix.Mnemonic.VCVTPH2PS
                and ops[2].op0_register == ops[2].op1_register == ix.Register.XMM0
                and ops[3].code == ix.Code.RETNQ and all(padding(op) for op in ops[4:]),
                "unexpected outlined conversion leaf")


def _status(sym, side, symbols=None):
    """Locate the actual samples, including disclosed out-of-line helper calls."""
    sec = sym.section
    end = sec.frames[sym.offset][0]
    ops = list(ix.Decoder(64, sec.data[sym.offset:end]))
    require(ops and all(not op.is_invalid for op in ops), "invalid companion observer")
    reads = [op.ip for op in ops if op.mnemonic == ix.Mnemonic.STMXCSR]
    writes = [op.ip for op in ops if op.mnemonic == ix.Mnemonic.LDMXCSR]
    conversions = [op for op in ops if op.mnemonic == ix.Mnemonic.VCVTPH2PS]
    if decode(sym.name).startswith(WIDEN):
        require(len(reads) == 2 and len(writes) == 1 and writes[0] < reads[0] < reads[1],
                "direct observer sample order")
        calls = _window(sym, ops, *reads)
        if conversions:
            require(not calls and reads[0] < _conversion(ops, side) < reads[1],
                    "direct observer conversion interval")
        else:
            expected = CONVERT + ("" if side == "H0" else "_evex") + TAIL
            require(calls == [expected] and symbols and expected in symbols,
                    "missing or wrong outlined conversion")
            _outlined(symbols[expected], side)
    else:
        require(len(reads) == 3 and len(writes) == 2
                and reads[0] < writes[0] < reads[1] < reads[2] < writes[1],
                "reduction observer sample order")
        calls = _window(sym, ops, *reads[1:])
        require(len(calls) == 1 and calls[0].startswith(INVOKE), "reduction sample call")
    return dict(reads=reads, writes=writes, conversions=[op.ip for op in conversions])


def verify(folder, image, objects, side):
    public = PublicMap(folder/"probe.map", image, include_static=True)
    bases, symbols, ranges = {}, {}, []
    helper = None
    for owner, path in objects:
        for sec in read_coff(path):
            if not (sec.flags & EXECUTE and sec.size):
                continue
            sec.path = Path(owner)
            if owner == "identity.obj":
                require(helper is None and [s.name for s in sec.symbols if s.storage == 2] == ["w4_pair_identity"],
                        "unexpected pair identity helper")
                helper = sec
                continue
            for sym in sec.symbols:
                name = decode(sym.name)
                if sym.function and name.startswith(("*W4Widen::", "*W4Prerequisite@", CONVERT,
                                                      "*SIMD::FP16::dot_f32", "*SIMD::FP16::l2_squared_f32")):
                    require(name not in symbols, "duplicate companion observer")
                    symbols[name] = sym
                    if sec not in bases:
                        bases[sec] = layout._placed(image, public, sec, owner)
    require(helper is not None, "missing pair identity helper")
    calibration.bind(image, public, {"identity":helper})
    samples = {}
    for prefix in (WIDEN, REDUCE, INVOKE):
        matches = [s for name, s in symbols.items() if name.startswith(prefix)]
        require(len(matches) == 1, "missing companion path "+prefix)
        if prefix != INVOKE:
            samples[prefix] = _status(matches[0], side, symbols)
    bodies = {name:_mapped(public, bases, sym, ranges) for name,sym in symbols.items()}
    check_relocations(image, ranges)
    shapes = {name:row["shape"] for name,row in bodies.items()}
    return dict(bodies=bodies, samples=samples, fingerprint=digest(encode([shapes, samples])))
