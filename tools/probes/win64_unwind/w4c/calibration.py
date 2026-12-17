"""Predict only standalone calibration frames, before any Windows observation."""
from pathlib import Path
import sys
from types import SimpleNamespace

import iced_x86 as ix

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "w4b"), str(HERE.parent)]
import layout
import helper_imports
import w1c_frames as frames
from image_reloc import check_relocations
from inventory import decode, digest, encode, require
from w1a_binary import EXECUTE, WRITE, Image, PublicMap, read_coff
from w1a_map import unwind_record
from w1b_frame import Frame, LABEL, NONVOL, analyze
from w1b_graph import Graph

# Gate B's three assembly inputs. Reassemble the checked-in sources using
# clang --target=x86_64-pc-windows-msvc -c and apply _shape to each .text.
# Unlike an object digest these include no timestamps or ancillary sections.
ASSEMBLY = {
    "w1c_controls": "bf5fc49b3a8694e59fdeac3b69d84a5ecfa5fd76795e18bc3be33b434409cd87",
    "calibration": "322452518ec1489ccc2ddf8b4a962d8401242e287f4dcd0dee102ea628ce0749",
    "abi_shim": "510dd024064ce3b8d545a94839027f5c771555b45795b0fd5f8da809e4fbf83b",
}
# Identical across all 14 approved helper-predictions.json tables after
# projecting each of the eight cases onto "cases" and "saves" without RVAs.
ASSIGNMENT = "1de7e26334cb3dd37afdb42e0d994b4cc3f7b54221470814a580c53729d30991"
# The same tables' "legacy" member, in the canonical JSON file format.
LEGACY = "bb9a4e94834c99d5c69a6f2340f3758afda1bea5718437c55d554b06524a18ac"
SHIMS = ("w4_sequence", "w4_status")


def _shape(sec):
    shape = [sec.data.hex(), sorted((sym.offset, sym.name) for sym in sec.symbols),
             sorted((field, kind, dest.name) for field, (kind, dest) in sec.relocs.items()),
             sorted((pos, end, unwind_record(info.data[off:])[0].hex())
                    for pos, (end, info, off) in sec.frames.items())]
    return digest(encode(shape))


def _text(path):
    sections = [s for s in read_coff(path) if s.flags & EXECUTE and s.size]
    require(len(sections) == 1 and sections[0].name == ".text", "unexpected executable sections")
    sec, = sections
    require(sec.symbols and all(sym.function for sym in sec.symbols)
            and min(s.offset for s in sec.symbols) == 0, "incomplete text ownership")
    public = {s.name for s in sec.symbols if s.storage == 2}
    if path.stem in ASSEMBLY:
        require(len(public) == len(sec.symbols) and _shape(sec) == ASSEMBLY[path.stem],
                "unreviewed assembly " + path.name)
    else:
        entry = "main" if path.stem == "observer" else "w1a_start"
        require(public == {entry}, "unexpected observer exports")
    return sec


def bind(image, public, sections):
    """Verify each complete text contribution including edges into other objects."""
    bases = {s: layout._placed(image, public, s, s.path.name) for s in sections.values()}
    locations, live = {}, {}
    spans = sorted((base, base + s.size) for s, base in bases.items())
    require(all(a[1] <= b[0] for a, b in zip(spans, spans[1:])), "overlapping observer code")
    for sec in sections.values():
        base = bases[sec]
        linked = image.read(base, sec.size, code=True)
        live[base, "code"] = linked
        checked = 0
        for sym in sec.symbols:
            require(sym.name not in locations, "duplicate observer function")
            row = layout._body(public, bases, sym)
            checked += row["relocations"]
            start, end = row["start"], row["start"] + row["length"]
            loc = dict(start=start, end=end, unwind=None)
            if sym.offset in sec.frames:
                _, info, offset = sec.frames[sym.offset]
                require(not info.relocs, "unexpected unwind relocation")
                record, _ = unwind_record(info.data[offset:])
                _, unwind, pdata = image.frames[start]
                live[unwind, "xdata"] = record
                live[pdata, "pdata"] = image.read(pdata, 12)
                loc.update(unwind=unwind, pdata=pdata)
            locations[sym.name] = loc
        require(checked == len(sec.relocs), "unchecked observer relocation")
        # _body compares each function up to its runtime end. Include gaps
        # and trailing alignment too. Only verified COFF fields may change.
        normalized = bytearray(linked)
        for field in sec.relocs:
            normalized[field:field+4] = sec.data[field:field+4]
        require(normalized == sec.data, "changed observer text")
        actual = {a for a, (end, _, _) in image.frames.items() if end > base and a < base + sec.size}
        require(actual == {base + off for off in sec.frames}, "unexpected runtime ranges")
    # _body also resolves local C data contributions via RIP-relative
    # references. Compare all immutable literals again after loading.
    for sec, base in bases.items():
        if not sec.flags & (EXECUTE | WRITE):
            require(sec.data and not sec.relocs, "unsupported observer literal")
            live[base, "literal"] = sec.data
    check_relocations(image, [(a, k, len(v)) for (a, k), v in live.items()])
    helper_imports.verify(public, {s: bases[s] for s in sections.values()}, startup=False)
    return locations, [[a, k, v.hex()] for (a, k), v in sorted(live.items())]


def _calibration(sym, index):
    graph = Graph(sym)
    frame = Frame(graph)
    saves = {LABEL[r]: at for r, at in frame.saves.items()}
    offsets = frames.save_offsets(dict(frame=frame.info, saves=saves))
    rows = []
    for pc, state, kind, wrong, *_ in analyze(graph, index)["cases"]:
        at = pc - graph.start
        active = sorted(r for r, slot in saves.items() if offsets[r] <= at and -slot <= state.depth)
        rows.append([at, kind, state.depth, active, sorted(LABEL[r] for r in state.dirty),
                     0, list(wrong)])
    return dict(cases=rows, saves=saves)


def _shim(sym):
    """The frozen shim restores all XMM values via FXRSTOR before teardown.
    Its indirect call has a 48-byte outbound area only at the post-call PC.
    """
    sec = sym.section
    frame_record = sec.frames[sym.offset]
    ops = list(ix.Decoder(64, sec.data[sym.offset:frame_record[0]]))
    frame = Frame(SimpleNamespace(frame=frame_record, start=0, ins={i.ip:i for i in ops}, calls={}))
    require(frame.depth == 856 and set(frame.saves) == NONVOL, "shim frame")
    saves = {LABEL[r]: at for r, at in frame.saves.items()}
    offsets = frames.save_offsets(dict(frame=frame.info, saves=saves))
    depth, dirty, rows = 0, set(), []
    for op in ops:
        active = sorted(r for r, slot in saves.items() if offsets[r] <= op.ip and -slot <= depth)
        require(dirty.issubset(active), "shim dirty register without live slot")
        rows.append([op.ip, "instruction", depth, active, sorted(dirty), 0, []])
        if op.mnemonic == ix.Mnemonic.PUSH:
            depth += 8
        elif op.mnemonic == ix.Mnemonic.SUB and op.op0_register == ix.Register.RSP:
            depth += frame.alloc
        elif op.mnemonic in (ix.Mnemonic.MOV, ix.Mnemonic.MOVDQU) and op.memory_base == ix.Register.R8:
            dirty.add(LABEL[ix.RegisterExt.full_register(op.op0_register)])
        elif op.flow_control == ix.FlowControl.INDIRECT_CALL:
            require(dirty == set(frames.REGS) and min(saves.values()) + depth >= 48,
                    "incomplete shim call")
            rows.append([op.next_ip, "post-call", depth, active, sorted(dirty), 48, []])
        elif op.mnemonic == ix.Mnemonic.FXRSTOR64:
            dirty.difference_update(frames.REGS[8:])
        elif op.mnemonic == ix.Mnemonic.ADD and op.op0_register == ix.Register.RSP:
            depth -= frame.alloc
        elif op.mnemonic == ix.Mnemonic.POP:
            depth -= 8
            dirty.remove(LABEL[op.op0_register])
    require(not depth and not dirty, "unfinished shim")
    return dict(cases=rows, saves=saves)


def _batches(proof):
    cases = proof["cases"]
    require(digest(encode(cases).removesuffix(b"\n")) == ASSIGNMENT, "changed Gate B states")
    require(digest(encode(proof["legacy"])) == LEGACY, "changed Gate B comparators")
    seal = digest(encode(proof))
    batch = frames.Batch(seal, fixtures=True)
    for name, record in sorted(cases.items()):
        loc = proof["locations"][name]
        for pc, kind, depth, live, dirty, extent, wrong in record["cases"]:
            slots = {r:-record["saves"][r] for r in live}
            prefix = encode([seal, name, pc, kind]).removesuffix(b"\n")
            code = batch.append(prefix, loc, loc["start"] + pc, depth, slots, dirty, extent,
                                frames.mask(wrong, frames.FIELDS), kind=kind)
            batch.labels[code] = [name, pc, kind]
    _, legacy = frames.batches(dict(bodies={}, fixtures=proof["fixtures"]), seal)
    require(len(batch.expected) == 290 and batch.counts["post-call"] == 2
            and sum(bool(m) for m in batch.expected.values()) == 3
            and len(legacy.expected) == 41, "incomplete fixture batches")
    return {"calibration": batch, "legacy": legacy}


def predict(root: Path):
    exe, mp = root / "observer.exe", root / "observer.map"
    image = Image(exe)
    sections = {key: _text(root / (key + ".obj")) for key in (*ASSEMBLY, "observer")}
    reader = root / "w1a_check.obj"
    inputs = read_coff(reader)
    if sum(bool(s.flags & EXECUTE and s.size) for s in inputs) > 1:
        sections.update(layout.stdio_sections(inputs))
    else:
        sections["w1a_check"] = _text(reader)
    locations, live = bind(image, PublicMap(mp, image), sections)
    proof = dict(schema="w4-standalone-calibration-1", image=digest(image.data),
                 map=digest(mp.read_bytes()), objects={s.path.name:digest(s.path.read_bytes())
                                                       for s in sections.values()},
                 live=live, **assignments(sections, locations))
    return proof, _batches(proof)


def assignments(sections, locations):
    """Apply the same control inventory to standalone and embedded fixtures."""
    index = {sym.name:sym for s in sections.values() for sym in s.symbols}
    cases = {s.name:_calibration(s, index) for s in sections["calibration"].symbols}
    cases.update({name:_shim(index[name]) for name in SHIMS})
    return dict(locations=locations, cases=cases,
                fixtures={k:locations["w1c_" + k] for k in frames.FIXTURES},
                legacy=decode(encode(frames.controls())))
