"""Bind the frozen H1 LLVM 23 body inventory to both retained MSVC images.

Run after controls.replay has authenticated the jobs, archive and layout review.
This is an offline comparison. Landing on a named callee or writable object
does not prove the callee's behavior or the object's runtime contents.
"""
from bisect import bisect_left
from collections import Counter, defaultdict
import csv
from pathlib import Path, PureWindowsPath as Win
import re
import sys
from typing import NamedTuple

import iced_x86 as ix

sys.path.insert(0, str(Path(__file__).resolve().parent))
import layout
import positions
from image_reloc import check_relocations
from inventory import decode, digest, encode, require
from w1a_binary import EXECUTE, WRITE, Image, PublicMap, i32, read_coff, span
from w1a_map import unwind_record
from w1b_frame import Frame, NONVOL
from w1b_graph import Graph, decode as symbol_name, padding, writes


INVENTORY = "dfd4fa5b6b7aa8a1528cac945d95680d2aa8b33f4709afff7cf011c1544ea196"
KINDS = ("external_code", "mutable_data", "literal", "jump_table")


class Operand(NamedTuple):
    field: int
    name: str
    external: bool
    trailing: int
    offset: int | None
    kind: str
    content: bytes | tuple[int, ...] | None


class Body(NamedTuple):
    name: str
    storage: int
    code: bytes
    refs: tuple[Operand, ...]
    unwind: bytes


def _inventory(h1):
    raw = (h1/"inventory"/"w4-inventory.csv").read_bytes()
    require(digest(raw) == INVENTORY, "wrong frozen H1 inventory")
    modes = {m: {} for m in layout.MODES}
    for row in csv.DictReader(raw.decode().splitlines()):
        if row["compiler"] != "23" or row["mode"] not in modes:
            continue
        require((row["experiment"], row["side"]) == ("baseline", "H1"), "wrong frozen side")
        # One function may have multiple exit rows.
        entry = {k: row[k] for k in ("role", "object", "object_sha256", "section",
                                     "section_offset", "storage", "link_key")}
        rows = modes[row["mode"]]
        require(rows.setdefault(row["symbol"], entry) == entry, "inconsistent frozen body")
    for rows in modes.values():
        require({name for name,r in rows.items() if r["role"] in ("annotated", "root")}
                == layout.TARGETS, "frozen target set")
    return modes


def _symbols(path, owner, wanted, exports):
    found = {}
    for sec in read_coff(path):
        sec.path = Path(owner)  # PublicMap.address checks the recorded COFF basename.
        for sym in sec.symbols:
            if sym.storage == 2:
                exports[sym.name].append(sym)
            if sym.function and (name := symbol_name(sym.name)) in wanted:
                require(sec.flags & EXECUTE and name not in found, "ambiguous function "+name)
                found[name] = sym
    require(found.keys() == wanted, "missing function in "+owner)
    return found


def _definition(ref, exports):
    if ref.section:
        return ref
    matches = exports.get(ref.name, ())
    require(ref.storage == 2 and len(matches) == 1, "missing or ambiguous definition "+ref.name)
    return matches[0]


def _operand(graph, pc, field, ref, tables, exports):
    # Graph checks each field against its decoded operand and requires REL32.
    # A trailing immediate changes the hardware RIP base (e.g. TEST byte, imm8).
    op = graph.ins[pc]
    trailing = op.next_ip-field-4
    offset = i32(graph.section.data, field)+trailing
    head = (field-graph.start, ref.name, ref.section is None, trailing)
    if not op.is_ip_rel_memory_operand:
        require(not trailing and not offset, "unexpected transfer addend")
        return Operand(*head, 0, "code", None)
    dest = _definition(ref, exports)
    sec = dest.section
    at = dest.offset+offset
    if sec.name == ".bss":
        size = max(1, layout.ix.MemorySizeExt.size(op.memory_size))
        require(sec.flags & WRITE and dest.offset <= at < at+size <= dest.limit(),
                "mutable access outside object "+dest.name)
        return Operand(*head, offset, "mutable_data", None)
    require(sec.name == ".rdata", "unexpected data reference "+dest.name)
    # Private section offsets may move. Compare the complete accessed bytes
    # or every destination in the checked order, independent of placement.
    relative = None if ref.name == ".rdata" else offset
    if pc in tables:
        table = tables[pc]
        require(table.section is sec and at == table.offset, "wrong table reference")
        return Operand(*head, relative, "jump_table", tuple(t-graph.start for t in table.targets))
    return Operand(*head, relative, "literal", layout._literal(op, sec, at))


def _body(sym, exports):
    """Keep the relocation site, type, spelling and addend apart from the code bytes."""
    sec = sym.section
    frame = sec.frames.get(sym.offset)
    if frame:
        end, info, offset = frame
        unwind, _ = unwind_record(info.data[offset:])
    else:
        end, unwind = sym.limit(), b""
    require(sym.offset < end <= sym.limit() <= sec.size, "overlapping function "+sym.name)
    code = bytearray(span(sec.data, sym.offset, end-sym.offset))
    graph = Graph(sym)
    tables = {t.origin: t for t in graph.tables.values()}
    require({f for f in sec.relocs if sym.offset <= f < end} ==
            {f for f,_ in graph.relocations.values()}, "unclassified production relocation")
    refs = tuple(_operand(graph, pc, f, dest, tables, exports)
                 for pc,(f,dest) in graph.relocations.items())
    for ref in refs:
        code[ref.field:ref.field+4] = bytes(4)
    return Body(sym.name, sym.storage, bytes(code), refs, unwind)


def body_digest(body):
    refs = [[*ref[:-1], ref.content.hex() if isinstance(ref.content, bytes) else ref.content]
            for ref in body.refs]
    return digest(encode([body.name, body.storage, body.code.hex(), refs, body.unwind.hex()]))


def authenticate(facts, symbols, exports):
    """Require the projected COFF identity before using a body for PE comparison."""
    require(facts.keys() == symbols.keys(), "missing projected body")
    bodies = {}
    for name, symbol in symbols.items():
        body = _body(symbol, exports)
        require(body_digest(body) == facts[name]["body"], "COFF differs from projection "+name)
        bodies[name] = body
    return bodies


def _reference(base, rows):
    symbols, exports = {}, defaultdict(list)
    for owner in sorted({r["object"] for r in rows.values()}):
        wanted = {name for name,r in rows.items() if r["object"] == owner}
        files = [base/owner] if owner == "probe.obj" else list((base/"cache").glob("*/"+owner))
        require(len(files) == 1 and {digest(files[0].read_bytes())} ==
                {rows[n]["object_sha256"] for n in wanted}, "wrong frozen object "+owner)
        for name, sym in _symbols(files[0], owner, wanted, exports).items():
            row = rows[name]
            require((sym.section.index, sym.offset, sym.storage) ==
                    tuple(int(row[k]) for k in ("section", "section_offset", "storage")),
                    "wrong frozen symbol "+name)
            symbols[name] = sym
    return {name: _body(sym, exports) for name,sym in symbols.items()}


def _map(path, image, frozen):
    public = PublicMap(path, image, include_static=True)
    # LINK prints some Crystal type IDs with embedded spaces. Extend this
    # instance only, matching the exact expected name and preserving duplicates.
    names = {ref.name for b in frozen.values() for ref in b.refs if " " in ref.name}
    if names:
        raw = path.read_bytes()
        text = raw.decode("utf-16" if raw.startswith((b"\xff\xfe", b"\xfe\xff")) else "utf-8-sig")
        for name in names:
            pattern = (r"(?m)^[ \t]*([a-fA-F\d]{4}):([a-fA-F\d]{8})[ \t]+"+re.escape(name)+
                       r"[ \t]+([a-fA-F\d]{8,16})[ \t]+([^\r\n]+)")
            for index, offset, address, owner in re.findall(pattern, text):
                public.rows.setdefault(name, []).append((int(index,16), int(offset,16),
                                                        int(address,16)-image.base, owner.strip()))
    return public


def _objects(folder, inputs, rows, mode, public, frozen):
    selected = {}
    for name, row in rows.items():
        owner = row["object"]
        if owner == "probe.obj":
            owner = "_main.o0.obj" if mode == "S4" else "_main.o3.obj"
        selected.setdefault(owner, set()).add(name)
    # Multi-module external calls can name objects outside the frozen body
    # inventory. Require the destination COFF definition from the MAP owner.
    for body in frozen.values():
        for ref in body.refs:
            if ref.external:
                _, owner = public.public_row(ref.name)
                selected.setdefault(Win(re.sub(r"^(?:[fi]\s+)+", "", owner)).name, set())
    found, exports, seen = {}, defaultdict(list), set()
    for i, ref in enumerate(inputs):
        owner = Win(ref["path"]).name
        if owner in selected:
            require(owner not in seen, "duplicate COFF owner "+owner)
            seen.add(owner)
            path = folder/f"objects/{i:04d}.obj"
            layout._check(ref, path)
            symbols = _symbols(path, owner, selected[owner], exports)
            found.update(symbols)
    require(seen == selected.keys() and found.keys() == rows.keys(), "incomplete production objects")
    return found, exports


def _site(public, bases, ranges, dest, ref, target, start, offset):
    image = public.image
    sec = dest.section
    if ref.name != ".rdata":
        require(public.address(dest)+offset == target, "wrong named destination "+ref.name)
    else:
        require(sec.name == ".rdata" and dest.offset == 0, "invalid private reference")
    kind = "external_code" if ref.kind == "code" else ref.kind
    site = dict(field=ref.field, kind=kind, symbol=symbol_name(ref.name),
                owner=sec.path.name, rva=target)
    if kind == "external_code":
        require(dest.function and sec.flags & EXECUTE and dest.offset < sec.size, "bad callee")
        if sec not in bases:
            bases[sec] = layout._placed(image, public, sec, sec.path.name)
        require(bases[sec]+dest.offset == target, "wrong callee placement")
        return site
    layout._reference(public, bases, dest, target-offset)
    if kind == "mutable_data":
        return site
    if kind == "literal":
        data = image.read(target, len(ref.content))
        require(data == ref.content, "changed immutable production literal")
    else:
        data = image.read(target, 4*len(ref.content))
        require(all(target+i32(data,4*i) == start+delta for i,delta in enumerate(ref.content)),
                "wrong production jump table")
    ranges.append((target, kind, len(data)))
    return dict(**site, size=len(data), sha256=digest(data))


def _entry_boundary(data, base, end, section=None):
    """Decode from the preceding frame end or text start, in COFF offsets or PE RVAs."""
    entry = base + len(data)
    last = None
    decoder = ix.Decoder(64, data, ip=base)
    for op in decoder:
        require(not op.is_invalid, "broken external instruction boundary")
        if not padding(op):
            last = op.mnemonic
        if op.flow_control not in (ix.FlowControl.CONDITIONAL_BRANCH, ix.FlowControl.UNCONDITIONAL_BRANCH):
            continue
        target = op.near_branch_target
        if section is not None:
            offsets = decoder.get_constant_offsets(op)
            field = op.ip + offsets.immediate_offset
            if field in section.relocs:
                kind, dest = section.relocs[field]
                require(kind == 4 and offsets.immediate_size == 4, "unexpected external branch relocation")
                # The COFF field is an addend. Other contributions resolve in the PE pass.
                if dest.section is not section:
                    continue
                target = dest.offset + i32(section.data, field)
        # A preceding leaf may tail-jump to the exact entry. An earlier RET
        # or alignment gap does not rule out a branch into the claimed body.
        if entry <= target < end:
            require(target == entry and op.flow_control == ix.FlowControl.UNCONDITIONAL_BRANCH,
                    "branch into external body")
    require(last in (None, ix.Mnemonic.RET, ix.Mnemonic.JMP), "fallthrough into external entry")


def _external_body(public, graph, start, bases, exports, ranges):
    """Bind every instruction used by incoming() and reads_argument().

    The callees' own transfers end at their named destinations. Only bodies
    consulted by the recovery walk require another full code comparison.
    """
    sec = graph.section
    linked = bytearray(public.image.read(start, len(graph.raw), code=True))
    tables = {t.origin: t for t in graph.tables.values()}
    for pc, (field, sym) in graph.relocations.items():
        pos = field-graph.start
        ref = _operand(graph, pc, field, sym, tables, exports)
        target = start+pos+4+ref.trailing+i32(linked, pos)
        if ref.kind == "code":
            # Graph requires a zero addend. Bind local targets to their
            # contribution and external symbols (including CRT calls) to MAP.
            layout._reference(public, bases, sym, target)
            public.image.section(target, 1, code=True)
        else:
            offset = i32(sec.data, field)+ref.trailing
            _site(public, bases, ranges, _definition(sym, exports), ref, target, start, offset)
        linked[pos:pos+4] = graph.raw[pos:pos+4]
    require(linked == graph.raw, "changed external body "+graph.name)


def _external_entry(public, frames, dest, start, ranges, bases, exports):
    """Prove the landing and the call contract once per definition."""
    image = public.image
    sec, at = dest.section, dest.offset
    j = bisect_left(frames, start)
    anchor = image.section(start, 1, code=True).rva
    if j:
        anchor = max(anchor, image.frames[frames[j-1]][0])
    before = max((v[0] for k,v in sec.frames.items() if k < at), default=0)
    require(anchor <= start and before <= at, "external entry inside runtime function")
    end, record = layout._unwind(image, dest, start)
    require(at < end <= dest.limit() <= sec.size and
            not any(at < k < end for k in sec.frames), "overlapping external function")
    if not record:
        require(j == len(frames) or start+end-at <= frames[j], "external leaf overlaps runtime frame")

    if anchor < start:
        _entry_boundary(image.read(anchor, start-anchor, code=True), anchor, start+end-at)
    _entry_boundary(sec.data[before:at], before, end, sec)
    graph = Graph(dest)
    frame = Frame(graph)
    require(not padding(graph.ins[at]), "external entry in padding")
    if record:
        _, xdata, pdata = image.frames[start]
        ranges.extend(((xdata, "external xdata", len(record)), (pdata, "external pdata", 12)))
        size = frame.prologue
    else:
        # Current unframed helpers are self-contained. Require a fresh review
        # for a relocated leaf or a helper requiring stack or register saves.
        require(all(op.mnemonic == ix.Mnemonic.RET or
                    not writes(op) & (NONVOL | {ix.Register.RSP}) for op in graph.reached),
                "external leaf writes saved state")
        size = end-at
    require(not any(pc < at+size for pc in graph.relocations) and
            image.read(start, size, code=True) == graph.raw[:size], "wrong external entry code")
    if record:
        _external_body(public, graph, start, bases, exports, ranges)
    ranges.append((start, "external code", end-at))


def _bind(public, sym, frozen, start, addresses, exports, bases, ranges, callees):
    image = public.image
    require(_body(sym, exports) == frozen, "COFF differs from H1 "+sym.name)
    end, record = layout._unwind(image, sym, start)
    require(record == frozen.unwind and end-sym.offset == len(frozen.code), "wrong linked extent")
    linked = bytearray(image.read(start, len(frozen.code), code=True))
    internal = 0
    sites = []
    for ref in frozen.refs:
        pos = ref.field
        name = symbol_name(ref.name)
        target = start+pos+4+ref.trailing+i32(linked, pos)
        if name in addresses:
            require(ref.kind == "code" and target == addresses[name], "wrong internal destination "+name)
            internal += 1
        else:
            field = sym.offset+pos
            dest = _definition(sym.section.relocs[field][1], exports)
            offset = i32(sym.section.data, field)+ref.trailing
            sites.append(_site(public, bases, ranges, dest, ref, target, start, offset))
            if ref.kind == "code":
                callees[dest] = target
        linked[pos:pos+4] = bytes(4)
    require(linked == frozen.code, "changed linked production code "+sym.name)
    return dict(start=start, length=len(frozen.code), framed=bool(record), internal=internal,
                outside=len(sites), sites=sites,
                unresolved=sum(s["kind"] in ("external_code", "mutable_data") for s in sites))


def _inspect(public, symbols, frozen, reviewed, exports, *, ranges=None):
    image = public.image
    bases = {s: layout._placed(image, public, s, s.path.name)
             for s in {sym.section for sym in symbols.values()}}
    addresses = {name: public.address(sym) for name,sym in symbols.items()}
    require(addresses.keys() == frozen.keys(), "wrong production scope")
    require({s for s in public.rows if symbol_name(s) in frozen} == {b.name for b in frozen.values()},
            "ambiguous production map names")
    frames = sorted(image.frames)
    records, callees = {}, {}
    if ranges is None:
        ranges = []
    last = 0
    for name, start in sorted(addresses.items(), key=lambda entry: entry[1]):
        sym = symbols[name]
        require(start >= last and bases[sym.section]+sym.offset == start,
                "overlapping or misplaced function "+name)
        row = _bind(public, sym, frozen[name], start, addresses, exports, bases, ranges, callees)
        last = start + row["length"]
        ranges.append((start, "code", row["length"]))
        if row["framed"]:
            _, xdata, pdata = image.frames[start]
            ranges.extend(((xdata, "xdata", len(frozen[name].unwind)), (pdata, "pdata", 12)))
        else:
            j = bisect_left(frames, last)
            require(not j or image.frames[frames[j-1]][0] <= start, "leaf overlaps runtime frame")
        if name in layout.TARGETS:
            require(all(reviewed[name][k] == row[k] for k in ("start", "length")),
                    "reviewed target differs "+name)
        records[name] = row
    for dest, start in callees.items():
        _external_entry(public, frames, dest, start, ranges, bases, exports)
    check_relocations(image, ranges)
    return records


def linked_capture(folder, role, mode, rows, frozen, reviewed, *, projected=None):
    """Resolve the actual linked image without opening the producer state ledger."""
    raw = (folder/"inputs.json").read_bytes()
    require(digest(raw) == reviewed["receipt"], "changed layout receipt")
    row = decode(raw)
    require(row["mode"] == mode and row["role"] == role and row["native"] is True
            and row["executed"] is False and row["probe"] == "half_float"
            and row["schema"] == "w4-layout-1" and len(row["inputs"]) == reviewed["objects"],
            "wrong production capture")
    for key, path in (("image", folder/"probe.exe"), ("map", folder/"probe.map")):
        require(row[key]["sha256"] == reviewed[key], "wrong reviewed "+key)
        layout._check(row[key], path)
    require({n for n in reviewed["bodies"] if "/" not in n} == layout.TARGETS,
            "reviewed target set")
    image = Image(folder/"probe.exe")
    public = _map(folder/"probe.map", image, frozen)
    symbols, exports = _objects(folder, row["inputs"], rows, mode, public, frozen)
    if projected is not None:
        frozen = authenticate(projected, symbols, exports)
    ranges = []
    bodies = _inspect(public, symbols, frozen, reviewed["bodies"], exports, ranges=ranges)
    return public, symbols, exports, bodies, ranges


def _capture(folder, role, mode, rows, frozen, obligations, reviewed):
    public, symbols, _, bodies, _ = linked_capture(folder, role, mode, rows, frozen, reviewed)
    counts = {k: sum(b[k] for b in bodies.values())
              for k in ("framed", "internal", "outside", "unresolved")}
    kinds = Counter(site["kind"] for body in bodies.values() for site in body["sites"])
    counts.update({k: kinds[k] for k in KINDS})
    counts.update(positions.bind(public.image, symbols, bodies, obligations))
    counts["bodies"] = len(bodies)
    return dict(receipt=reviewed["receipt"], image=reviewed["image"], map=reviewed["map"],
                counts=counts, bodies=bodies)


def verify(layouts_root, reviewed_layouts, h1):
    """Extend one authenticated lane's layout review using the local frozen inputs."""
    require(reviewed_layouts["stage"] == "build-only" and reviewed_layouts["executed"] is False
            and reviewed_layouts["images"].keys() ==
            {r+"/"+m for r in layout.ROLES for m in layout.MODES}, "wrong reviewed layout set")
    images = {}
    totals = {role: Counter() for role in layout.ROLES}
    index = positions.index(h1, INVENTORY)
    for mode, rows in _inventory(h1).items():
        obligations = positions.load(h1, mode, index, rows)
        frozen = _reference(h1/"static-23"/mode, rows)
        for role in layout.ROLES:
            key = role+"/"+mode
            images[key] = _capture(layouts_root/key, role, mode, rows, frozen, obligations,
                                   reviewed_layouts["images"][key])
            totals[role].update(images[key]["counts"])
    return dict(scope="H1-LLVM23-static", inventory_sha256=INVENTORY, index_sha256=positions.INDEX,
                executed=False,
                qualification_credit=False, complete=False, images=images,
                roles={r: dict(counts) for r,counts in totals.items()})
