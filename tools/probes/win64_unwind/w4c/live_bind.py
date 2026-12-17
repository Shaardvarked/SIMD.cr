"""Bind writable initializers and the production trace sink before reading any live replies."""
from pathlib import Path, PureWindowsPath as Win
import re
import struct
import sys

import iced_x86 as ix

sys.path.insert(0, str(Path(__file__).resolve().parent))
import layout
from image_reloc import check_relocations
from inventory import ROOT, decode, digest, require
from live_callbacks import callbacks
from w1a_binary import WRITE, i32, read_coff
from w1b_graph import decode as spelling

TABLES = {"BF16_CONSTS_AVX2": ("I", (0x7f800000,0x80000000,0x7fff,1,64), 8),
          "FP16_RTO_CONSTS_AVX2": ("Q", (0x1fffffff,0x20000000), 4)}
SINK = "SIMD::CPU::dispatch_sink"


def constants():
    """Check the literal groups and widths against the Gate B source layout."""
    src = (ROOT/"src/simd/backends/x86/half_float.cr").read_text()
    values = {}
    for name,(fmt,groups,repeat) in TABLES.items():
        section, = re.findall(r"private "+name+r" = StaticArray\[(.*?)\]", src, re.S)
        fields = section.strip().removesuffix(",").split(",")
        suffix = "_u"+str(8*struct.calcsize("<"+fmt))
        require(all(item.strip().endswith(suffix) for item in fields), "initializer type "+name)
        words = [int(item.strip().removesuffix(suffix), 16) for item in fields]
        require(words == [v for v in groups for _ in range(repeat)], "initializer pattern "+name)
        values[name] = struct.pack("<"+fmt*len(words), *words)
    return values


def _main(folder):
    inputs = decode((folder/"inputs.json").read_bytes())["inputs"]
    i, = [i for i,r in enumerate(inputs) if Win(r["path"]).name in ("_main.o0.obj", "_main.o3.obj")]
    path = folder/f"objects/{i:04d}.obj"
    layout._check(inputs[i], path)
    sections = read_coff(path)
    for sec in sections:
        sec.path = Path(Win(inputs[i]["path"]).name)
    return [s for sec in sections for s in sec.symbols]


def _storage(public, sym, size):
    sec = sym.section
    require(sec.name == ".bss" and not sec.data and sec.flags & WRITE and not sym.function
            and sym.offset+size <= sym.limit() <= sec.size, "live COFF storage "+sym.name)
    address = public.address(sym)
    page = public.image.section(address, size, writable=True)
    require(address-page.rva >= len(page.data), "live PE storage outside zero fill")
    return dict(rva=address, size=size, object=sec.path.name, section=sec.index, offset=sym.offset)


def _initializer(public, fn, targets, ranges):
    """Decode each initializer operand independently of offsets printed in the MAP.

    Some optimized ordinary consumers inline stores in a handler-bearing main.
    Only the specific initialization instructions are compared in those bodies.
    """
    sec = fn.section
    limit = sec.frames.get(fn.offset, (fn.limit(),))[0]
    refs = {at:(kind, dest) for at,(kind,dest) in sec.relocs.items()
            if fn.offset <= at < limit and dest.name in targets}
    if not refs:
        return
    base = public.address(fn)-fn.offset
    decoder = ix.Decoder(64, sec.data[fn.offset:limit], ip=fn.offset)
    for op in decoder:
        field = op.ip + decoder.get_constant_offsets(op).displacement_offset
        if field not in refs:
            continue
        kind, dest = refs.pop(field)
        require(not op.is_invalid and op.is_ip_rel_memory_operand and kind == 4
                and decoder.get_constant_offsets(op).displacement_size == 4,
                "unexpected initializer operand")
        at = base+op.ip
        raw = public.image.read(at, op.len, code=True)
        pos = field-op.ip
        require(raw[:pos] == sec.data[op.ip:field] and raw[pos+4:] == sec.data[field+4:op.next_ip],
                "initializer instruction")
        # A trailing immediate changes the RIP base, even on an ordinary REL32.
        off = i32(sec.data,field) + op.next_ip-field-4
        require(at+op.len+i32(raw,pos) == targets[dest.name]+off, "initializer destination")
        ranges.append((at, "initializer", op.len))
        yield dest.name, op, off, at
    require(not refs, "unaccounted initializer reference")


def _stores(public, symbols, slots, proc, ranges):
    targets = {name:row["rva"] for name,row in slots.items()}
    targets[proc.name] = public.address(proc)
    candidates = {"main", "__crystal_main", "~"+SINK+":init"}
    candidates.update("~"+s+":const_init" for s in slots)
    refs = {}
    for fn in symbols:
        if not fn.function or fn.name not in candidates:
            continue
        for name, op, off, at in _initializer(public, fn, targets, ranges):
            if name == proc.name:
                require(op.code == ix.Code.LEA_R64_M and off == 0, "dispatch initializer entry")
                size = 0
            else:
                size = ix.MemorySizeExt.size(op.memory_size)
                require(op.op0_kind == ix.OpKind.MEMORY
                        and op.mnemonic in (ix.Mnemonic.MOV, ix.Mnemonic.MOVAPS, ix.Mnemonic.MOVAPD)
                        and 0 <= off < off+size <= slots[name]["size"], "invalid initializer write")
            refs.setdefault(name, []).append([fn.name, at, off, size])
    sink = next(k for k in slots if k.startswith(SINK))
    require(proc.name in refs and sink in refs and
            {r[0] for r in refs[proc.name]} == {r[0] for r in refs[sink]}, "trace installation")
    for name,row in slots.items():
        written = [i for _,_,at,n in refs.get(name,()) for i in range(at,at+n)]
        require(set(written) == set(range(row["size"])) and
                (name == sink or len(written) == row["size"]), "initializer coverage "+name)
        row["stores"] = refs[name]
    return refs[proc.name]


def bind(folder, image, public, symbols, bodies):
    """Called after production._inspect authenticates each linked operand against H1."""
    main = _main(folder)
    ranges, slots, tables = [], {}, {}
    for short,data in constants().items():
        name = "SIMD::HalfFloatDetail::"+short
        require([n for n in public.rows if n == name or n.startswith(name+".")] == [name],
                "duplicate or missing writable table "+name)
        sym, = [s for s in main if s.name == name]
        row = _storage(public, sym, len(data))
        users = sorted([n,site["field"],site["rva"]] for n,b in bodies.items() for site in b["sites"]
                       if site["kind"] == "mutable_data" and site["symbol"] == name)
        require(users and all(row["rva"] <= rva < row["rva"]+len(data) for _,_,rva in users),
                "unresolved table users "+name)
        row.update(expected=data.hex(), sha256=digest(data), users=users)
        tables[short] = slots[name] = row

    sink, = [s for s in main if s.name in (SINK, SINK+".0")]
    width = 16 if sink.name == SINK else 8
    slot = slots[sink.name] = _storage(public, sink, width)
    require(len({(row["section"], row["rva"]-row["offset"]) for row in slots.values()}) == 1,
            "inconsistent .bss placement")
    spans = sorted((row["rva"],row["rva"]+row["size"]) for row in slots.values())
    require(all(a[1] <= b[0] for a,b in zip(spans, spans[1:])), "overlapping live slots")
    ranges.extend((start,"live storage",end-start) for start,end in spans)

    line, = [i for i,ln in enumerate((ROOT/"src/simd/runtime/cpu.cr").read_text().splitlines(), 1)
             if "@@dispatch_sink :" in ln and "STDERR.puts" in ln]
    proc, = [s for s in main if s.function
             and spelling(s.name).startswith("~procProc(SIMD::CPU::DispatchEvent, Nil)@")
             and spelling(s.name).replace("\\","/").endswith(f"/src/simd/runtime/cpu.cr:{line}")]
    stores = _stores(public, main, slots, proc, ranges)
    entry = public.address(proc)
    row = layout._body(public, {proc.section:entry-proc.offset}, proc)
    require(0 < row["length"] <= 1024, "unreviewed callback length")
    code = image.read(entry, row["length"], code=True)
    ranges.append((entry,"trace code",len(code)))
    check_relocations(image, ranges)
    sites = callbacks(image, symbols, bodies, sink.name, slot["rva"], width)
    return dict(image=digest(image.data), size=image.size, tables=tables,
                callback=dict(slot=slot["rva"], width=width, slot_info=slot,
                              entry=entry, installs=stores, code=code.hex(), sha256=digest(code),
                              sites=sites))
