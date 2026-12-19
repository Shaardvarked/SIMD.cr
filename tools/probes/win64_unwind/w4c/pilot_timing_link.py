"""Read back the native timing route without loading the PE or using a disassembler CLI."""

import layout
from inventory import require
import pilot_timing as timing
import supplement_build as products
from w1a_binary import Image, PublicMap, i32, read_coff, unpack
from w1b_graph import Graph, decode

OBSERVER = "*PilotTiming@PilotTiming::"
BATCH = OBSERVER + "batch"
INVOKE = OBSERVER + "invoke"
TICKS = OBSERVER + "ticks:Int64"
PUBLIC = "*SIMD::FP16::"
DETAIL = "*SIMD::HalfFloatDetail::"
QPC = "QueryPerformanceCounter"
QPF = "QueryPerformanceFrequency"


def _route(mode):
    """Edges among the measured routines only. S1/S2 inline the dispatch ladder."""
    direct, wide, narrow, fma, dot, narrow_tail, wide_tail = (DETAIL + k for k in timing.KERNELS)
    edges = {BATCH: [INVOKE], wide: [wide_tail], narrow: [narrow_tail]}
    if mode in ("S1", "S2"):
        edges[INVOKE] = [direct, wide, narrow, fma, dot, wide_tail]
    else:
        a, b, c = [PUBLIC + op + ":backend" for op in ("to_f32", "from_f32", "dot_f32")]
        edges.update({INVOKE: [direct, a, b, c], a: [direct, wide, wide_tail],
                      b: [narrow, narrow_tail], c: [fma, dot]})
    if mode in ("S3", "S4", "M1"):
        edges[TICKS] = [QPC]
    return edges


def _name(sym):
    return decode(sym.name).split("<", 1)[0]


def _find(public, objects, names):
    bases, symbols = {}, {}
    for obj in objects:
        for sec in read_coff(obj):
            for sym in sec.symbols:
                if not sym.function:
                    continue
                key = _name(sym)
                if key not in names:
                    continue
                require(key not in symbols, "ambiguous timing method " + key)
                symbols[key] = sym
                if sec not in bases:
                    bases[sec] = layout._placed(public.image, public, sec, obj.name)
    require(symbols.keys() == names, "missing timing methods " + str(names - symbols.keys()))
    return bases, symbols


def _clock(public, name, ranges):
    """Crystal calls the kernel32 import by way of an MSVC jump stub."""
    rva, _ = public.public_row(name)
    code = public.image.read(rva, 6, code=True)
    slot = rva + 6 + i32(code, 2)
    require(code[:2] == b"\xff\x25" and slot == public.public_row("__imp_" + name)[0],
            "timing clock thunk")
    dll, actual = public.image.import_name(slot)
    require(dll.lower() == "kernel32.dll" and name == actual, "timing clock import")
    ranges.extend([(rva, "clock thunk", 6), (slot, "clock import", 8)])
    return rva


def _edges(image, sym, start, destinations):
    """Check the selected transfers against independently placed target RVAs, including tails."""
    result = []
    end = sym.section.frames[sym.offset][0]
    for field, (kind, dest) in sorted(sym.section.relocs.items()):
        if not sym.offset < field < end:
            continue
        key = _name(dest)
        if key not in destinations:
            continue
        pos = start + field - sym.offset
        code = image.read(pos - 1, 5, code=True)
        require(kind == 4 and field + 4 <= end and i32(sym.section.data, field) == 0
                and code[0] == sym.section.data[field - 1] and code[0] in (0xe8, 0xe9)
                and pos + 4 + i32(code, 1) == destinations[key], "timing transfer " + key)
        result.append(key)
    return result


def _body(public, bases, sym, ranges):
    image = public.image
    body = layout._body(public, bases, sym)
    start = body["start"]
    _, info, record = image.frames[start]
    unwind = 4 + 4 * ((image.read(info, 4)[2] + 1) // 2)
    ranges.extend([(start, "code", body["length"]), (info, "xdata", unwind), (record, "pdata", 12)])
    for row in body["data"]:
        ranges.append((row["rva"], "literal or table", row["size"]))
    if decode(sym.name) not in layout.TARGETS:
        # The shared consumer reader already checks the kernels' switch tables.
        graph = Graph(sym)
        for table in graph.tables.values():
            rva = bases[table.section] + table.offset
            size = 4 * len(table.targets)
            raw = image.read(rva, size, code=table.section is graph.section)
            require(all(rva + i32(raw, 4*i) == start + target - graph.start
                        for i, target in enumerate(table.targets)), "timing switch destinations")
            ranges.append((rva, "table", size))


def inspect(image_path, map_path, objects, mode, pins):
    image = Image(image_path)
    public = PublicMap(map_path, image)
    header = unpack("I", image.data, 60)[0] + 24
    require(unpack("I", image.data, header + 16)[0] == public.public_row("wmainCRTStartup")[0],
            "timing PE entry")
    system = products.SYSTEM if mode in ("S1", "S2") else products.SYSTEM | {"shell32.dll", "ole32.dll"}
    require(products._imports(image_path) == system | products.runtime("marked", pins).keys(),
            "timing dependencies")
    edges = _route(mode)
    driver = "__crystal_main" if mode in ("S1", "S2") else OBSERVER + "run:Nil"
    names = {driver, *edges, *(DETAIL + k for k in timing.KERNELS)}
    bases, symbols = _find(public, objects, names)
    ranges = []
    addresses = {k: bases[s.section] + s.offset for k, s in symbols.items()}
    require(len(set(addresses.values())) == len(names), "overlapping timing entries")
    destinations = {k: addresses[k] for k in names - {driver}}
    destinations.update({n: _clock(public, n, ranges) for n in (QPC, QPF)})
    for key in names - {driver}:
        sym = symbols[key]
        _body(public, bases, sym, ranges)
        actual = _edges(image, sym, addresses[key], destinations)
        require(sorted(actual) == sorted(edges.get(key, [])), "timing route " + key)
    # The enclosing __crystal_main can have SEH. Check its timer sites only.
    sym = symbols[driver]
    clock = TICKS if TICKS in edges else QPC
    timed = {k: destinations[k] for k in (BATCH, QPF, QPC, clock)}
    actual = _edges(image, sym, addresses[driver], timed)
    require(actual == [QPF, BATCH, clock, BATCH, clock], "timing clock bracket")
    ranges.append((addresses[driver], "driver", sym.section.frames[sym.offset][0] - sym.offset))
    layout.check_relocations(image, ranges)
