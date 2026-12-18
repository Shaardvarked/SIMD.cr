"""Compare linked functions without assuming a shared RVA layout or a symbol map.

The reference image and its instruction boundaries have already passed the
COFF/PE and recovery checks. For the two stand-alone observer executables,
.pdata supplies framed candidates. Resolve candidate identities by directed
transfer constraints, preserving ambiguity in the result.
"""
from bisect import bisect_left
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from struct import iter_unpack
import sys

import iced_x86 as ix

sys.path.insert(0, str(Path(__file__).resolve().parent))
import layout
from inventory import require
from w1a_binary import EXECUTE, i32


@dataclass(frozen=True)
class Site:
    offset: int
    target: int
    kind: str  # data, call, or jump
    width: int = 0


@dataclass
class Body:
    start: int
    code: bytes
    sites: tuple[Site, ...]
    unwind: bytes

    @property
    def signature(self):
        return self.code, self.unwind


def decode(image, start, end):
    """Only external rel32 and RIP fields may move. Keep all local branches."""
    linked = bytearray(image.read(start, end-start, code=True))
    decoder = ix.Decoder(64, linked, ip=start)
    sites = []
    for op in decoder:
        require(not op.is_invalid, "invalid instruction in comparison")
        pos = op.ip-start
        fields = decoder.get_constant_offsets(op)
        if op.is_ip_rel_memory_operand:
            require(op.memory_base == ix.Register.RIP and fields.displacement_size == 4,
                    "unsupported relative operand")
            field = pos+fields.displacement_offset
            target = op.ip_rel_memory_address
            sites.append(Site(pos, target, "data", ix.MemorySizeExt.size(op.memory_size)))
        elif op.op0_kind == ix.OpKind.NEAR_BRANCH64 and not start <= op.near_branch_target < end:
            require(fields.immediate_size == 4 and op.mnemonic in (ix.Mnemonic.CALL, ix.Mnemonic.JMP),
                    "unsupported external transfer")
            field = pos+fields.immediate_offset
            target = op.near_branch_target
            sites.append(Site(pos, target, "call" if op.mnemonic == ix.Mnemonic.CALL else "jump"))
        else:
            continue
        require(op.next_ip+i32(linked, field) == target, "mismatched decoded destination")
        linked[field:field+4] = bytes(4)
    unwind = b""
    if start in image.frames:
        limit, at, _ = image.frames[start]
        require(end == limit and at%4 == 0, "inconsistent frame bounds")
        n = image.read(at,4)[2]
        unwind = image.read(at, 4+4*((n+1)//2))
    return Body(start, bytes(linked), tuple(sites), unwind)


def leaf(image, frames, at, length):
    """Only consider aligned unframed candidates outside all runtime entries."""
    j = bisect_left(frames, at)
    return (not at%16 and (not j or image.frames[frames[j-1]][0] <= at)
            and (j == len(frames) or at+length <= frames[j]))


def catalog(image, ordinary):
    """Index possible matches and collect incoming edges from framed wrappers."""
    signatures = {body.signature for body in ordinary.values()}
    lengths = {len(code) for code,unwind in signatures if unwind}
    unframed = defaultdict(set)
    for code, unwind in signatures:
        if not unwind:
            unframed[code[0]].add(len(code))
    found = defaultdict(dict)
    incoming = {}
    frames = sorted(image.frames)
    for s in frames:
        e = image.frames[s][0]
        # Unrelated runtime entries can contain handler code or embedded data.
        # They are outside the scope of exact body matching.
        raw = image.read(s, e-s, code=True)
        incoming[s] = [(op.ip-s, op.near_branch_target) for op in ix.Decoder(64, raw, ip=s)
                       if op.op0_kind == ix.OpKind.NEAR_BRANCH64 and
                       op.mnemonic in (ix.Mnemonic.CALL, ix.Mnemonic.JMP)]
        if e-s in lengths:
            try:
                candidate = decode(image,s,e)
            except ValueError:
                continue
            if candidate.signature in signatures:
                found[candidate.signature][s] = candidate
    for sec in image.sections.values():
        if sec.flags & EXECUTE:
            extent = min(sec.size,len(sec.data))
            for offset in range(-sec.rva%16,extent,16):
                s = sec.rva+offset
                for length in unframed.get(sec.data[offset], ()):
                    if offset+length > extent or not leaf(image,frames,s,length):
                        continue
                    try:
                        candidate = decode(image,s,s+length)
                    except ValueError:
                        continue
                    if candidate.signature in signatures:
                        found[candidate.signature][s] = candidate
    return found, incoming


def constrain(candidates, references):
    """Intersect all directed edge requirements, never break ties by address."""
    changed = True
    while changed:
        changed = False
        used = {}
        for ref, options in candidates.items():
            require(options, f"no corresponding body for {ref:#x}")
            if len(options) == 1:
                at, = options
                require(at not in used, "observer bodies unexpectedly alias")
                used[at] = ref
        for ref, options in candidates.items():
            edges = [(i,site.target) for i,site in enumerate(references[ref].sites)
                     if site.kind != "data" and site.target in candidates]
            for at, body in list(options.items()):
                if used.get(at, ref) != ref or any(body.sites[i].target not in candidates[dest]
                                                   for i,dest in edges):
                    del options[at]
                    changed = True
            require(options, f"changed internal destination at {ref:#x}")
            for i, dest in edges:
                possible = {body.sites[i].target for body in options.values()}
                for t in candidates[dest].keys() - possible:
                    del candidates[dest][t]
                    changed = True
    return {ref:next(iter(options.values())) for ref,options in candidates.items() if len(options)==1}


# Exact observed Crystal class IDs in the retained baseline. These differences
# stay held for independent type identity review. They cannot excuse a change
# to any other literal, instruction operand or an arbitrary type number.
CLASS_IDS = {
    "public": {0x463:0x483, 0x465:0x485, 0x469:0x489, 0x37d:0x39a},
    "values": {0x463:0x474, 0x465:0x476, 0x469:0x47a, 0x37d:0x38c},
}


def constant(expected, actual, role, mode, start, dest, old_base, new_base, boundaries):
    """Compare every byte of the accessed literal or each ordered switch entry."""
    if len(expected)%4 == 0 and len(expected) >= 8:
        labels = tuple(start+i for i, in iter_unpack("<i", expected))
        if set(labels) <= boundaries:
            return "switch" if all(dest+i-new_base == label-old_base
                                   for (i,),label in zip(iter_unpack("<i", actual),labels,strict=True)) else None
    if len(expected)==4 and mode in ("S4","M1","M2","M3") and role in CLASS_IDS:
        changed = CLASS_IDS[role].get(int.from_bytes(expected,"little"))
        if changed is not None:
            return "class_id" if int.from_bytes(actual,"little")==changed else None
    return "literal" if expected == actual else None


def check_site(image, a, b, literals, boundaries, source, target, role, mode):
    if a.target in literals:
        raw = literals[a.target]
        actual = image.read(b.target,len(raw))
        kind = constant(raw,actual,role,mode,a.target,b.target,source,target,boundaries)
        require(kind, f"changed immutable destination at {source:#x}+{a.offset:#x}")
        return kind
    image.section(b.target,max(1,b.width),writable=True)
    return "mutable"


def code_ranges(image, body):
    ranges = [(body.start,"code",len(body.code))]
    if body.unwind:
        _,xdata,pdata = image.frames[body.start]
        ranges.extend(((xdata,"xdata",len(body.unwind)),(pdata,"pdata",12)))
    return ranges


def containing(frames, image, at):
    i = bisect_left(frames, at+1)
    require(i and at < image.frames[frames[i-1]][0], "initializer outside runtime function")
    return frames[i-1]


def initializers(image, proof, names, bodies, helpers):
    """Attach independently framed table initializers to the detail graph."""
    frames = sorted(image.frames)
    for short, table in proof["runtime"]["tables"].items():
        name, = {row[0] for row in table["stores"]}
        if name == "__crystal_main":
            continue
        require(name == "~SIMD::HalfFloatDetail::"+short+":const_init", "unexpected table owner")
        start, = {containing(frames,image,row[1]) for row in table["stores"]}
        body = decode(image,start,image.frames[start][0])
        names[start],bodies[start] = name,body
        for site in body.sites:
            at = site.target
            if site.kind == "data" or at in helpers or at in bodies:
                continue
            if at in image.frames:
                end = image.frames[at][0]
            else:
                # Only the observed short pointer identity and indexed stores.
                forms = ("4889c8c3","4489c04863d244890491c3","4c89c04863d24c8904d1c3")
                raw = image.read(at,11,code=True)
                length, = [len(b)//2 for b in forms if raw.startswith(bytes.fromhex(b))]
                end = at+length
            helpers[at] = decode(image,at,end)


def tables(image, proof, mapping, mutable, ranges, startup):
    """Bind each table's users to its own initializer stores, including inline ones."""
    results, seen = {}, set()
    for short, table in proof["runtime"]["tables"].items():
        base = mutable[table["rva"]]
        size = table["size"]
        section = image.section(base,size,writable=True)
        require(base-section.rva >= len(section.data), "table outside zero fill")
        covered = set(range(base,base+size))
        require(covered.isdisjoint(seen), "aliased tables")
        seen.update(covered)
        ranges.append((base,"mutable table",size))
        expected = sorted((offset,n) for _,_,offset,n in table["stores"])
        for _,_,at in table["users"]:
            if at in mutable:
                require(mutable[at] == base + at-table["rva"], "different table user")
        if startup is not None:
            row = startup["runtime"]["tables"][short]
            require(row["rva"]==base and row["expected"]==table["expected"] and
                    sorted((at,n) for _,_,at,n in row["stores"])==expected, "startup table stores")
            results[short] = base
            continue
        stores = []
        for s,(end,_,_) in image.frames.items():
            for op in ix.Decoder(64,image.read(s,end-s,code=True),ip=s):
                if (not op.is_ip_rel_memory_operand or op.op0_kind != ix.OpKind.MEMORY
                        or op.ip_rel_memory_address not in covered):
                    continue
                require(op.mnemonic in (ix.Mnemonic.MOV,ix.Mnemonic.MOVAPS,ix.Mnemonic.MOVAPD),
                        "unexpected write to initializer table")
                stores.append((op.ip_rel_memory_address-base,ix.MemorySizeExt.size(op.memory_size)))
                ranges.append((op.ip,"initializer",op.len))
                name = table["stores"][0][0]
                if name != "__crystal_main":
                    require(s == mapping[name], "wrong table initializer")
        require(sorted(stores)==expected, "changed table stores")
        results[short] = base
    return results
