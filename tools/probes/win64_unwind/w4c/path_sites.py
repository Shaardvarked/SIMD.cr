"""Bind the commissioned COFFs to the reviewed instructions, independent of line numbers."""
from collections import defaultdict
import lzma
from pathlib import Path
import re

import iced_x86 as ix

from capture import MODES
from inventory import decode, digest, encode, require
import layout
from w1a_binary import Symbol, i32, read_coff
import path_instrument as probe

HERE = Path(__file__).resolve().parent
FIXTURE = HERE/"path-sites.json.xz"
SHA = "22887536683b79f6115ebea16e02560819e23058fa472854be44a238bfed9e32"
ENTRY = "tools/probes/win64_unwind/w4c/path_calls.cr"


def sources():
    return {name:(HERE/name).read_bytes().replace(b"\r\n",b"\n")
            for name in ("path_calls.cr","path_log.s")}


def manifest():
    raw = FIXTURE.read_bytes()
    require(digest(raw)==SHA,"changed path fixture")
    value = decode(lzma.decompress(raw))
    require(value["sources"]=={k:digest(v) for k,v in sources().items()}
            and set(value["modes"])==set(MODES),"changed path source or mode set")
    return value["modes"]


def _groups(kernels, locations):
    points = {}
    for name,s in kernels.items():
        end = s.section.frames[s.offset][0]
        for index,loc in locations.items():
            if loc.section is s.section and s.offset<=loc.offset<end:
                require(index not in points,"shared path instruction")
                points[index] = name
    require(points.keys()==locations.keys() and set(points.values())==set(kernels),
            "unowned path instruction")
    return points


def _ordinals(points):
    counts = defaultdict(int)
    for i in sorted(points):
        name = points[i]
        yield (name,counts[name]),i
        counts[name] += 1


def _target(sec, ins, field):
    i,kind,name,storage,dest = field
    if dest is None:
        identity = None
    elif dest[0]==".rdata":
        # S4 embeds its build paths before Float32.class:type_id. Bind the
        # referenced bytes instead of depending on the length of that path.
        base = sec.relocs[ins.ip+i][1]
        pos = base.offset+i32(sec.data,ins.ip+i)+ins.len-i-4
        identity = (dest[0],layout._literal(ins,base.section,pos).hex())
    elif dest[0]==".bss":
        # The assembler prepends the logger's storage to the original section.
        require(name=="SIMD::CPU::FEATURES","unexpected path data symbol")
        identity = dest[0]
    else:
        require(dest[0]==".text","unexpected path section")
        identity = dest[0]
    return i,kind,name,storage,identity


def check_module(obj, plan):
    """The independently compiled Crystal module must contain the planned operations."""
    locations,points,seen = {},{},set()
    for sec in read_coff(obj):
        for sym in sec.symbols:
            match = probe.KERNEL.search(sym.name) if sym.function else None
            if not match or match[1] not in plan["kernels"]:
                continue
            require(match[1] not in seen,"duplicate Crystal path kernel")
            seen.add(match[1])
            end = sec.frames[sym.offset][0]
            for ins in ix.Decoder(64,sec.data[sym.offset:end],ip=sym.offset):
                if ins.mnemonic==ix.Mnemonic.NOP or (ins.code==ix.Code.XCHG_R16_AX
                                                      and ins.op0_register==ix.Register.AX):
                    continue
                i = len(points)
                points[i] = match[1]
                locations[i] = Symbol("",sec,ins.ip,3,False)
    require(fingerprints(points,locations)==plan["kernels"],"Crystal module differs from plan")


def fingerprints(points, locations):
    # Branch relaxation may change both an instruction's width and its displacement.
    # Retain every branch destination and all non-branch bytes and fixup identities.
    groups = defaultdict(list)
    for (name,_),i in _ordinals(points):
        groups[name].append(locations[i])
    result = {}
    for name,items in groups.items():
        index = {s.offset:j for j,s in enumerate(items)}
        require(len(index)==len(items),"duplicate path offset")
        code = []
        for symbol in items:
            sec,pc = symbol.section,symbol.offset
            ins = ix.Decoder(64,sec.data[pc:pc+15],ip=pc).decode()
            require(not ins.is_invalid,"invalid work instruction")
            fields = list(probe._relocs(sec,pc,ins.next_ip))
            if not fields and (ins.is_jcc_short_or_near or ins.is_jmp_short_or_near):
                require(ins.near_branch_target in index,"unmapped path branch")
                code.append([ins.mnemonic,index[ins.near_branch_target]])
            else:
                # Compiler-specific section indices aren't symbol identities.
                targets = [_target(sec,ins,field) for field in fields]
                code.append([sec.data[pc:ins.next_ip].hex(),targets])
        result[name] = digest(encode(code))
    return result


def _sites(plan, points):
    lines = dict(_ordinals(points))
    inserts = {lines[row["name"],row["ordinal"]]:int(site) for site,row in plan["sites"].items()}
    require(len(inserts)==len(plan["sites"]),"duplicate planned instruction")
    return inserts


def verify(folder, mode, plan):
    names = set(plan["kernels"])
    kernels,locations,store = probe._map(folder/"plain.obj",names)
    marked,observed,log = probe._map(folder/"companion.obj",names)
    points = _groups(kernels,locations)
    require(points==_groups(marked,observed),"changed companion annotations")
    require(fingerprints(points,locations)==plan["kernels"],"changed path instruction or target")
    inserts = _sites(plan,points)
    probe._paired(kernels,kernels,locations,locations,store,points,{})
    probe._paired(kernels,marked,locations,observed,log,points,inserts)
    markers = {}
    for i,site in inserts.items():
        name = points[i]
        dest = plan["sites"][str(site)].get("delegate")
        if dest:
            probe._delegation(locations[i],kernels[dest])
            probe._delegation(observed[i],marked[dest])
        markers[str(site)] = dict(name=name,ordinary=locations[i].offset-kernels[name].offset,
                                  instruction=observed[i].offset-marked[name].offset)
    return dict(mode=mode,plan=digest(encode(plan)),markers=markers,qualification_credit=False,
                **{k:digest((folder/(k+".obj")).read_bytes()) for k in ("plain","companion")})


def compatible(source):
    # LLVM 20's assembler lacks these v2 epilogue hints and a CodeView variable
    # location form. Keep v1 SEH directives. Inspect actual unwind records at link.
    return "".join(line for line in source.splitlines(True)
                   if line.strip() not in (".seh_startepilogue",".seh_endepilogue")
                   and not re.match(r"\s*\.cv_def_range\b.*\breg_rel_indir\b",line))


def assemble(folder, mode, plan, source, assembler):
    rows,points = probe._lines(compatible(source),set(plan["kernels"]))
    inserts = _sites(plan,points)
    log = sources()["path_log.s"].decode()+"\n"
    for role in ("plain","companion"):
        parts = [log]
        for i,row in enumerate(rows):
            if role=="companion" and i in inserts:
                parts.append(f"\tW4_HIT {inserts[i]}\n")
            if i in points:
                parts.append(f"W4_point_{i}:\n")
            parts.append(row)
        probe._assemble(folder,role,"".join(parts),assembler)
    mapping = verify(folder,mode,plan)
    (folder/"mapping.json").write_bytes(encode(mapping))
    return mapping
