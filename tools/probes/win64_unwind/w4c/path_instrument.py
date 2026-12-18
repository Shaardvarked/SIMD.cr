"""Generate two isolated test COFFs from Crystal's emitted path_calls.s.

Never rewrites a live image or production object. Static insertion happens
before assembly only. Link both independently and verify their final images
before admitting any native observation. The layout proof here covers the
unlinked work instructions, not runtime data, wrappers or imported helpers.
"""
from pathlib import Path
import re
from struct import pack
import subprocess
import sys

import iced_x86 as ix

sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from inventory import digest, require
from w1a_binary import read_coff

# llvm-mc requires quotes around Crystal's leading-dot numeric names.
TOKEN = re.compile(r'"(?:[^"\\]|\\.)*"|(?<![.\w$])\.[0-9][.\w$]*')
KERNEL = re.compile(r'HalfFloatDetail\.3A\.\.3A\.(fp16_\w+)\.3C\.')

# Win64 x86-64 encodings of the test log, including the -4 compensation
# for RIP-relative stores with trailing imm32. Verify each fixup separately.
LOG = bytes.fromhex("48890d08000000 48c705fcffffff00100000 c7051400000000000000 c3 "
                    "b800100000 2b0500000000 0b0518000000 48c705fcffffff00000000 c3")
HIT = bytes.fromhex("48890d10000000 488b0d00000000 e325 488d49ff 48890d00000000 "
                    "488b0d08000000 c701")
RESTORE = bytes.fromhex("488d4904 48890d08000000 eb0a c70514000000ffffffff 488b0d10000000")


def _log_code(sec, start, storage, site=None):
    if site is None:
        want,offsets = LOG, (3,10,20,36,42,49)
    else:
        want = HIT+pack("<I",site)+RESTORE
        offsets = (3,10,23,30,47,55,66)
    require(start>=0 and sec.data[start:start+len(want)]==want,"path log bytes or ordinal")
    for i in range(len(want)):
        reloc = sec.relocs.get(start+i)
        if i in offsets:
            require(reloc and reloc[0]==4 and reloc[1].section is storage and
                    reloc[1].offset==0, "path log storage")
        else:
            require(reloc is None,"unexpected path log relocation")


def _lines(source, names):
    require('W4_HIT' not in source and 'W4_point_' not in source, "preinstrumented source")
    current, seen, points = None, set(), {}
    rows = TOKEN.sub(lambda m:'"'+m[0]+'"' if m[0][0]=='.' else m[0],source).splitlines(True)
    for i, row in enumerate(rows):
        text = row.strip()
        if text.startswith('.seh_proc '):
            match = KERNEL.search(text)
            if match and match[1] in names:
                current = match[1]
                require(current not in seen,"duplicate path body")
                seen.add(current)
        if text == '.seh_endproc':
            current = None
        if current and re.match(r'[a-z][a-z0-9]*\b', text):
            points[i] = current
    require(seen == names, f"missing assembly bodies {sorted(names-seen)}")
    return rows,points


def _assemble(out, name, source, assembler):
    path = out/(name+".s")
    with path.open("x",encoding="utf-8",newline="\n") as f:
        f.write(source)
    obj = path.with_suffix(".obj")
    require(not obj.exists(), "path output exists")
    if Path(assembler).stem.lower()=="clang":
        flags = ["-cc1as","-triple","x86_64-pc-windows-msvc","-target-cpu","x86-64","-filetype","obj"]
    else:
        flags = ["-triple=x86_64-pc-windows-msvc","-mcpu=x86-64","-filetype=obj"]
    subprocess.run([assembler,*flags,str(path),"-o",str(obj)],check=True,timeout=120)
    return obj


def _map(obj, names):
    kernels, points = {}, {}
    sections = read_coff(obj)
    storage = [s for s in sections if s.name==".bss" and s.size>=28]
    require(len(storage)==1,"ambiguous path storage")
    log = {}
    for section in sections:
        for symbol in section.symbols:
            if symbol.name in ("w4_path_begin","w4_path_end"):
                require(symbol.name not in log,"duplicate path log")
                log[symbol.name] = symbol
            if symbol.name.startswith("W4_point_"):
                index = int(symbol.name[len("W4_point_"):])
                require(index not in points,"duplicate annotated instruction")
                points[index] = symbol
            elif symbol.function:
                match = KERNEL.search(symbol.name)
                if match and match[1] in names:
                    require(match[1] not in kernels,"duplicate COFF body")
                    kernels[match[1]] = symbol
    require(kernels.keys()==names,"missing COFF body")
    require(len(log)==2 and log["w4_path_begin"].offset==0 and log["w4_path_end"].offset==29
            and log["w4_path_end"].section is log["w4_path_begin"].section,"path log placement")
    _log_code(log["w4_path_begin"].section,0,storage[0])
    return kernels,points,storage[0]


def _relocs(section,start,end):
    for i in range(start,end):
        if i in section.relocs:
            kind,sym = section.relocs[i]
            require(kind==4 and i+4<=end,"unexpected path fixup")
            dst = sym.section
            # Text symbol offsets naturally move as markers are inserted.
            identity = None if dst is None else (dst.name,dst.index,
                        None if dst.name==".text" else sym.offset)
            yield (i-start,kind,sym.name,sym.storage,identity)


def _compare(a,b,landing):
    def read(p):
        start,s = p.offset,p.section
        ins = ix.Decoder(64,s.data[start:start+15],ip=start).decode()
        require(not ins.is_invalid,"invalid instrumented instruction")
        return ins,s.data[start:ins.next_ip],list(_relocs(s,start,ins.next_ip))
    x,left,r = read(a)
    y,right,t = read(b)
    require(r==t,"path relocation destination")
    if not r and (x.is_jcc_short_or_near or x.is_jmp_short_or_near):
        require(x.mnemonic==y.mnemonic and (y.is_jcc_short_or_near or y.is_jmp_short_or_near)
                and landing.get(x.near_branch_target)==y.near_branch_target,
                "path branch bypasses or changes marker")
    else:
        require(left==right,"changed companion operation")
    return y.next_ip


def _paired(kernels, marked, locations, observed, storage, points, inserts):
    hit_size = len(HIT)+4+len(RESTORE)
    for name,s in marked.items():
        lines = sorted(i for i,k in points.items() if k==name)
        landing = {locations[i].offset:observed[i].offset-(hit_size if i in inserts else 0)
                   for i in lines}
        require(len(landing)==len(lines),"ambiguous companion offsets")
        cursor = s.offset
        for i in lines:
            a,b = locations[i],observed[i]
            start = landing[a.offset]
            require(a.section is kernels[name].section and b.section is s.section
                    and cursor<=start and not list(_relocs(s.section,cursor,start)),
                    "misplaced companion instruction")
            for ins in ix.Decoder(64,s.section.data[cursor:start]):
                require(ins.mnemonic==ix.Mnemonic.NOP or ins.code==ix.Code.XCHG_R16_AX
                        and ins.op0_register==ix.Register.AX,"unaccounted companion bytes")
            if i in inserts:
                _log_code(s.section,start,storage,inserts[i])
            cursor = _compare(a,b,landing)
        require(cursor==s.section.frames[s.offset][0],"companion end mismatch")


def _delegation(point, dest):
    """A call or tail transfer must land on the actual bound kernel, with no addend."""
    s,pc = point.section,point.offset
    require(s.data[pc:pc+1] in (b"\xe8",b"\xe9") and s.data[pc+1:pc+5]==bytes(4)
            and s.relocs.get(pc+1)==(4,dest),"path delegate target")


def _verify(sym, body):
    """Compare reachable instruction bytes, allowing unresolved REL32 fields."""
    section, start = sym.section, sym.offset
    linked = body["linked"]
    require(section.frames[start][0]-start == linked["end"]-linked["start"],"companion extent")
    for rva, text in body["code"]:
        offset, raw = start+rva-linked["start"], bytes.fromhex(text)
        decoder = ix.Decoder(64,raw,ip=rva)
        inst = decoder.decode()
        observed = bytearray(section.data[offset:offset+len(raw)])
        constants = decoder.get_constant_offsets(inst)
        if inst.is_ip_rel_memory_operand:
            j = constants.displacement_offset
        elif inst.is_call_near or (inst.is_jmp_short_or_near and rva in body["exits"]):
            j = constants.immediate_offset
        else:
            j = None
        if j is not None:
            require(j and j+4<=len(raw) and section.relocs.get(offset+j,(None,))[0]==4,
                    "unexpected or missing work relocation")
            observed[j:j+4] = raw[j:j+4]
        require(all(offset+i not in section.relocs for i in range(len(raw)) if i!=j),
                "unaccounted work relocation")
        require(observed == raw,f"changed path code at {rva:#x}")


def generate(source,out,proof,bound,assembler="llvm-mc"):
    """source is Crystal assembly emitted only from path_calls.cr in a scratch tree."""
    names = set(bound["kernels"])
    log = Path(__file__).with_name("path_log.s").read_text()
    rows,points = _lines(source.read_text(),names)
    annotated = [(f"W4_point_{i}:\n" if i in points else "")+s for i,s in enumerate(rows)]
    plain = _assemble(out,"plain",log+"\n"+"".join(annotated),assembler)
    kernels,locations,_ = _map(plain,names)
    require(points.keys()==locations.keys(),"instruction annotations")
    records = {v["key"]:v for v in proof["objects"].values()}
    for name,sym in kernels.items():
        _verify(sym,records[bound["kernels"][name]["object"]])
    by_offset = {(points[i],s.offset-kernels[points[i]].offset):i for i,s in locations.items()}
    inserts = {}
    for site,r in bound["sites"].items():
        key = r["name"],r["pc"]
        require(key in by_offset,"lost annotated marker")
        line = by_offset[key]
        # Count entry only after the SEH prologue. Never extend a prologue.
        if r["phase"] == "entry":
            end = next(j for j in range(line,len(rows)) if rows[j].strip()==".seh_endprologue")
            line = next(j for j in range(end+1,len(rows)) if j in points)
            require(points[line]==r["name"],"prologue escaped kernel")
        require(line not in inserts,"overlapping path markers")
        inserts[line] = site
    tagged = [(f"\tW4_HIT {inserts[i]}\n" if i in inserts else "")+s for i,s in enumerate(annotated)]
    companion = _assemble(out,"companion",log+"\n"+"".join(tagged),assembler)
    marked, observed,storage = _map(companion,names)
    require(points.keys()==observed.keys(),"lost companion instruction")
    _paired(kernels,marked,locations,observed,storage,points,inserts)
    destinations = {site:name for body in bound["kernels"].values()
                    for name,site in body["delegates"].items()}
    markers = {}
    for line,site in inserts.items():
        sym = marked[points[line]]
        inst = observed[line]
        if site in destinations:
            dest = destinations[site]
            _delegation(locations[line],kernels[dest])
            _delegation(inst,marked[dest])
        markers[str(site)] = dict(name=points[line], instruction=inst.offset-sym.offset,
                                  ordinary=locations[line].offset-kernels[points[line]].offset)
    return dict(mode=bound["mode"],source=digest(source.read_bytes()),markers=markers,
                plain=digest(plain.read_bytes()),companion=digest(companion.read_bytes()),
                qualification_credit=False)
