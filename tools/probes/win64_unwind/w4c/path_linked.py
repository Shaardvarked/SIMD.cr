"""Offline final-image checks for a regenerated path_instrument pair.

The caller independently replays the source, work plan and COFF pairing.
The checked spans cover the logger, annotated kernels and their literals.
No process launch, wrapper proof, live-state claim or qualification credit.
"""
from collections import Counter
from pathlib import Path
import re
import sys

import iced_x86 as ix

sys.path.insert(0,str(Path(__file__).resolve().parent))
import layout
from inventory import digest, require
import path_instrument as probe
from w1a_binary import Image, PublicMap, i32

HIT_SIZE = len(probe.HIT)+4+len(probe.RESTORE)
STORAGE_SIZE = 28


def _unresolved(data, text, public, allow):
    # LLD /force:unresolved renders missing symbols as absolute zero.
    # MSVC also lists unrelated absolute zero constants in ordinary MAPs.
    zeros = set(re.findall(r"(?im)^[ \t]*0000:00000000[ \t]+(\S+)[ \t]+0{8,16}[ \t]+<absolute>[ \t]*\r?$",data))
    external = {s.name for _,s in text.relocs.values() if s.section is None}
    missing = external-public.rows.keys()
    require(missing==(external & zeros) and (allow is True or not missing),"unresolved path object symbols")
    return missing


def _storage(data, section, offset, size):
    rows = re.findall(r"(?im)^[ \t]*([\da-f]{4}):([\da-f]{8})[ \t]+([\da-f]+)H[ \t]+\.bss[ \t]+DATA[ \t]*\r?$",data)
    require(len(rows)==1,"ambiguous path BSS")
    index,start,length = (int(field,16) for field in rows[0])
    require(index==section.index and start<=offset and offset+size<=start+length<=section.size,
            "linked path BSS extent")


def _sites(mapping, marked, kernels, points, storage):
    """Pair the same assembly line in both objects, independent of branch growth."""
    lines = {p.offset:i for i,p in points.items()}
    sites, identities = {}, {}
    for key,row in mapping["markers"].items():
        sym = kernels[row["name"]]
        pc = sym.offset+row["instruction" if marked else "ordinary"]
        require(pc in lines and pc not in sites and sym.offset<=pc<sym.section.frames[sym.offset][0],
                "misplaced path site")
        if marked:
            require(pc-HIT_SIZE>=sym.offset,"marker before kernel")
            probe._log_code(sym.section,pc-HIT_SIZE,storage,int(key))
        sites[pc] = (key,points[lines[pc]])
        identities[key] = lines[pc]
    return sites,identities


class _Link:
    def __init__(self, public, text, storage, missing, sites, kernels):
        self.public, self.text, self.storage = public,text,storage
        self.missing = missing
        self.sites = sites
        self.names = {s:n for n,s in kernels.items()}
        self.delegates = {}
        log = {s.name:s for s in text.symbols if s.name in ("w4_path_begin","w4_path_end")}
        self.base = public.address(log["w4_path_begin"])
        end = log["w4_path_end"]
        require(public.address(end)==self.base+end.offset,"linked path log placement")
        image = public.image
        image.section(self.base,text.size,code=True)
        require(all(end<=self.base or start>=self.base+len(probe.LOG)
                    for start,(end,_,_) in image.frames.items()),"path logger overlaps frame")
        self.bases = {text:self.base}
        self.ranges = []
        self.externals = 0

    def _reference(self, ins, field, dest, actual):
        sec = dest.section
        if sec is None:
            self.externals += 1
            if dest.name in self.missing:
                require((self.public.image.base+actual) % (1<<32)==0,"wrong unresolved REL32")
                return
        layout._reference(self.public,self.bases,dest,actual)
        if sec and sec.name==".rdata":
            offset = dest.offset+i32(self.text.data,field)+ins.next_ip-field-4
            data = layout._literal(ins,sec,offset)
            rva = self.bases[sec]+offset
            require(self.public.image.read(rva,len(data))==data,"linked path literal")
            self.ranges.append((rva,"literal",len(data)))
        elif sec is None:
            self.public.image.section(actual,1,code=ins.is_call_near or ins.is_jmp_near)
        else:
            require(sec is self.text or sec is self.storage,"unclassified path reference")

    def code(self, start, end):
        """Every masked byte belongs to one decoded REL32 and checked destination."""
        source = self.text.data[start:end]
        linked = bytearray(self.public.image.read(self.base+start,end-start,code=True))
        self.ranges.append((self.base+start,"code",end-start))
        decoder = ix.Decoder(64,source,ip=start)
        log_refs = 0
        for ins in decoder:
            require(not ins.is_invalid,"invalid linked path instruction")
            for field in range(ins.ip,ins.next_ip):
                if field not in self.text.relocs:
                    continue
                kind,dest = self.text.relocs[field]
                offsets = decoder.get_constant_offsets(ins)
                require(kind==4 and ((ins.is_ip_rel_memory_operand and offsets.displacement_size==4
                                      and field==ins.ip+offsets.displacement_offset)
                                     or ((ins.is_call_near or ins.is_jmp_near) and offsets.immediate_size==4
                                         and field==ins.ip+offsets.immediate_offset)),"path REL32 field")
                pos = field-start
                actual = self.base+field+4+i32(linked,pos)-i32(source,pos)
                self._reference(ins,field,dest,actual)
                if dest.section is self.storage and dest.offset==0:
                    log_refs += 1
                if dest in self.names:
                    require(ins.ip in self.sites,"unmarked linked delegate")
                    key,point = self.sites[ins.ip]
                    probe._delegation(point,dest)
                    self.delegates[key] = self.names[dest]
                linked[pos:pos+4] = source[pos:pos+4]
        require(linked==source,"changed linked path code")
        return log_refs

    def logger(self, data):
        require(self.code(0,len(probe.LOG))==6,"linked path logger")
        base = self.bases[self.storage]
        sec = self.public.image.section(base,STORAGE_SIZE,writable=True)
        offset = base-sec.rva
        _storage(data,sec,offset,self.storage.size)
        # The unbacked tail of .bss is zero-filled when mapped.
        require(base%8==0 and not any(sec.data[offset:offset+STORAGE_SIZE]),"path buffer placement")
        self.ranges.append((base,"path buffer",STORAGE_SIZE))
        return base


def _role(folder, role, mapping, allow_unresolved):
    obj = folder/(role+".obj")
    require(digest(obj.read_bytes())==mapping[role],"stale path object")
    counts = Counter(r["name"] for r in mapping["markers"].values())
    kernels,points,storage = probe._map(obj,set(counts))
    text = next(iter(kernels.values())).section
    require(all(s.section is text for s in (*kernels.values(),*points.values())),
            "split path text")
    marked = role=="companion"
    sites,identities = _sites(mapping,marked,kernels,points,storage)
    image = Image(folder/(role+".exe"))
    path = folder/(role+".map")
    raw = path.read_bytes()
    public = PublicMap(path,image)
    data = raw.decode("utf-16" if raw.startswith((b"\xff\xfe",b"\xfe\xff")) else "utf-8-sig",
                      errors="replace")
    missing = _unresolved(data,text,public,allow_unresolved)
    link = _Link(public,text,storage,missing,sites,kernels)
    buffer = link.logger(data)
    bodies = {}
    for name,sym in sorted(kernels.items()):
        start = link.base+sym.offset
        if sym.storage==2:
            require(public.address(sym)==start,"public path kernel placement")
        end,unwind = layout._unwind(image,sym,start)
        require(unwind and sym.offset<end<=sym.limit(),"path kernel frame")
        stop,info,entry = image.frames[start]
        link.ranges.extend(((info,"xdata",len(unwind)),(entry,"pdata",12)))
        before = len(link.delegates)
        refs = link.code(sym.offset,end)
        markers = counts[name] if marked else 0
        require(refs==7*markers,"path marker references")
        bodies[name] = dict(start=start,end=stop,sites=counts[name],markers=markers,
                            delegates=len(link.delegates)-before)
    layout.check_relocations(image,link.ranges)
    report = dict(image=digest(image.data),map=digest(raw),object=mapping[role],base=link.base,
                  storage=buffer,external_references=link.externals,unresolved=len(missing),
                  delegates=len(link.delegates),kernels=bodies)
    return report,identities,link.delegates


def verify(folder, mapping, *, allow_unresolved=False):
    """allow_unresolved is exclusively for offline LLD /force:unresolved controls."""
    require(mapping["markers"] and mapping["qualification_credit"] is False,"invalid path mapping")
    plain,lines,destinations = _role(Path(folder),"plain",mapping,allow_unresolved)
    marked,observed,delegates = _role(Path(folder),"companion",mapping,allow_unresolved)
    require(lines==observed and destinations==delegates,"changed linked path site or delegate")
    holds = ["wrapper and helper identities","external dependencies","runtime data and dispatch",
             "native admission and execution"]
    if allow_unresolved:
        holds.append("offline forced-link control")
    return dict(mode=mapping["mode"],kernels=len(plain["kernels"]),markers=len(lines),
                roles=dict(plain=plain,companion=marked),holds=holds,
                executed=False,qualification_credit=False)
