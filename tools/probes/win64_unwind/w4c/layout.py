"""Independent build-only replay. Inspect archived bytes, never load or execute images.

This is a layout discovery record. It covers target and helper code, the
corresponding input and linked unwind records, and the observed link. Full
dispatch, data ownership, startup, loader and recovery proofs are separate.
"""
from pathlib import Path, PureWindowsPath as Win
import re
import sys

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent), str(HERE.parent/"w4b")]
import iced_x86 as ix
import helper_imports
from image_reloc import check_relocations
from inventory import decode, digest, encode, require
from w1a_binary import COMDAT, EXECUTE, READ, WRITE, Image, PublicMap, i32, read_coff, span, unpack
from w1a_build import split_windows
from w1a_map import unwind_record
from w1b_graph import Graph, decode as symbol_name


MODES = {"S1": ["--release", "--no-debug"], "S2": ["--release"],
         "S3": ["--release", "--debug"], "S4": ["-O0", "--single-module", "--debug"],
         "M1": [], "M2": ["-O3"], "M3": ["-O3", "--no-debug"]}
ROLES = ("ordinary", "startup")
HELPERS = {
    "w1a_check": "w1a_start",
    "w1c_controls": "w1c_leaf w1c_simple w1c_tail w1c_late w1c_home w1c_fifth w1c_outside w1c_all",
    "startup": "w4_initialized",
    "abi_driver": "w4_sample w4_observe",
    "abi_shim": ("w4_sequence w4_status w4_echo w4_invalid w4_div_fixture w4_skip w4_one w4_df "
                 "w4_reset w4_leak w4_underflow w4_fcw w4_masked w4_exposed"),
    "calibration": "w4_tail_clean w4_tail_late w4_xmm_clean w4_xmm_late w4_two_late w4_two_clean",
}
REGISTERS = "rbx rbp rsi rdi r12 r13 r14 r15".split() + ["xmm"+str(i) for i in range(6,16)]


def targets():
    """The half-float probe contract, independent of symbols in an archive."""
    names = set()
    for rep in ("bf16", "fp16"):
        for op in ("to_f32", "from_f32", "dot_f32", "l2_squared_f32", "add", "sub", "mul", "div", "fma"):
            name = rep+"_"+op
            names.add("probe_"+name)
            conversion = op in ("to_f32","from_f32")
            reduction = op in ("dot_f32","l2_squared_f32")
            args = ["Pointer(UInt16)"]*(2 if conversion or reduction else 4 if op=="fma" else 3)
            if conversion:
                args[int(op=="from_f32")] = "Pointer(Float32)"
            signature = "<"+", ".join(args+["Int32"])+">:"+("Float32" if reduction else "Nil")
            if rep=="fp16":
                tiers = ["avx2_f16c", "avx512" if conversion or reduction else "avx512fp16"]
                if not reduction:
                    tiers.append("f16c_128")
            else:
                tiers = ["avx2", "avx512" if op in ("to_f32","l2_squared_f32") else "avx512bf16"]
            if reduction or op=="fma":
                tiers.append(tiers[0]+"_fma")
            names.update("*SIMD::HalfFloatDetail::"+name+"_"+tier+signature for tier in tiers)
    return names


TARGETS = targets()


def stdio_sections(sections):
    """Resolve the two inline UCRT definitions emitted by the Windows SDK headers."""
    options = "__local_stdio_printf_options"
    entries = {}
    for sec in sections:
        if not sec.flags & EXECUTE or not sec.size:
            continue
        public = [s for s in sec.symbols if s.storage == 2]
        require(sec.name == ".text" and len(public) == 1 and public[0].offset == 0
                and all(s.function for s in sec.symbols), "observer text ownership")
        name = public[0].name
        require(name not in entries, "duplicate observer contribution")
        if name == "w1a_start":
            require(not sec.flags & COMDAT, "unexpected observer COMDAT")
        else:
            require(sec.flags & COMDAT and sec.selection == 2 and len(sec.symbols) == 1,
                    "unexpected stdio COMDAT")
        entries[name] = sec
    require(set(entries) == {"w1a_start", "fprintf", options}, "unexpected stdio contributions")
    for name, expected in (("w1a_start", ["fprintf"]),
                           ("fprintf", [options, "__imp___stdio_common_vfprintf"]),
                           (options, [options+"._OptionsStorage"])):
        edges = []
        for field, (kind, dest) in sorted(entries[name].relocs.items()):
            if name == "w1a_start" and dest.name != "fprintf":
                continue
            require(kind == 4 and i32(entries[name].data,field) == 0, "stdio reference addend")
            if dest.name == options+"._OptionsStorage":
                require(dest.section and dest.section.name == ".bss" and dest.section.flags & WRITE
                        and dest.offset+8 <= dest.section.size, "stdio storage")
            else:
                require(dest.section is entries.get(dest.name) and dest.offset == 0,
                        "stdio reference owner")
            edges.append(dest.name)
        require(edges == expected, "unexpected stdio references")
    return entries


def _placed(image, public, sec, owner):
    """Anchor static functions to public symbols in the same input section."""
    bases = set()
    for sym in sec.symbols:
        if sym.storage==2 and sym.function and sym.name in public.rows:
            address, row = public.public_row(sym.name)
            name = Win(re.sub(r"^(?:[fi]\s+)+", "", row)).name
            require(Win(name)==Win(owner), "unexpected map owner for "+sym.name)
            bases.add(address-sym.offset)
    require(len(bases)==1, "unresolved or inconsistent public offsets in "+owner)
    base, = bases
    image.section(base,sec.size,code=True)
    return base


def _unwind(image, sym, start):
    frame = sym.section.frames.get(sym.offset)
    if not frame:
        require(start not in image.frames,"unexpected leaf frame "+sym.name)
        return sym.limit(), b""
    end, info, offset = frame
    expected, _ = unwind_record(info.data[offset:])
    linked = image.frames.get(start)
    require(linked and linked[0]==start+end-sym.offset and linked[1]%4==0 and
            image.read(linked[1],len(expected))==expected,"linked unwind mismatch "+sym.name)
    return end, expected


def _reference(public, bases, dest, actual):
    """Resolve COFF symbol addresses after subtracting the REL32 addend."""
    sec = dest.section
    if sec is None:
        require(public.public_row(dest.name)[0]==actual,"external relocation "+dest.name)
    elif sec.flags & EXECUTE:
        require(sec in bases and bases[sec]+dest.offset==actual,"code relocation "+dest.name)
    else:
        # Keep the identity of each private table across all users. Full
        # verification of its contents and initializer follows discovery.
        base = actual-dest.offset
        require(bases.setdefault(sec,base)==base,"inconsistent data relocation "+dest.name)
        public.image.section(base,sec.size,writable=bool(sec.flags & WRITE))
        if not sec.relocs and sec.data:
            require(public.image.read(base,sec.size)==sec.data,"changed literal "+dest.name)


def _literal(op, sec, at):
    """Classify the actual memory read or Crystal string behind a section LEA."""
    require(op.is_ip_rel_memory_operand and sec.flags & READ and not sec.flags & (WRITE|EXECUTE),
            "unexpected read-only data operand")
    length = ix.MemorySizeExt.size(op.memory_size)
    if op.mnemonic == ix.Mnemonic.LEA:
        tag, size, chars = unpack("III", sec.data, at)
        require(tag == 1 and chars <= size and span(sec.data, at+12+size, 1) == b"\0",
                "unclassified read-only address")
        length = size+13
    require(length > 0, "unknown literal width")
    data = span(sec.data, at, length)
    # A relocation can start before the literal and overlap its first byte.
    require(not any(field < at+length and field+(4 if 4<=kind<=9 else 8) > at
                    for field,(kind,_) in sec.relocs.items()), "relocated literal")
    return data


def _targets(image, bases, sym, refs):
    """Record ordered destination offsets and exact literal contents, independent of placement."""
    graph = Graph(sym)
    require({at-graph.start for at,_ in graph.relocations.values()} == {r[0] for r in refs},
            "unclassified consumer relocation "+sym.name)
    result = []
    for table in graph.tables.values():
        # Graph verifies the index bound and every COFF destination. Check
        # each linked slot in order, including duplicates and cold blocks.
        rva = bases[table.section]+table.offset
        size = 4*len(table.targets)
        raw = image.read(rva, size, code=table.section is graph.section)
        offsets = [target-graph.start for target in table.targets]
        start = bases[graph.section]+graph.start
        require(all(rva+i32(raw, 4*i) == start+offset for i,offset in enumerate(offsets)),
                "linked table destination "+sym.name)
        result.append(dict(pc=table.origin-graph.start, rva=rva, size=size, targets=offsets))
    origins = {t.origin for t in graph.tables.values()}
    for pc,(field,ref) in graph.relocations.items():
        sec = ref.section
        if pc in origins or sec is None or sec.name != ".rdata":
            continue
        op = graph.ins[pc]
        at = ref.offset+i32(graph.section.data,field)+op.next_ip-field-4
        data = _literal(op,sec,at)
        rva = bases[sec]+at
        require(image.read(rva,len(data)) == data, "changed linked literal "+sym.name)
        result.append(dict(pc=pc-graph.start,rva=rva,size=len(data),literal=digest(data)))
    return sorted(result, key=lambda row:row["pc"])


def _body(public, bases, sym):
    sec = sym.section
    start = bases[sec]+sym.offset
    end, unwind = _unwind(public.image,sym,start)
    require(sym.offset<end<=sym.limit()<=sec.size,"empty or overlapping body")
    original = bytearray(sec.data[sym.offset:end])
    linked = bytearray(public.image.read(start,len(original),code=True))
    refs = []
    consumer = symbol_name(sym.name) in TARGETS
    for field,(kind,dest) in sorted(sec.relocs.items()):
        if not sym.offset<=field<end:
            continue
        pos = field-sym.offset
        require(4<=kind<=9 and field+4<=end and (not refs or refs[-1][0]+4<=pos),
                "unexpected text relocation")
        addend = i32(original,pos)
        actual = start+pos+kind+i32(linked,pos)-addend
        _reference(public,bases,dest,actual)
        if consumer and dest.name == ".rdata":
            require(dest.section and dest.section.name == ".rdata", "unknown read-only section")
            # Compare the target below, allowing the section offset to move.
            addend = None
        refs.append([pos,kind,dest.name,addend])
        linked[pos:pos+4] = original[pos:pos+4] = bytes(4)
    require(linked==original,"changed linked code "+sym.name)
    data = _targets(public.image,bases,sym,refs) if consumer else []
    relative = [{k:v for k,v in row.items() if k!="rva"} for row in data]
    shape = digest(encode([digest(original),refs,digest(unwind),relative]))
    return dict(start=start,length=len(original),relocations=len(refs),shape=shape,data=data)


def inspect(image, public, objects, startup, debug):
    """Use original COFF basenames (not the archive ordinals) for map ownership."""
    bases, functions, helpers = {}, {}, {}
    for owner, path in objects:
        sections = read_coff(path)
        stem = Win(owner).stem
        if stem in HELPERS:
            names = [s.name for sec in sections if sec.flags & EXECUTE for s in sec.symbols
                     if s.storage==2 and s.function]
            expected = HELPERS[stem].split()
            if stem=="abi_shim":
                expected += ["w4_bad_"+reg for reg in REGISTERS]
            if stem=="w1a_check" and sum(bool(s.flags & EXECUTE and s.size) for s in sections)>1:
                expected = list(stdio_sections(sections))
            require(startup and stem not in helpers and sorted(names)==sorted(expected),
                    "helper inventory "+stem)
            helpers[stem] = names
        elif stem.startswith("_main"):
            require({s.name for s in sections if s.name in (".debug$S",".debug$T") and s.size}==
                    ({".debug$S",".debug$T"} if debug else set()),"Crystal debug mode")
        for sec in sections:
            if not sec.flags & EXECUTE or not sec.size:
                continue
            for sym in sec.symbols:
                if not sym.function:
                    continue
                name = symbol_name(sym.name)
                if stem not in HELPERS and name not in TARGETS and not name.startswith("probe_"):
                    continue
                if sec not in bases:
                    bases[sec] = _placed(image,public,sec,owner)
                key = stem+"/"+name if stem in HELPERS else name
                require(key not in functions,"duplicate target "+key)
                functions[key] = sym
    require(set(helpers)==(set(HELPERS) if startup else set()),"missing support objects")
    require({k for k in functions if "/" not in k}==TARGETS,"wrong half-float inventory")
    require(all(functions[k].offset in functions[k].section.frames for k in TARGETS),
            "missing half-float unwind record")
    records = {k:_body(public,bases,s) for k,s in sorted(functions.items())}
    if startup:
        placements = {s.section: bases[s.section] for k, s in functions.items() if "/" in k}
        helper_imports.verify(public, placements, startup=True)
    positions = sorted((v["start"],v["start"]+v["length"]) for v in records.values())
    require(all(x[1]<=y[0] for x,y in zip(positions,positions[1:])),"overlapping mapped bodies")
    ranges = [(r["rva"], "switch" if "targets" in r else "literal", r["size"])
              for rec in records.values() for r in rec["data"]]
    for key, rec in records.items():
        start = rec["start"]
        ranges.append((start, "code", rec["length"]))
        sym = functions[key]
        if sym.offset in sym.section.frames:
            _, info, offset = sym.section.frames[sym.offset]
            _, xdata, pdata = image.frames[start]
            ranges.extend(((xdata, "xdata", len(unwind_record(info.data[offset:])[0])),
                           (pdata, "pdata", 12)))
    check_relocations(image, ranges)
    return records


def _check(ref, path=None):
    require(set(ref)=={"path","sha256"} and Win(ref["path"]).is_absolute() and
            ".." not in Win(ref["path"]).parts and re.fullmatch("[0-9a-f]{64}",ref["sha256"]),
            "invalid file identity")
    if path is not None:
        require(path.stat().st_size and digest(path.read_bytes())==ref["sha256"],
                "stale captured file "+path.name)


def _driver(log, link, responses):
    """Reparse the actual verbose line, including any captured response file."""
    lines = [split_windows(s) for s in log.splitlines()
             if re.match(r'(?i)^\s*(?:"[^"]*cl\.exe"|cl\.exe)\s+',s)]
    require(len(lines)==1 and lines[0][0]==link["driver"],"wrong verbose MSVC driver")
    args, used = [], 0
    for arg in lines[0][1:]:
        if not arg.startswith("@"):
            args.append(arg)
            continue
        require(used<len(responses) and Win(link["cwd"])/arg[1:]==Win(link["responses"][used]["path"]),
                "unexpected response path")
        data = responses[used].read_bytes()
        text = data.decode("utf-16" if data.startswith((b"\xff\xfe",b"\xfe\xff")) else "utf-8-sig")
        args.extend(split_windows(text))
        used += 1
    require(used==len(responses) and args==link["args"],"verbose link order or flags")


def _commands(row, mode, role, stack, *, baseline=False):
    import capture
    cmd, helpers, link = row["command"], row["helper_commands"], row["link"]
    crystal, source, work = Win(cmd[0]), Win(cmd[2]), Win(row["image"]["path"]).parent
    startup = role=="startup"
    clang = Win(helpers[0][0]) if startup else None
    require(crystal.is_absolute() and crystal.name.lower()=="crystal.exe" and
            (not startup or (clang.is_absolute() and clang.name.lower()=="clang.exe")),
            "unexpected build tools")
    base = source.parents[1] if startup else source.parent
    require(base.is_absolute() and ".." not in source.parts and base.parts[-3:]==("tools","probes","win64_unwind")
            and Win(row["log"]["path"])==work/"build.log" and
            Win(link["libraries"][0]).parent==crystal.parent/"lib",
            "unexpected build paths")
    require(capture.commands(work,mode,role,crystal,clang,base,baseline=baseline)==(cmd,helpers)
            and cmd[3:5+len(MODES[mode])]==["-Dw1b_half_float","--verbose",*MODES[mode]],
            "command or mode mismatch")
    capture.audit(link,row["inputs"],row["image"],row["map"],mode,role)
    require(Win(row["inputs"][0]["path"]).name==
            ("_main.o0.obj" if mode in ("S4","M1") else "_main.o3.obj"),"wrong optimization level")
    for ref in (link["cl"],link["linker"],*link["library_files"]):
        _check(ref)
    require(link["cl"]["sha256"]==stack["cl_sha256"] and
            link["linker"]["sha256"]==stack["link_sha256"] and
            str(link["linker_help_exit"])==stack["link_help_exit"] and
            link["linker_version"]=="Microsoft (R) Incremental Linker Version "+stack["link"] and
            Win(link["driver"]).parents[3].name==stack["msvc"] and
            Win(link["sdk_paths"][0]).parents[1].name==stack["sdk"],
            "MSVC or SDK drift")


def _capture(folder, role, mode, stack, *, baseline=False):
    data = (folder/"inputs.json").read_bytes()
    row = decode(data)
    fixed = dict(schema="w4-layout-1",probe="half_float",mode=mode,role=role,native=True,executed=False)
    require(row.keys()==fixed.keys()|{"command","helper_commands","inputs","link","image","map","log"}
            and encode({k:row[k] for k in fixed})==encode(fixed),"wrong native capture role")
    link = row["link"]
    require(set(link)=={"args","cl","crystal_objects","cwd","driver","helpers","libraries","library_files",
                        "linker","linker_help_exit","linker_version","options","responses","sdk_paths"},
            "unknown link schema")
    _commands(row,mode,role,stack,baseline=baseline)
    objects = [folder/f"objects/{i:04d}.obj" for i in range(len(row["inputs"]))]
    responses = [folder/f"responses/{i:04d}.rsp" for i in range(len(link["responses"]))]
    files = {folder/"inputs.json",*objects,*responses,folder/"probe.exe",folder/"probe.map",folder/"build.log"}
    require({p for p in folder.rglob("*") if p.is_file()}==files,"layout member set")
    for ref,path in zip(row["inputs"]+link["responses"],objects+responses,strict=True):
        _check(ref,path)
    for key,name in (("image","probe.exe"),("map","probe.map"),("log","build.log")):
        _check(row[key],folder/name)
    _driver((folder/"build.log").read_text(encoding="utf-8",errors="replace"),link,responses)
    image = Image(folder/"probe.exe")
    public = PublicMap(folder/"probe.map",image)
    header = unpack("I",image.data,60)[0]+24
    entry = unpack("I",image.data,header+16)[0]
    require(entry==public.public_row("wmainCRTStartup")[0] and b"w1a_offline_only.dll" not in image.data.lower(),
            "wrong startup image")
    image.section(entry,1,code=True)
    pairs = [(Win(i["path"]).name,p) for i,p in zip(row["inputs"],objects,strict=True)]
    bodies = inspect(image,public,pairs,role=="startup","--no-debug" not in MODES[mode])
    return link, dict(receipt=digest(data),image=row["image"]["sha256"],map=row["map"]["sha256"],
                      objects=len(objects),entry=entry,frames=len(image.frames),bodies=bodies)


def verify(root: Path, *, stack, baseline=False):
    """Replay all 14 layout captures. The caller checks transport and job identity."""
    require(not root.is_symlink() and not any(p.is_symlink() for p in root.rglob("*")),
            "unexpected link in layout archive")
    require({p.name for p in root.iterdir()}==set(ROLES) and
            all({p.name for p in (root/r).iterdir()}==set(MODES) for r in ROLES),
            "expected both consumers in all seven modes")
    images, libraries, caches = {}, {}, set()
    for mode in MODES:
        for role in ROLES:
            link, item = _capture(root/role/mode,role,mode,stack,baseline=baseline)
            cache = Win(link["cwd"]).parent
            require(cache not in caches,"reused Crystal cache")
            caches.add(cache)
            for lib in link["library_files"]:
                name = Win(lib["path"]).name.lower()
                require(libraries.setdefault(name,lib)==lib,"changed explicit library "+name)
            images[role+"/"+mode] = item
        a,b = (images[r+"/"+mode]["bodies"] for r in ROLES)
        for name in sorted(TARGETS):
            require(a[name]["shape"]==b[name]["shape"],"consumer difference "+mode+" "+name)
    return dict(stage="build-only",executed=False,images=images,
                libraries={k:v["sha256"] for k,v in libraries.items()})
