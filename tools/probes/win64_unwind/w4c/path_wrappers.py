"""Offline linked observer comparison after strict path_linked replay.

Decision 104 links differ in .text by the marked kernels and alignment.
Project each remaining instruction into the other layout. Keep the original
encoding, moving only decoded PC-relative fields to their exact new targets.
The caller authenticates both images, MAPs and the independent COFF proof.
"""
from bisect import bisect_right
from collections import Counter
from pathlib import Path
import struct
import sys

import iced_x86 as ix

sys.path.insert(0,str(Path(__file__).resolve().parent))
from layout import Image, PublicMap
import image_reloc
from inventory import digest, encode, require
from w1a_binary import EXECUTE, i32, unpack
from w1b_graph import decode, padding


def _padding(image, end):
    limit = (end+15)&~15
    if limit>end:
        # MSVC fills the M-mode module boundary with INT3, LLVM uses NOPs.
        require(all(padding(op) for op in ix.Decoder(64,image.read(end,limit-end,code=True))),
                "unexpected path kernel padding")
    return limit


class _Projection:
    """A piecewise translation derived only from sections and verified kernel spans."""
    def __init__(self, a, b, roles):
        self.parts = []
        self.text = []
        require(a.base==b.base and a.sections.keys()==b.sections.keys() and
                a.sections[2].name==".rdata","path image layout")
        for i,x in a.sections.items():
            y = b.sections[i]
            require(x.name==y.name and x.flags==y.flags,"path section mismatch")
            if i==1:
                require(x.name==".text" and x.flags & EXECUTE,"path code section")
            else:
                require(x.size==y.size and not x.flags & EXECUTE,"path data layout")
                self.parts.append((x.rva,x.rva+x.size,y.rva))
        left,right = a.sections[1],b.sections[1]
        p,q = left.rva,right.rva
        plain,marked = (roles[r]["kernels"] for r in ("plain","companion"))
        require(plain.keys()==marked.keys(),"path kernel inventory")
        for name,row in sorted(plain.items(),key=lambda kv:kv[1]["start"]):
            other = marked[name]
            self._span(p,q,row["start"],other["start"])
            self.parts.append((row["start"],row["start"]+1,other["start"]))
            p,q = _padding(a,row["end"]),_padding(b,other["end"])
        self._span(p,q,left.rva+left.size,right.rva+right.size)
        self.parts.sort()
        self.starts = [p for p,_,_ in self.parts]

    def _span(self, p, q, end, stop):
        require(end-p==stop-q>=0,"unexpected code growth outside kernels")
        if p<end:
            self.parts.append((p,end,q))
            self.text.append((p,end,q))

    def __call__(self, address):
        if address in (0,60):  # CRT references to MZ and e_lfanew.
            return address
        start,end,target = self.parts[bisect_right(self.starts,address)-1]
        require(start<=address<end,f"unmapped path destination {address:#x}")
        return address-start+target


def _pointers(image):
    """Keep both the location and pointee of each loader-adjusted pointer."""
    result = {}
    for page,block in image_reloc.blocks(image_reloc.directory(image)):
        for entry, in struct.iter_unpack("<H",block):
            if not entry:
                continue
            at = page+(entry&4095)
            section, = [s for s in image.sections.values() if s.rva<=at and at+8<=s.rva+s.size]
            require(entry>>12==10 and at not in result and not section.flags & EXECUTE,
                    "path loader fixup")
            result[at] = unpack("Q",section.data,at-section.rva)[0]-image.base
    return result


def _imports(public):
    slots = {}
    for name in public.rows:
        if name.startswith("__imp_"):
            at,_ = public.public_row(name)
            dll,fn = public.image.import_name(at)
            require(fn==name[6:] and at not in slots,"path import slot")
            slots[at] = (dll,fn)
    return slots


def _string_width(section, at):
    # LEA has no memory operand width. A Crystal String literal in these
    # observers is a type word, bytesize, character count, payload and NUL.
    # Do not infer an extent for switch tables, pointers or arbitrary blobs.
    offset = at-section.rva
    available = len(section.data)-offset
    if available >= 13:
        tag, size, chars = struct.unpack_from("<III", section.data, offset)
        if tag == 1 and chars <= size <= available-13 and section.data[offset+12+size] == 0:
            return 13+size
    return 0


def _project_code(a, b, move, pointers, imports):
    stats = Counter()
    for start,end,target in move.text:
        raw = bytearray(a.read(start,end-start,code=True))
        decoder = ix.Decoder(64,raw,ip=start)
        for op in decoder:
            require(not op.is_invalid,"invalid path observer instruction")
            if op.is_ip_rel_memory_operand:
                fields = decoder.get_constant_offsets(op)
                offset,size = fields.displacement_offset,fields.displacement_size
                at = op.ip_rel_memory_address
                stats["rip_operands"] += 1
                data = a.sections[2]
                width = ix.MemorySizeExt.size(op.memory_size)
                if data.rva<=at<data.rva+data.size:
                    if at in pointers or at in imports:
                        require(width==8 or op.mnemonic==ix.Mnemonic.LEA,"partial observer pointer")
                    elif width:
                        require(a.read(at,width)==b.read(move(at),width),"path observer literal")
                        stats["literal_reads"] += 1
                    elif op.mnemonic==ix.Mnemonic.LEA:
                        extent = max(_string_width(data,at),_string_width(b.sections[2],move(at)))
                        if extent:
                            require(a.read(at,extent)==b.read(move(at),extent),"path observer string")
                            stats["string_addresses"] += 1
            elif op.op0_kind==ix.OpKind.NEAR_BRANCH64:
                fields = decoder.get_constant_offsets(op)
                offset,size = fields.immediate_offset,fields.immediate_size
                at = op.near_branch_target
                stats["branches"] += 1
            else:
                continue
            require(size in (1,4),"unsupported path displacement")
            displacement = move(at)-(target+op.next_ip-start)
            i = op.ip-start+offset
            raw[i:i+size] = displacement.to_bytes(size,"little",signed=True)
        observed = b.read(target,len(raw),code=True)
        if raw!=observed:
            offset = next(i for i,v in enumerate(raw) if v!=observed[i])
            raise ValueError(f"changed path code or destination at companion RVA {target+offset:#x}")
        stats["text_bytes"] += len(raw)
    return stats


def _locations(left, right, move, roles):
    """Check named functions including private static MAP symbols and all frame placements."""
    def named(public, role):
        return sorted((k,rva,owner.replace(role+".obj","path.obj"))
                      for k,rows in public.rows.items() if not k.startswith("W4_point_")
                      for index,_,rva,owner in rows if index==1)
    names = named(left,"plain")
    require([(k,move(rva),owner) for k,rva,owner in names]==named(right,"companion"),
            "path text MAP identity")
    a,b = left.image,right.image
    ends = {v["start"]:roles["companion"]["kernels"][k]["end"]
            for k,v in roles["plain"]["kernels"].items()}
    require(len(a.frames)==len(b.frames),"changed path frame inventory")
    for s,(end,xdata,pdata) in a.frames.items():
        stop = ends[s] if s in ends else move(end-1)+1
        require(b.frames.get(move(s))==(stop,move(xdata),move(pdata)),"path frame placement")
        size = 4+4*((a.read(xdata,4)[2]+1)//2)
        require(a.read(xdata,size)==b.read(move(xdata),size),"path frame unwind slots")
    return {decode(k):left.public_row(k)[0] for k,_,_ in names if len(left.rows[k])==1}


def _kernel_edges(public, kernels):
    """Use the common assembly line to identify each external transfer despite branch growth."""
    labels = {public.public_row(k)[0]:k for k in public.rows if k.startswith("W4_point_")}
    edges = {}
    for name,row in kernels.items():
        start,end = row["start"],row["end"]
        for op in ix.Decoder(64,public.image.read(start,end-start,code=True),ip=start):
            if op.is_call_near or op.is_jmp_short_or_near and not start<=op.near_branch_target<end:
                require(op.ip in labels,"missing path transfer label")
                edges[name,labels[op.ip],op.mnemonic] = op.near_branch_target
    return edges


def _switch(a, b, move, ops, index):
    # In S1 and S2 invoke contains three guarded tables for backend selection.
    seq = ops[index-6:index+1]
    require(len(seq)==7 and [op.mnemonic for op in seq]==[
        ix.Mnemonic.CMP,ix.Mnemonic.JA,ix.Mnemonic.MOV,ix.Mnemonic.LEA,
        ix.Mnemonic.MOVSXD,ix.Mnemonic.ADD,ix.Mnemonic.JMP] and
        seq[0].immediate8==7 and seq[3].is_ip_rel_memory_operand,"path dispatch table shape")
    table = seq[3].ip_rel_memory_address
    def targets(image, base):
        return [base+d for d in unpack("8i",image.read(base,32),0)]
    labels = targets(a,table)
    require([move(t) for t in labels]==targets(b,move(table)),"changed path dispatch table")
    return labels


def _reachable(a, b, move, start):
    """Static normal-flow reachability. Model calls as returning, never predict predicates."""
    ops = list(ix.Decoder(64,a.read(start,a.frames[start][0]-start,code=True),ip=start))
    indices = {op.ip:i for i,op in enumerate(ops)}
    todo,seen,tables = [start],{},0
    flow = ix.FlowControl
    while todo:
        at = todo.pop()
        if at in seen:
            continue
        require(at in indices,"path wrapper branch off instruction boundary")
        i = indices[at]
        seen[at] = op = ops[i]
        if op.flow_control==flow.INDIRECT_BRANCH:
            todo.extend(_switch(a,b,move,ops,i))
            tables += 1
        elif op.is_jmp_short_or_near:
            if start<=op.near_branch_target<ops[-1].next_ip:
                todo.append(op.near_branch_target)
        elif op.flow_control in (flow.NEXT,flow.CALL,flow.INDIRECT_CALL,flow.CONDITIONAL_BRANCH):
            todo.append(op.next_ip)
            if op.flow_control==flow.CONDITIONAL_BRANCH:
                todo.append(op.near_branch_target)
        else:
            require(op.flow_control in (flow.RETURN,flow.INTERRUPT,flow.EXCEPTION),"path wrapper flow")
    return seen,tables


def _bracket(seen, begin, invoke, end):
    """Both trace settings use a distinct, straight-line logger interval, possibly with a jump."""
    calls = {op.ip:op.near_branch_target for op in seen.values() if op.is_call_near
             and op.near_branch_target in (begin,invoke,end)}
    require(Counter(calls.values())==Counter({begin:2,invoke:2,end:2}),"path logger calls")
    covered = set()
    for pc,dst in calls.items():
        if dst!=begin:
            continue
        for expected in (begin,invoke,end):
            while pc in seen and not seen[pc].is_call_near:
                op = seen[pc]
                require(pc not in covered and (op.is_jmp_short_or_near or op.flow_control==ix.FlowControl.NEXT),
                        "interrupted path interval")
                covered.add(pc)
                pc = op.near_branch_target if op.is_jmp_short_or_near else op.next_ip
            require(pc not in covered and calls.get(pc)==expected,"path logger call order")
            covered.add(pc)
            pc = seen[pc].next_ip


def _operating(a, b, move, names, imports, run, seen):
    """Follow direct IO and process paths to the corresponding KERNEL32 import stubs."""
    system = {names[k]:k for k in ("GetCurrentProcess","GetProcessTimes","GetCurrentProcessId",
                                    "ReadFile","WriteFile")}
    helpers = {s:k for k,s in names.items() if k.startswith(("*IO::FileDescriptor",
               "*Crystal::EventLoop::IOCP#write","*Process::pid:","*Crystal::System::Process::pid:"))}
    queue,visited,paths = [(run,[])],set(),{}
    for s,chain in queue:
        if s in visited:
            continue
        visited.add(s)
        if s in system:
            stub = a.read(s,6,code=True)
            require(stub[:2]==b"\xff\x25" and
                    imports.get(s+6+i32(stub,2))==("KERNEL32.dll",system[s]),"wrong path system stub")
            paths[system[s]] = chain
            continue
        if s==run:
            ops = seen.values()
        elif s in a.frames:
            ops = _reachable(a,b,move,s)[0].values()
        else:
            # Optimized multi-module Process::pid ends in a frameless tail jump.
            op = ix.Decoder(64,a.read(s,5,code=True),ip=s).decode()
            if not op.is_jmp_near:
                continue
            ops = (op,)
        for op in ops:
            if op.is_call_near or op.is_jmp_short_or_near:
                t = op.near_branch_target
                if t in helpers or t in system:
                    queue.append((t,chain+[op.ip]))
    require(set(paths)==set(system.values()),"missing path process or IO route")
    return paths


def _routes(a, b, move, names, imports, proof):
    def one(prefix):
        hits = [s for n,s in names.items() if n.startswith(prefix)]
        require(len(hits)==1 and hits[0] in a.frames,"path wrapper entry "+prefix)
        return hits[0]
    inlined = proof["mode"] in ("S1","S2")
    main = names["__crystal_main"]
    run = main if inlined else one("*PathCalls@PathCalls::run:")
    invoke = one("*PathCalls@PathCalls::invoke<")
    begin,end = names["w4_path_begin"],names["w4_path_end"]
    require(begin==proof["roles"]["plain"]["base"] and end==begin+29,"path wrapper logger")
    kernel = {n:v["start"] for n,v in proof["roles"]["plain"]["kernels"].items()}
    siblings = {"fp16_dot_f32_avx512","fp16_from_f32_f16c_128"}
    choices = {}
    expected = {s:[] for s in (main,run,invoke)}
    if run!=main:
        expected[main].append(run)
    expected[run].extend([begin,invoke,end]*2)
    for op in ("to_f32","from_f32","dot_f32","add","div"):
        prefix = "*SIMD::FP16::"+op
        traced = one(prefix+"_traced<")
        owner = invoke
        if not inlined:
            owner = one(prefix+":backend<")
            expected[invoke].append(owner)
            expected[owner] = []
        expected[owner].append(traced)
        expected[traced] = []
        tiers = ("avx512","avx2_f16c_fma","avx2_f16c") if op=="dot_f32" else (
            "avx512fp16" if op in ("add","div") else "avx512","avx2_f16c","f16c_128")
        for tier in tiers:
            n = "fp16_"+op+"_"+tier
            at = one("*SIMD::HalfFloatDetail::"+n+"<")
            require(n in siblings or at==kernel.get(n),"wrong wrapper kernel identity")
            choices[at] = op
            expected[owner].append(at)
            expected[traced].append(at)
    watched = {t for targets in expected.values() for t in targets}
    sites,tables = [],0
    for s,targets in expected.items():
        seen,count = _reachable(a,b,move,s)
        tables += count
        if s==run:
            _bracket(seen,begin,invoke,end)
            system_paths = _operating(a,b,move,names,imports,run,seen)
        direct = [(pc,op.near_branch_target) for pc,op in sorted(seen.items())
                  if (op.is_call_near or op.is_jmp_short_or_near) and op.near_branch_target in watched]
        require(Counter(t for _,t in direct)==Counter(targets),f"path wrapper routes at {s:#x}")
        for op in set(choices.values()):
            require([t for _,t in direct if choices.get(t)==op]==[t for t in targets if choices.get(t)==op],
                    "path dispatch tier order")
        sites.extend((s,pc,t,move(pc),move(t)) for pc,t in direct)
    require(tables==(3 if inlined else 0) and len(kernel)==13,"path wrapper scope")
    return dict(inlined=inlined,wrappers=len(expected),dispatch_tables=tables,
                kernel_sites=sum(t in kernel.values() for _,_,t,_,_ in sites),
                routes=len(sites),route_digest=digest(encode(sites)),system_sites=system_paths)


def verify(folder, proof):
    """Accept only strict proofs from the caller's independent build replay."""
    roles = proof["roles"]
    def load(role):
        path = Path(folder)/role
        image = Image(path.with_suffix(".exe"))
        link_map = path.with_suffix(".map")
        row = roles[role]
        require(not row["unresolved"] and digest(image.data)==row["image"] and
                digest(link_map.read_bytes())==row["map"],"stale path wrapper input")
        return PublicMap(link_map,image,include_static=True)
    left,right = load("plain"),load("companion")
    a,b = left.image,right.image
    move = _Projection(a,b,roles)
    pointers,imports = _pointers(a),_imports(left)
    require({move(k):move(v) for k,v in pointers.items()}==_pointers(b),"path pointer placement")
    require({move(k):v for k,v in imports.items()}==_imports(right),"path DLL slot identity")
    stats = _project_code(a,b,move,pointers,imports)
    names = _locations(left,right,move,roles)
    calls = _kernel_edges(left,roles["plain"]["kernels"])
    require({k:move(v) for k,v in calls.items()}==_kernel_edges(right,roles["companion"]["kernels"]),
            "changed path kernel callee")
    routes = _routes(a,b,move,names,imports,proof)
    return dict(mode=proof["mode"],**routes,**stats,imports=len(imports),pointers=len(pointers),
                frames=len(a.frames),kernel_transfers=len(calls),
                holds=["live DLL resolution and writable state","indirect calls and selector outcomes",
                       "unread data, exception handlers and runtime execution"],
                executed=False,qualification_credit=False)
