"""Test-only vector-load markers. Mirror sources outside the checkout."""
import argparse
import bisect
from collections import Counter
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
import iced_x86 as ix
import w1b, w1c, w1c_public as public
from w1a_build import HERE, write, verify_inputs, digest
from w1a_binary import require
from w1b_graph import catalog, Graph
from w1b_frame import Frame
from w1b_image import Linked

KERNELS=sorted(w1b.expected("distances"))
NAMES=[k.split("::")[-1].split("<")[0] for k in KERNELS]
LOAD=re.compile(r'v(?:mov|cvt)\w+ [^\n"]*?\([^\n"]*?\), %[xyz]mm\d+(?=[ \t]*$)',re.M)


def instrument(text):
    # A constant store does not consume a register or change arithmetic flags.
    # Ignore LUT and mask initialization and masked sub-vector loads.
    parts=text.split("def self.")
    for i,chunk in enumerate(parts[1:],1):
        method=chunk.split("(")[0]
        key=NAMES.index(method)+1
        def add(m):
            op=m[0]
            if "%xmm" in op:
                # Four packed floats are widened to four doubles. The short
                # path loads XMM first. The long path uses a memory conversion.
                reg=op.rsplit("%xmm",1)[1]
                require(method.startswith("cosine_parts_f32_avx2") and op.startswith("vmovups ") and
                        chunk[m.end():].lstrip().startswith(f"vcvtps2pd %xmm{reg}, %ymm{reg}\n"),
                        "unproven narrow load in "+method)
            if method in ("hamming_bits_avx2","bit_set_counts_avx2") and ", $" not in op:
                return op
            return op+f"\n           movl \u0024\u0024{key}, w2_vector_hit(%rip)"
        parts[i]=LOAD.sub(add,chunk)
        require("w2_vector_hit" in parts[i], "no full vector witness for "+method)
    return "def self.".join(parts)


def companion(dest):
    dest.mkdir()
    repo=HERE.parents[2]
    shutil.copytree(repo/"src",dest/"src")
    for tier in ("avx2","avx512"):
        path=dest/"src/simd/backends/x86"/tier/"distances.cr"
        path.write_text(instrument(path.read_text()),encoding="utf8")
    location=dest/HERE.relative_to(repo)
    location.mkdir(parents=True)
    for filename in ("distances.cr","w1c_public.cr"):
        shutil.copyfile(HERE/filename,location/filename)
    return location/"w1c_public.cr"


def graph_digest(g,marked,strip_cleanup=False):
    # Keep every non-padding instruction. Compare relative branches by index
    # and references by symbol. Linked.verify checks relocation destinations.
    hits=[]
    kept=[]
    for ins in g.reached:
        ref=g.relocations.get(ins.ip)
        if ref and ref[1].name=="w2_vector_hit":
            require(marked and g.name in KERNELS and ins.mnemonic==ix.Mnemonic.MOV and
                    ins.op1_kind==ix.OpKind.IMMEDIATE32 and ins.immediate32==KERNELS.index(g.name)+1 and
                    ins.is_ip_rel_memory_operand and kept and kept[-1].next_ip==ins.ip and
                    (str(kept[-1]).startswith(("vmov","vcvt"))) and
                    kept[-1].op1_kind==ix.OpKind.MEMORY and not kept[-1].has_op_mask,
                    "unbound vector marker "+g.name)
            hits.append(ins.ip-g.start)
        elif strip_cleanup and ins.mnemonic==ix.Mnemonic.VZEROUPPER:
            continue
        elif ins.mnemonic!=ix.Mnemonic.NOP:
            kept.append(ins)
    positions=[i.ip for i in kept]
    def ordinal(pc):return bisect.bisect_left(positions,pc)
    code=[]
    for i in kept:
        if i.ip in g.calls or i.ip in g.tails:
            code.append([i.mnemonic,g.calls.get(i.ip,g.tails.get(i.ip))])
        elif i.ip in g.tables:
            code.append([str(i),[ordinal(t) for t in g.tables[i.ip].targets]])
        elif i.op0_kind==ix.OpKind.NEAR_BRANCH64:
            code.append([i.mnemonic,ordinal(i.near_branch_target)])
        elif i.is_ip_rel_memory_operand:
            ref=g.relocations.get(i.ip)
            op=i.copy()
            op.memory_displacement=0
            code.append([str(op),ref[1].name if ref else "local table"])
        else:
            code.append(str(i))
    raw=json.dumps([code,Frame(g).info],sort_keys=True).encode()
    return hashlib.sha256(raw).hexdigest(),hits


def compare(original,marked,exe,mp,mode):
    original_index,secs=catalog(original)
    _,kernels,scope,_,_,_=w1b.inventory(original_index,secs,"distances",mode)
    index,sections=catalog(marked)
    linked=Linked(exe,mp,sections,index)
    checked={}
    for name,g in scope.items():
        alt=Graph(index[name])
        proof=linked.verify(alt,Frame(alt))
        before,_=graph_digest(g,False)
        after,marks=graph_digest(alt,True)
        require(before==after,"different companion code: "+name)
        require(bool(marks)==(name in kernels),"wrong companion marker set")
        checked[name]=dict(plain=before,companion=after,marks=marks,linked=proof)
        if name in kernels:
            checked[name]["without_cleanup"]=graph_digest(g,False,True)[0]
    return checked


def predict(k,backend,n,features):
    suffix=public.suffix(k,backend,features)
    if not suffix.startswith("avx"):
        return 0
    wide=suffix.startswith("avx512")
    if k<7:
        name="hamming_bytes" if k==1 else "hamming_bits" if k in (0,4) else "bit_set_counts"
        limit=(64 if wide else 32)//(8 if k>=4 else 1)
    else:
        name=("cosine_parts" if k>=13 else "l2_squared" if k>=9 else "dot")+("_f32" if k%2 else "_f64")
        limit=(8 if wide else 4)*(2 if k<13 and k%2 else 1)
    return NAMES.index(name+"_"+suffix)+1 if n>=limit else 0


def source_inputs(folder):
    receipt=json.loads((folder/"inputs.json").read_bytes())
    verify_inputs(receipt)
    return receipt,[Path(f["path"]) for f in receipt["inputs"][:receipt["link"]["crystal_objects"]]]


def compare_consumers(root,mode,exe,mp,marked):
    """The linked public graph must survive instrumentation. Every measured
    kernel must also have the same normalized body across the three consumers."""
    receipts={}
    for group,folder in (("normal",root/"public"/mode),("frames",root/mode/"distances"),
                         ("abi",root/"abi"/mode)):
        inp,objs=source_inputs(folder)
        if group=="normal":
            checked=compare(objs,marked,exe,mp,mode)
        else:
            idx,_=catalog(objs)
            for k in KERNELS:
                shape,_=graph_digest(Graph(idx[k]),False)
                require(checked[k]["plain"]==shape,"different "+group+" target: "+k)
                checked[k][group]=shape
        receipts[group]=inp["image"]["sha256"]
    return dict(images=receipts,graphs=checked)


def capture(root,mode,compiler):
    folder=root/"witness"/mode
    paths,exe,mp,inp=public.build(folder,mode,compiler,witness=True)
    check=compare_consumers(root,mode,exe,mp,[*paths,folder/"public.obj"])
    check.update(image=inp["image"]["sha256"],mode=mode)
    write(folder/"comparison.json",check)
    for mask in public.MASKS:
        normal=root/"public"/mode/(mask+".normal.json.gz")
        with gzip.open(normal) as stream:
            plain=json.load(stream)
        requests=[r[1:5] for r in plain["results"]]
        sample=public.invoke(exe,mask,False,requests,witness=True)
        sample.update(mask=mask,mode=mode,image=check["image"],ordinary_sha256=digest(normal))
        with gzip.GzipFile(str(folder/(mask+".json.gz")),"wb",mtime=0) as stream:
            stream.write(json.dumps(sample,separators=(",",":")).encode())
    verify_inputs(inp)
    return review(root,mode)


def review(root,mode):
    folder=root/"witness"/mode
    def read(path):return json.loads(path.read_bytes())
    check=read(folder/"comparison.json")
    inp=read(folder/"inputs.json")
    cmd=inp["commands"][-1]
    require(check["mode"]==mode and check["image"]==inp["image"]["sha256"] and
            inp["link"]["helpers"]==1 and (inp["link"]["crystal_objects"]>1)==mode.startswith("M") and
            inp["link"]["options"]==public.OPTIONS.get(mode,[]) and
            cmd[3:cmd.index("--link-flags")]==["--verbose",*w1b.MODES[mode]],"wrong witness build")
    pubs=root/"public"/mode
    require(check["images"]=={name:read(path/"inputs.json")["image"]["sha256"] for name,path in
            (("normal",pubs),("frames",root/mode/"distances"),("abi",root/"abi"/mode))},
            "witness bound to a different executable")
    with gzip.open(pubs/"cases.json.gz") as src:
        plain_graphs=json.load(src)["bodies"]
    require(set(check["graphs"])==set(plain_graphs),"missing witness graph")
    for name,g in check["graphs"].items():
        require(g["plain"]==g["companion"] and re.fullmatch("[0-9a-f]{64}",g["plain"]) and
                bool(g["marks"])==(name in KERNELS),"unmatched graph")
        if name in KERNELS:
            require(g["frames"]==g["abi"]==g["plain"] and
                    [r[0] for r in g["linked"]["references"] if r[2]=="w2_vector_hit"]==g["marks"],
                    "unmatched kernel shape or vector hit")
    counts=Counter()
    seen=set()
    calls=0
    for mask in public.MASKS:
        other=pubs/(mask+".normal.json.gz")
        with gzip.open(other) as src:plain=json.load(src)
        with gzip.open(folder/(mask+".json.gz")) as src:witness=json.load(src)
        require(witness["ordinary_sha256"]==digest(other) and witness["header"]==plain["header"] and
                witness["image"]==check["image"] and (witness["mask"],witness["mode"])==(mask,mode),
                "unbound companion sample")
        features=public.enabled(plain["header"][0],mask)
        for sample,row in zip(witness["results"],plain["results"],strict=True):
            require(sample[:-1]==row,"companion and ordinary result differ")
            idx,k,backend,n,special,*_=row
            expected=predict(k,backend,n,features)
            require(sample[-1]==expected,
                    f"wrong vector route {mode} {mask} {k}/{backend}/{n}/{special}: {sample[-1]} vs {expected}")
            if expected:
                counts[NAMES[expected-1]]+=1
                if n>=545 and not special:seen.add(NAMES[expected-1])
            calls+=1
    held=read(root/"abi"/"summary.json")["modes"][mode]["held"]
    require(set(counts)==seen==set(NAMES)-held.keys(),"missing positive full-vector target")
    return dict(calls=calls,positive=sum(counts.values()),by_target=dict(counts),
                image=check["image"],compared=len(plain_graphs))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--role",required=True,choices=w1c.DISTANCE_ROLES)
    args=parser.parse_args()
    require(os.name=="nt","requires Windows")
    root=args.root.resolve()
    folder=root/"witness"
    folder.mkdir()
    compiler=shutil.which("crystal")
    result=dict(binding=w1c.binding(args.role),status="held",modes={})
    try:
        for mode in w1b.MODES:
            row=capture(root,mode,compiler)
            result["modes"][mode]=row
            print(mode,row["positive"],"observed full-vector calls on",len(row["by_target"]),"targets",flush=True)
        result["status"]="complete"
    finally:
        write(folder/"summary.json",result)


if __name__=="__main__":
    main()
