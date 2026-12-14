"""Public route controls. Distinguish dispatch observations from numerical witnesses."""
import argparse
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
import w1b
import w1c
from w1a_binary import require
from w1a_build import (HERE, MODES, OPTIONS, TARGET, clean_env, digest, record, write,
                       link_manifest, verify_inputs)

ROOTS = ("hamming_bits","hamming_bytes","jaccard_bits","tanimoto_distance_bits",
         "hamming_bits_u64","jaccard_bits_u64","tanimoto_distance_bits_u64",
         "dot_f32","dot_f64","l2_squared_f32","l2_squared_f64","l2_f32","l2_f64",
         "cosine_similarity_f32","cosine_similarity_f64","cosine_distance_f32","cosine_distance_f64")
BACKENDS = {0:"Auto",1:"Scalar",2:"SSE2",3:"AVX2",5:"SSE41",6:"AVX512"}
SSE2,SSSE3,SSE41,AVX2,POPCNT,AVX512,FMA,VPOP = 1,2,4,8,16,32,512,2048
KNOWN=SSE2|SSSE3|SSE41|AVX2|POPCNT|AVX512|FMA|VPOP
DISABLE={"clear":0,"all":KNOWN,"popcnt":POPCNT,"vpopcnt":VPOP,"avx512":AVX512|VPOP,
         "avx2":AVX2|FMA|AVX512|VPOP,"fma":FMA|AVX512|VPOP,"ssse3":SSSE3|SSE41}
MASKS=("clear","fma","avx512","avx2","popcnt","vpopcnt","all","vpopcnt,popcnt",
       "avx512,popcnt","avx2,ssse3","avx2,ssse3,popcnt")
LAYOUTS=("S1","M3")


def enabled(cpu,mask):
    bits=cpu&KNOWN
    for item in mask.split(","):
        bits &= ~DISABLE[item]
    return bits


def supported(features,backend):
    needed={0:0,1:0,2:SSE2,3:AVX2,5:SSE2|SSSE3|SSE41,6:AVX2|AVX512}[backend]
    return (features&needed)==needed


def suffix(k,backend,f):
    tier={0:4,1:0,2:1,3:3,5:2,6:4}[backend]
    a=tier>=3 and supported(f,3)
    z=tier>=4 and supported(f,6)
    narrow=tier>=1 and supported(f,2)
    if k==1:
        prefix="avx512" if z else "avx2" if a else "sse2" if narrow else ""
        return prefix+("_popcnt" if tier>=2 and f&POPCNT else "_swar") if prefix else "scalar"
    if k<7:
        if z and f&VPOP: return "avx512"
        if a: return "avx2"
        if tier>=2 and narrow and f&SSSE3: return "ssse3"
        return "popcnt" if tier>=2 and f&POPCNT else "scalar"
    if z and f&FMA: return "avx512_fma"
    if a: return "avx2_fma" if f&FMA else "avx2"
    return "sse2" if narrow else "scalar"


def lengths(k):
    limits = (8,16,32,64,128,256,512,1024) if k<7 else (4,8,16,32,64,128,256)
    result={0,1,7,24,33,63,65,257,281,545,4097}
    for n in limits:
        result.update((n-1,n,n+1,2*n+1))
    return sorted(result)


def cases(f):
    for k in range(len(ROOTS)):
        for backend in BACKENDS:
            if not supported(f,backend):
                continue
            for n in lengths(k):
                yield k,backend,n,0
            yield k,backend,65,3
            if k>=7:
                yield k,backend,33,4
    if supported(f,3):
        yield 7,3,24,1
    for backend in (1,2,3):
        if supported(f,backend) and (backend!=3 or not f&FMA):
            yield 7,backend,24,2


def event(k,backend,n,ran):
    if not n:
        return None
    name=ROOTS[k].removesuffix("_u64").replace("l2_f","l2_squared_f").replace("cosine_distance","cosine_similarity")
    return f"simd: SIMD.{name} n={n} backend={BACKENDS[backend]} ran={ran} done=-"


def oracle(k,backend,n,special,ran):
    if special==1:
        return 2.0**-24 if ran=="avx2_fma" else 0.0
    if special==2:
        return {"scalar":2.0,"sse2":3.0,"avx2":1.0}[ran]
    if special==4:
        return math.nan
    zero=not n or special==3
    if k in (0,1,4):
        return 0 if zero else n*(1 if k==1 else 32 if k==4 else 4)
    if k in (2,5):return 1.0 if zero else 1.0/3.0
    if k in (3,6):return 0.0 if zero else 2.0/3.0
    if k in (7,8):return 0.0 if zero else 2.0*n
    if k in (9,10):return 0.0 if zero else float(n)
    if k in (11,12):return 0.0 if zero else math.sqrt(n)
    return float(not zero) if k<15 else float(zero)


def check_result(k,value,wanted):
    if k in (0,1,4):
        require(value==wanted,"integer result mismatch")
        return
    single=k in (7,9,11)
    fmt="<f" if single else "<d"
    raw=value.to_bytes(4 if single else 8,"little")
    number=struct.unpack(fmt,raw)[0]
    require(math.isnan(number) if math.isnan(wanted) else
            (abs(number-wanted)<=1e-14 if k>=13 else raw==struct.pack(fmt,wanted)),
            f"wrong {ROOTS[k]} result {number} != {wanted}")


def validate_sample(s,mask,traced,reference,hardware):
    f=enabled(hardware,mask)
    require(len(s["header"])==4 and s["header"][0]==hardware and s["header"][1]&KNOWN==f and
            s["header"][2:]==[int(traced),0],"unexpected CPU, mask, trace or rounding")
    expected=list(cases(f))
    results=s["results"]
    require(len(results)==len(expected)>0,"missing or extra public call")
    observed=set()
    positive=set()
    witnesses={}
    for idx,k,b,n,special,value,actual in results:
        require(idx not in observed and 0<=idx<len(expected) and (k,b,n,special)==expected[idx],
                "duplicate or unexpected public call")
        observed.add(idx)
        ran=suffix(k,b,f)
        require(actual==(event(k,b,n,ran) if traced else None),
                f"dispatch error {ROOTS[k]} {b} n={n} expected {ran}, saw {actual}")
        check_result(k,value,oracle(k,b,n,special,ran))
        route=(k,b,n,special,ran)
        require(reference.setdefault(route,value)==value,"same-route bit change")
        if special in (1,2):
            witnesses[f"{ran}/{special}"]=value
        if n>=545 and special==0 and ran.startswith("avx"):
            positive.add(ROOTS[k]+"/"+ran)
    return positive,witnesses


def invoke(exe,mask,traced,requests,*,witness=False):
    env=clean_env(None if mask=="clear" else mask)
    if traced:env["SIMD_TRACE_DISPATCH"]="1"
    lines="".join(f"{i} {k} {b} {n} {special}\n" for i,(k,b,n,special) in enumerate(requests))
    proc=subprocess.run([exe],cwd=exe.parent,env=env,input=lines,text=True,capture_output=True,timeout=100)
    require(proc.returncode==0,f"public {mask} exited {proc.returncode}: {proc.stderr[-300:]}")
    output=proc.stdout.splitlines()
    require(len(output)==len(requests)+2 and output[-1]==f"done {len(requests)}"
            and output[0].startswith("W1CP1 "),"missing public receipts")
    events={}
    cur=None
    for line in proc.stderr.splitlines():
        if line.startswith("event "):
            cur=int(line[6:])
            require(cur not in events,"repeated event marker")
            events[cur]=None
        else:
            require(cur is not None and events[cur] is None and line.startswith("simd: "),"unexpected event "+line)
            events[cur]=line
    require(set(events)==(set(range(len(requests))) if traced else set()),"event marker set")
    results=[]
    for line in output[1:-1]:
        fields=line.split()
        require(len(fields)==6+int(witness),"malformed result")
        results.append([*map(int,fields[:5]),int(fields[5],16),events.get(int(fields[0]))])
        if witness:
            results[-1].append(int(fields[6]))
    return dict(header=list(map(int,output[0].split()[1:])),results=results)


def build(folder,mode,crystal,*,witness=False):
    folder.mkdir(parents=True)
    obj,exe,mp=folder/"public.obj",folder/"public.exe",folder/"public.map"
    cache=folder/"cache"
    cache.mkdir()
    env=dict(clean_env(),CRYSTAL_CACHE_DIR=str(cache))
    clang=["clang","--target="+TARGET,"-fms-runtime-lib=dll","-O1","-D_CRT_SECURE_NO_WARNINGS",
           "-fno-stack-protector","-mno-avx","-c",str(HERE/"w1c_public.c"),"-o",str(obj)]
    source=HERE/"w1c_public.cr"
    if witness:
        import w2_routes
        source=w2_routes.companion(folder/"mirror")
        clang.insert(1,"-DW2_WITNESS")
    subprocess.run(clang,check=True,env=env,timeout=45)
    flags=[str(obj),"/MAP:"+str(mp),*OPTIONS.get(mode,[])]
    cmd=[crystal,"build",str(source),"--verbose",*w1b.MODES[mode],
         "--link-flags",subprocess.list2cmdline(flags),"-o",str(exe)]
    run=subprocess.run(cmd,cwd=folder,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=400)
    log=run.stdout.decode(errors="replace")
    require(run.returncode==0,"public build failed "+log[-800:])
    link,paths=link_manifest(log,cache,"M3" if mode=="M3" else "S1",[obj],exe,mp,True,
                             debug=mode not in LAYOUTS,multi=mode.startswith("M"))
    receipt=dict(link=link,commands=[clang,cmd],image=record(exe),map=record(mp),
                 inputs=[record(p) for p in paths]+link["responses"]+link["library_files"])
    write(folder/"inputs.json",receipt)
    return paths[:-1],exe,mp,receipt


def save(folder,mode,compiler,version,*,baseline=False):
    paths,exe,mp,receipt=build(folder,mode,compiler)
    verify_inputs(receipt)
    proof=w1b.inspect(paths,"distances",mode,version,image=exe,mapfile=mp,baseline=baseline)
    w1b.emit(folder,proof)
    hardware=invoke(exe,"clear",False,[])["header"][0]
    for mask in MASKS:
        requests=list(cases(enabled(hardware,mask)))
        for traced in (False,True):
            s=invoke(exe,mask,traced,requests)
            s.update(mask=mask,traced=traced,image_sha256=proof["image_sha256"],mode=mode)
            name=mask+(".trace" if traced else ".normal")
            with gzip.GzipFile(str(folder/(name+".json.gz")),"wb",mtime=0) as out:
                out.write(json.dumps(s,separators=(",",":")).encode())
    verify_inputs(receipt)
    return review(folder,mode,hardware)


def review(folder,mode,hardware):
    receipt=json.loads((folder/"inputs.json").read_bytes())
    link=receipt["link"]
    require(link["helpers"]==1 and link["options"]==OPTIONS.get(mode,[]) and
            (link["crystal_objects"]==1 if mode.startswith("S") else link["crystal_objects"]>1) and
            len(receipt["inputs"])==link["crystal_objects"]+1+len(link["responses"])+len(link["library_files"]) and
            all(re.fullmatch("[0-9a-f]{64}",r["sha256"]) for r in receipt["inputs"]),"public link mode or inputs")
    row=json.loads((folder/"result.json").read_bytes())
    require(receipt["image"]["sha256"]==row["image_sha256"] and row["mode"]==mode and
            row["linked"] and not row["holds"] and row["totals"]["roots"]==17 and
            row["totals"]["kernels"]==26 and digest(folder/"cases.json.gz")==row["seal"],"public link")
    with gzip.open(folder/"cases.json.gz") as src:
        proof=json.load(src)
    require(proof["image_sha256"]==row["image_sha256"] and
            {n for n,b in proof["bodies"].items() if b["identity"]}==w1b.expected("distances") and set(proof["routes"])==
            {"probe_"+n for n in ROOTS},"public roots")
    w1b.check_routes("distances",mode,row["compiler"],proof["routes"],proof["bodies"])
    count=0
    reference={}
    positive=set()
    witnesses={}
    files={}
    for mask in MASKS:
        for traced in (False,True):
            path=folder/(mask+(".trace" if traced else ".normal")+".json.gz")
            files[path.name]=digest(path)
            with gzip.open(path) as src:
                s=json.load(src)
            require((s["mask"],s["traced"],s["mode"],s["image_sha256"])==
                    (mask,traced,mode,row["image_sha256"]),"public run binding")
            pos,wit=validate_sample(s,mask,traced,reference,hardware)
            if traced:positive.update(pos)
            witnesses.update(wit)
            count+=len(s["results"])
    if hardware&AVX2:
        require("avx2/2" in witnesses and positive,"missing wide witnesses")
        if hardware&FMA:require("avx2_fma/1" in witnesses,"missing FMA witness")
    return dict(hardware=hardware,processes=len(files),calls=count,long_traced_routes=sorted(positive),
                witnesses=witnesses,files=files,image_sha256=row["image_sha256"])


def verify(folder,baseline=False):
    summary=json.loads((folder/"summary.json").read_bytes())
    require(summary["status"]=="complete" and set(summary["modes"])==set(w1b.MODES if baseline else LAYOUTS),"incomplete public evidence")
    require(len({r["hardware"] for r in summary["modes"].values()})==1,"different public hosts")
    for m,row in summary["modes"].items():
        require(row==review(folder/m,m,row["hardware"]),"incorrect public summary")
    return summary


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("--role",choices=w1c.DISTANCE_ROLES)
    args=parser.parse_args()
    require(os.name=="nt","requires Windows")
    folder=args.folder.resolve()
    folder.mkdir(parents=True)
    compiler=shutil.which("crystal")
    version=re.search(r"LLVM: (\d+)",subprocess.check_output([compiler,"--version"],text=True))[1]
    summary=dict(status="held",modes={},binding=w1c.binding(args.role or "commission"),
                 compiler=record(Path(compiler)))
    try:
        for m in (w1b.MODES if args.role else LAYOUTS):
            row=save(folder/m,m,compiler,version,baseline=args.role=="baseline")
            summary["modes"][m]=row
            print(m,row["calls"],"public calls",len(row["long_traced_routes"]),"long traced routes",
                  row["witnesses"],flush=True)
        summary["status"]="complete"
    finally:
        write(folder/"summary.json",summary)
    verify(folder,bool(args.role))


if __name__=="__main__":
    main()
