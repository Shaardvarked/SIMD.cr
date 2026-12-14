"""Run and independently replay a pair of isolated Win64 distance builds."""
import argparse
import gzip
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

sys.path.insert(0,str(Path(__file__).resolve().parent))
import validate
import w1b
import w1c
from w1a_binary import require
from w1a_build import HERE, digest, write

SCHEMA=validate.read(w1c.MANIFEST)
TRIAL=SCHEMA["experiment"]
LANES=("first","repeat","third")
SIDES=("baseline",TRIAL)
PROBE=HERE.relative_to(w1c.REPO)
ENVIRONMENT=("host","cpu","compiler","crystal","tools","msvc","sdk","iced","python",
             "source_sha","overlay_sha256","manifest_sha256","run_id","attempt","pair_id","job_id")


def prepare(folder,role):
    # Both checkouts start at the same test revision. Never change the user's checkout.
    require(role in SIDES and not folder.exists(),"reused or unexpected source directory")
    head=w1c.git("rev-parse","HEAD")
    base=SCHEMA["baseline_parent"]
    require(w1c.git("rev-parse","HEAD:src")==w1c.source_tree(SCHEMA,
            "baseline" if TRIAL=="pilot" else TRIAL),"unexpected test commit source")
    w1c.git("worktree","add","--quiet","--detach",str(folder),head)
    def git(*args):
        return w1c.git("-C",str(folder),*args)
    if role=="baseline":
        git("restore","--source="+base,"--staged","--worktree","--","src")
    elif role=="pilot":
        for tier,lines in (("avx2",(67,350)),("avx512",(60,583))):
            f=folder/"src/simd/backends/x86"/tier/"distances.cr"
            text=f.read_bytes().splitlines(keepends=True)
            for n in reversed(lines):
                line=text[n-1]
                indent=line[:len(line)-len(line.lstrip())]
                text.insert(n-1,indent+b"SIMD::X86.finish_win64_avx"+(b"\r\n" if line.endswith(b"\r\n") else b"\n"))
            f.write_bytes(b"".join(text))
            git("add","--",str(f))
    tree=git("write-tree")
    require(git("rev-parse",tree+":src")==w1c.source_tree(SCHEMA,role),"source tree drift")
    diff=git("diff","--no-color","--no-ext-diff","--no-renames","--full-index",base,tree,"--","src","spec")
    adds=[line[1:].strip() for line in diff.splitlines() if line.startswith("+") and not line.startswith("+++")]
    count=0 if role=="baseline" else 4 if role=="pilot" else 26
    require(adds==["SIMD::X86.finish_win64_avx"]*count and
            not any(s.startswith("-") and not s.startswith("---") for s in diff.splitlines()),
            "unrelated source edits")
    return dict(role=role,commit=head,parent=base,tree=w1c.source_tree(SCHEMA,role),diff=diff)


def check_side(folder,job):
    role=os.environ["W3_SIDE"]
    require(role in SIDES and job==os.environ["W2_LANE"],"wrong job")
    receipt=validate.strict(folder,role,job)
    require(validate.read(folder/"validation_receipt.json")==receipt,"stale validation receipt")
    print("Replayed",job,role,receipt["counts"],flush=True)


def process(root,work,*,replay):
    for role in SIDES:
        folder=root/role
        repo=work/role
        src=prepare(repo,role)
        def run(*cmd):
            subprocess.run([sys.executable,"-I","-B",*map(str,cmd)],cwd=repo,check=True,
                           env=dict(os.environ,W3_SIDE=role))
        if replay:
            require(src==validate.read(root/(role+".json")),"wrong source diff")
            run(PROBE/"w3.py","check",folder,"--job",os.environ["W2_LANE"])
        else:
            write(root/(role+".json"),src)
            run(PROBE/"w1c.py",folder,"--native","--"+role)
            run("tools/elementwise/check_win64_unwind.py",folder/"strict","--native","--ci-default-gate")
            run(PROBE/"validate.py",folder/"strict","--expect","strict")
            run(PROBE/"w1c_abi.py",folder/"abi","--native","--role",role)
            run(PROBE/"w1c_public.py",folder/"public","--role",role)
            run(PROBE/"w2_routes.py",folder,"--role",role)
            run(PROBE/"validate.py",folder,"--expect",role)


def gz(path):
    with gzip.open(path) as stream:
        return json.load(stream,object_pairs_hook=validate.unique)


def failures(body):
    start=body["linked"]["start"]
    return sorted((pc-start,kind,state,parent,tuple(sorted(fields)))
                  for pc,kind,state,parent,_,fields in body["cases"] if fields)


def compare_kernel(name,old,new,left,right,changed,*,mode):
    for key in ("depth","frame","saves"):
        require(old[key]==new[key],"changed "+key+" in "+name)
    for key in ("name","features","operation_features","width","register_roles","feature_challenges"):
        require(old["identity"][key]==new["identity"][key],"changed "+key+" in "+name)
    extra=changed and mode in ("S3","S4","M1","M2","M3") and name in (
        "hamming_bytes_avx2_swar","hamming_bytes_avx512_swar")
    require(len(old["identity"]["cleanup"])+int(extra)==len(new["identity"]["cleanup"]),
            "cleanup count "+name)
    require(left["without_cleanup"]==right["without_cleanup"] and len(left["without_cleanup"])==64,
            "non-cleanup code difference "+name)
    require((left["plain"]!=right["plain"])==changed,"unexplained code change or missing edit "+name)
    before,after=failures(old),failures(new)
    require(after==([] if changed else before),"failed fix or altered control "+name)
    return dict(edited=changed,before=len(before),after=len(after),depth=new["depth"],
                old_cleanup=old["identity"]["cleanup"],new_cleanup=new["identity"]["cleanup"],
                before_hash=left["plain"],after_hash=right["plain"],without_cleanup=right["without_cleanup"])


def compare(root):
    a,b=[root/role for role in SIDES]
    def both(path):
        return [validate.read(folder/path) for folder in (a,b)]
    first,second=both("summary.json")
    require([first["role"],second["role"]]==list(SIDES) and first["tree"]!=second["tree"] and
            all(first[k]==second[k] for k in ENVIRONMENT),"mixed pair or toolchain")
    abis=both("abi/summary.json")
    pubs=both("public/summary.json")
    markers=both("witness/summary.json")
    result=dict(pair_id=first["pair_id"],experiment=TRIAL,modes={},complete=True,
                receipts={r:digest(root/r/"validation_receipt.json") for r in SIDES})
    targets=sorted(w1b.expected("distances"))
    for mode in w1b.MODES:
        runs=[abi["modes"][mode] for abi in abis]
        require(all(runs[0][k]==runs[1][k] for k in ("machine","held","features","samples","executed")),
                "different direct execution coverage")
        if runs[0]["held"]:
            result["complete"]=False
        p,q=[pub["modes"][mode] for pub in pubs]
        require(p["hardware"]==q["hardware"] and sorted(p["files"])==sorted(q["files"]),
                "different public inventories")
        for file in p["files"]:
            x,y=[gz(d/"public"/mode/file) for d in (a,b)]
            require(x["header"]==y["header"] and x["results"]==y["results"],
                    "different public results or trace "+mode+"/"+file)
        counts=[s["modes"][mode]["by_target"] for s in markers]
        require(counts[0]==counts[1] and len(counts[0])+len(runs[0]["held"])==26,"vector hit difference")
        old,new=[gz(d/mode/"distances/cases.json.gz") for d in (a,b)]
        lhs,rhs=[c["graphs"] for c in both("witness/"+mode+"/comparison.json")]
        record=dict(held=sorted(runs[0]["held"]),direct_samples=runs[0]["samples"],
                    public_calls=p["calls"],targets={})
        for k in targets:
            name=k.split("::")[-1].split("<")[0]
            changed=TRIAL=="candidate" or name in SCHEMA["pilot"]
            record["targets"][name]=compare_kernel(name,old["bodies"][k],new["bodies"][k],lhs[k],rhs[k],
                                                   changed,mode=mode)
        removed=sum(row["before"]-row["after"] for row in record["targets"].values())
        require(removed>0,"no measured improvement")
        result["modes"][mode]=record
        print(mode,"corrected",removed,"states, controls and numerical results match",flush=True)
    return result


def aggregate(root):
    complete=[]
    pairs=set()
    for lane in LANES:
        data=validate.read(root/lane/"pair.json")
        require(data["pair_id"] not in pairs and data["experiment"]==TRIAL and
                data["pair_id"].endswith("/"+lane) and set(data["modes"])==set(w1b.MODES),
                "missing or duplicate pair")
        pairs.add(data["pair_id"])
        if data["complete"]:
            require(all(not r["held"] and len(r["targets"])==26 and
                        r["direct_samples"]==SCHEMA["direct_abi"]["full_samples"]
                        for r in data["modes"].values()),"incomplete hardware coverage")
            complete.append(lane)
    require(complete,"no complete hardware pair, including AVX-512 and VPOPCNT")
    print(TRIAL,"all paired obligations verified on",complete)


def main():
    parser=argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("operation",choices=["run","check","replay","aggregate"])
    parser.add_argument("folder",type=Path)
    parser.add_argument("--job")
    parser.add_argument("--archive",type=Path)
    parser.add_argument("--digest")
    parser.add_argument("--listing")
    args=parser.parse_args()
    root=args.folder.resolve()
    if args.operation=="aggregate":
        return aggregate(root)
    if args.operation=="check":
        return check_side(root,args.job)
    lane=os.environ["W2_LANE"]
    replay=args.operation=="replay"
    require(lane in LANES and (replay or os.environ["GITHUB_JOB"]==lane),"wrong pair lane")
    if replay:
        validate.unpack(args.archive,root,args.digest,args.listing)
    else:
        root.mkdir(exist_ok=False)
    # Jobs are ephemeral. Keep the two checkouts outside the receipt tree.
    work=Path(tempfile.mkdtemp(prefix="w3-",dir=root.parent))
    process(root,work,replay=replay)
    pair=compare(root)
    if replay:
        require(validate.read(root/"pair.json")==pair,"paired comparison changed")
        require({p.name for p in root.iterdir()}==set(SIDES)|{r+".json" for r in SIDES}|
                {"files.json","pair.json"},"unexpected pair evidence")
    else:
        write(root/"pair.json",pair)
    print(lane,TRIAL,"complete hardware" if pair["complete"] else "partial hardware")


if __name__=="__main__":
    main()
