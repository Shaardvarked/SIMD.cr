"""Commission native recovery on the unchanged strict families. No W2 run."""
import argparse
from collections import Counter
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
import w1a_live
import w1b
import w1c_frames as frames
from w1a_binary import require
from w1a_build import HERE, digest, record, write, verify_inputs

REPO=HERE.parents[2]
MANIFEST=HERE/"w1c_manifest.json"


def normalized(path):
    return hashlib.sha256(path.read_bytes().replace(b"\r\n",b"\n")).hexdigest()


def fingerprint():
    files = sorted(p for p in HERE.rglob("*") if p.suffix in (".cr",".s",".c",".h",".json",".py"))
    files += [REPO/"tools/elementwise"/name for name in ("check_win64_unwind.py","codegen.cr","adjacent.cr")]
    data = {p.relative_to(REPO).as_posix():normalized(p) for p in files}
    return hashlib.sha256(json.dumps(data,sort_keys=True).encode()).hexdigest()


def git(*args):
    return subprocess.check_output(["git",*args],cwd=REPO,text=True).strip()


def binding(role,job=None):
    sha=git("rev-parse","HEAD")
    tree=git("rev-parse","HEAD:src")
    require(sha==os.environ.get("GITHUB_SHA",sha),"wrong checkout")
    require(not git("status","--porcelain","--untracked-files=no","--","src","tools/probes/win64_unwind",
                    "tools/elementwise"),"dirty overlay or library")
    run=os.getenv("GITHUB_RUN_ID","local")
    attempt=os.getenv("GITHUB_RUN_ATTEMPT","1")
    return dict(schema_version=1,run_id=run,attempt=attempt,pair_id=f"{run}/{attempt}/{sha}",
                job_id=job or os.getenv("GITHUB_JOB","local"),role=role,source_sha=sha,tree=tree,
                overlay_sha256=fingerprint(),manifest_sha256=normalized(MANIFEST))


def requirements(role):
    schema=json.loads(MANIFEST.read_bytes())
    require(role in schema["roles"] and schema["schema_version"]==1,"unknown qualification role")
    require(schema["controls"]=={label:item[6] for label,item in frames.controls().items()},
            "fixture inventory changed")
    return schema,[m+"/"+p for m in schema["roles"][role] for p in schema["probes"]]


def observe(folder,probe,mode,compiler,major):
    support=folder.parent/(probe+"-observer")
    helpers=frames.compile_observer(support)
    paths,receipt=w1b.build(folder,probe,mode,compiler,True,helpers=helpers)
    gate=w1a_live.startup(receipt)
    report=w1b.inspect(paths,probe,mode,major,image=receipt["image"]["path"],mapfile=receipt["map"]["path"])
    verify_inputs(receipt)
    count,raw=frames.prepare(folder,receipt,report,gate,helpers[1])
    row=w1b.emit(folder,report)
    row["inputs_sha256"]=digest(folder/"inputs.json")
    require(not row["defects"] and not row["holds"],"strict static violation")
    result=frames.run(folder,receipt,report,row["seal"],count,raw)
    print(f"{mode}/{probe}",result["counts"],"both passes match, controls",len(result["controls"]["clear"]),flush=True)
    return row


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument("out",type=Path)
    p.add_argument("--crystal",default="crystal")
    p.add_argument("--native",action="store_true",required=True)
    gate=p.add_mutually_exclusive_group(required=True)
    gate.add_argument("--ci-default-gate",action="store_true")
    gate.add_argument("--commission",action="store_true")
    args=p.parse_args(argv)
    role="commission" if args.commission else "strict"
    dest=args.out.resolve()
    dest.mkdir(parents=True,exist_ok=False)
    summary=dict(status="held",invocation=list(argv if argv is not None else sys.argv[1:]),
                 native=True,rows={},errors={})
    try:
        manifest,keys=requirements(role)
        summary.update(**binding(role),expected=keys,host=platform.platform(),cpu=platform.processor(),
                       python=sys.version,iced=importlib.metadata.version("iced-x86"))
        require(os.name=="nt" and platform.machine().lower()=="amd64","requires Windows x64")
        if role=="commission":
            require(summary["tree"]==manifest["qualification_tree"],"wrong commissioning source")
        compiler=shutil.which(args.crystal)
        require(compiler,"Crystal unavailable")
        version=subprocess.check_output([compiler,"--version"],text=True)
        summary.update(crystal=version,compiler=record(Path(compiler)),tools={
            name:record(Path(shutil.which(name))) for name in ("clang","llvm-objdump","cl.exe","link.exe")})
        major=re.search(r"LLVM: (\d+)",version)[1]
        for key in keys:
            mode,probe=key.split("/")
            try:
                summary["rows"][key]=observe(dest/key,probe,mode,compiler,major)
            except (ValueError,IndexError,KeyError,OSError,subprocess.SubprocessError) as err:
                print(key,"HELD",str(err)[:700],flush=True)
                summary["errors"][key]=str(err)
                if len(summary["errors"])>=3:
                    break
            write(dest/"summary.json",summary)
        if not summary["errors"] and list(summary["rows"])==keys:
            totals=Counter()
            for row in summary["rows"].values():
                totals.update(row["totals"])
            summary.update(status="complete",totals=dict(totals))
    except Exception as err:
        summary["errors"]["setup"]=str(err)
        raise
    finally:
        write(dest/"summary.json",summary)
    return int(summary["status"]!="complete")


if __name__=="__main__":
    sys.exit(main())
