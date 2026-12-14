"""Native recovery with separately bound baseline, pilot and strict evidence."""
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
from w1b_identity import verify_pinned_sources
import w1c_frames as frames
from w1a_binary import require
from w1a_build import HERE, digest, record, write, verify_inputs

REPO=HERE.parents[2]
MANIFEST=HERE/"w1c_manifest.json"


def normalized(path):
    return hashlib.sha256(path.read_bytes().replace(b"\r\n",b"\n")).hexdigest()


def fingerprint(role, *, paired):
    files = sorted(p for p in HERE.rglob("*") if p.suffix in (".cr",".s",".c",".h",".json",".py",".ps1"))
    if paired:
        files.append(REPO/".github/workflows/win64-w3.yml")
        files.append(REPO/".github/actions/win64-pair/action.yml")
    else:
        workflow="win64-w1c.yml" if role=="commission" else "ci.yml"
        files.append(REPO/".github/workflows"/workflow)
    files += [REPO/"tools/elementwise"/name for name in ("check_win64_unwind.py","codegen.cr","adjacent.cr")]
    data = {p.relative_to(REPO).as_posix():normalized(p) for p in files}
    return hashlib.sha256(json.dumps(data,sort_keys=True).encode()).hexdigest()


def git(*args):
    return subprocess.check_output(["git",*args],cwd=REPO,text=True).strip()


def binding(role,job=None):
    sha=git("rev-parse","HEAD")
    tree=git("rev-parse","HEAD:src")
    require(sha==os.environ.get("GITHUB_SHA",sha),"wrong checkout")
    side=os.getenv("W3_SIDE")
    if side:
        schema=json.loads(MANIFEST.read_bytes())
        require(side in ("baseline",schema["experiment"]) and role in (side,"strict"),
                "mixed W3 roles")
        # Only the disposable worktree's source tree may be staged. Both roles
        # use the same checked-out test commit, with different verified src IDs.
        require(not git("diff","--name-only") and
                not git("diff","--cached","--name-only","--",".",":!src") and
                not git("ls-files","--others","--","src"),"dirty paired checkout")
        tree=git("rev-parse",git("write-tree")+":src")
        require(tree==source_tree(schema,side),"wrong paired source")
        verify_pinned_sources(schema,side)
    else:
        require(role not in ("pilot","candidate") and not git("status","--porcelain",
                "--untracked-files=no","--","src","tools/probes/win64_unwind","tools/elementwise"),
                "dirty overlay or library")
    run=os.getenv("GITHUB_RUN_ID","local")
    attempt=os.getenv("GITHUB_RUN_ATTEMPT","1")
    lane=os.getenv("W2_LANE","")
    return dict(schema_version=1,run_id=run,attempt=attempt,pair_id=f"{run}/{attempt}/{sha}"+("/"+lane if lane else ""),
                job_id=job or os.getenv("GITHUB_JOB","local"),role=role,source_sha=sha,tree=tree,
                overlay_sha256=fingerprint(role,paired=bool(side)),manifest_sha256=normalized(MANIFEST))


DISTANCE_ROLES=("baseline","pilot","candidate")


def source_tree(schema,role):
    return schema["qualification_tree" if role=="baseline" else role+"_tree"]


def probes_for(schema,role):
    if role in DISTANCE_ROLES:
        return schema["baseline_probes"]
    probes=schema["probes"].copy()
    require(probes=={"codegen":[176,215],"adjacent":[14,17],"distances":[17,26]},
            "incomplete strict inventory")
    # The original 232-kernel gate applies only inside the pinned parent
    # worktree. binding() checks its actual staged tree before compilation.
    if role=="strict" and os.getenv("W3_SIDE")=="baseline":
        del probes["distances"]
    return probes


def requirements(role):
    schema=json.loads(MANIFEST.read_bytes())
    require(role in schema["roles"] and schema["schema_version"]==1,"unknown qualification role")
    require(schema["controls"]=={label:item[6] for label,item in frames.controls().items()},
            "fixture inventory changed")
    probes=probes_for(schema,role)
    return schema,[m+"/"+p for m in schema["roles"][role] for p in probes]


def baseline_row(row,schema,role="baseline"):
    # Require the complete pre-registered set of affected methods. The actual
    # PCs and field differences always come from this image's sealed cases.
    group=schema["baseline_affected"][row["mode"]]
    names={n for n in w1b.expected("distances") if group=="all" or
           n.split("::")[-1].split("<")[0] in schema["baseline_integer"]}
    require(group in ("all","integer") and len(names)==(26 if group=="all" else 6),
            "incomplete baseline inventory")
    if role=="pilot":
        names={n for n in names if n.split("::")[-1].split("<")[0] not in schema["pilot"]}
        require(len(names)==(22 if group=="all" else 4),"invalid pilot set")
    require(role in ("baseline","pilot") and row["probe"]=="distances" and not row["holds"] and
            set(row["defects"])==names and all(len(d["late"])==1 and d["pcs"]
            for d in row["defects"].values()),"incomplete or unexpected baseline defects")


def check_base(bind,schema):
    require(bind["tree"]==source_tree(schema,bind["role"]) and
            schema["qualification_tree"]==git("rev-parse",schema["baseline_parent"]+":src") and
            not git("diff","--name-only",schema["baseline_parent"],"HEAD","--","spec"),
            "wrong source or parent")


def observe(folder,probe,mode,compiler,major,*,diagnostic=None,role="strict"):
    support=folder.parent/(probe+"-observer")
    helpers=frames.compile_observer(support)
    paths,receipt=w1b.build(folder,probe,mode,compiler,True,helpers=helpers)
    gate=w1a_live.startup(receipt)
    report=w1b.inspect(paths,probe,mode,major,image=receipt["image"]["path"],mapfile=receipt["map"]["path"],
                       baseline=role=="baseline")
    verify_inputs(receipt)
    count,raw=frames.prepare(folder,receipt,report,gate,helpers[1])
    row=w1b.emit(folder,report)
    row["inputs_sha256"]=digest(folder/"inputs.json")
    if diagnostic:
        baseline_row(row,diagnostic,role)
    else:
        require(not row["defects"] and not row["holds"],"strict static violation")
    result=frames.run(folder,receipt,report,row["seal"],count,raw)
    if diagnostic:
        import w2_results
        ledger=w2_results.verify(folder,report,row,create=True,role=role)
        print(mode,"observed and predicted",len(ledger),"wrong callers at",
              len({r["rva"] for r in ledger}),"locations",flush=True)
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
    gate.add_argument("--baseline",action="store_true",help="W2 diagnostic only, pinned unchanged library")
    gate.add_argument("--pilot",action="store_true")
    gate.add_argument("--candidate",action="store_true")
    args=p.parse_args(argv)
    role=next((r for r in (*DISTANCE_ROLES,"commission") if getattr(args,r)),"strict")
    dest=args.out.resolve()
    dest.mkdir(parents=True,exist_ok=False)
    summary=dict(status="held",invocation=list(argv if argv is not None else sys.argv[1:]),
                 native=True,rows={},errors={})
    try:
        manifest,keys=requirements(role)
        summary.update(**binding(role),expected=keys,host=platform.platform(),cpu=platform.processor(),
                       python=sys.version,iced=importlib.metadata.version("iced-x86"))
        require(os.name=="nt" and platform.machine().lower()=="amd64","requires Windows x64")
        if role in DISTANCE_ROLES:
            check_base(summary,manifest)
            summary.update(parent=manifest["baseline_parent"],sdk=os.getenv("WindowsSDKVersion"),
                           msvc=os.getenv("VCToolsVersion"))
            require(summary["sdk"] and summary["msvc"],"unresolved SDK or MSVC")
        compiler=shutil.which(args.crystal)
        require(compiler,"Crystal unavailable")
        version=subprocess.check_output([compiler,"--version"],text=True)
        summary.update(crystal=version,compiler=record(Path(compiler)),tools={
            name:record(Path(shutil.which(name))) for name in ("clang","llvm-objdump","cl.exe","link.exe")})
        major=re.search(r"LLVM: (\d+)",version)[1]
        for key in keys:
            mode,probe=key.split("/")
            try:
                summary["rows"][key]=observe(dest/key,probe,mode,compiler,major,
                                            diagnostic=manifest if role in ("baseline","pilot") else None,role=role)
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
