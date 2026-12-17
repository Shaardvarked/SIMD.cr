"""First-stage W4 Windows environment discovery. Never issue an observation receipt."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
import uuid
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0,str(HERE))
import cpu
import stack

REPOSITORY = "Shaardvarked/SIMD.cr"
BRANCH = "qualification/win64-w4-controls"
WORKFLOW = ".github/workflows/win64-w4.yml"
LANES = ("first","repeat")
SOURCE = "6b81ef01943fe6144b2cacd1be9d3927bd82d867"
SCHEMA = "w4-environment-1"
MEMBER = "inventory.json"
MAX_BYTES = 2*1024*1024


def require(ok, message):
    if not ok:
        raise ValueError(message)


def encode(value):
    return (json.dumps(value,sort_keys=True,allow_nan=False,separators=(",",":"))+"\n").encode()


def digest(data):
    return sha256(data).hexdigest()


def decode(data):
    value = json.loads(data)
    require(encode(value)==data,"noncanonical or duplicate JSON fields")
    return value


def git(*args):
    return subprocess.check_output(["git",*args],cwd=ROOT,text=True).strip()


def checkout(head, event):
    """Resolve source and instrumentation from the independently chosen checkout."""
    require(re.fullmatch("[a-f0-9]{40}",head) and head==git("rev-parse","HEAD"),"checkout SHA")
    require(event in ("push","workflow_dispatch"),"unexpected event")
    require(git("rev-parse","HEAD:src")==SOURCE and not git("status","--porcelain","--untracked-files=all"),
            "unreviewed checkout")
    wf = subprocess.check_output(["git","show","HEAD:"+WORKFLOW],cwd=ROOT)
    return dict(repository=REPOSITORY,branch=BRANCH,head=head,source=SOURCE,
                tree=git("rev-parse","HEAD^{tree}"),workflow=digest(wf),
                event=event)


def context(head, run, attempt, event):
    require(type(run) is int and run>0 and type(attempt) is int and attempt>0,"run identity")
    return dict(checkout(head,event),run=run,attempt=attempt)


def actions_context():
    env = os.environ
    require(env.get("GITHUB_ACTIONS")=="true" and env["GITHUB_REPOSITORY"]==REPOSITORY
            and env["GITHUB_REF"]=="refs/heads/"+BRANCH
            and env["GITHUB_WORKFLOW_REF"]==REPOSITORY+"/"+WORKFLOW+"@"+env["GITHUB_REF"]
            and env["GITHUB_WORKFLOW_SHA"]==env["GITHUB_SHA"],"unexpected workflow")
    return context(env["GITHUB_SHA"],int(env["GITHUB_RUN_ID"]),int(env["GITHUB_RUN_ATTEMPT"]),
                   env["GITHUB_EVENT_NAME"])


def header(ctx,lane):
    require(lane in LANES,"unknown allocation")
    return dict(schema=SCHEMA,stage="inventory",context=ctx,job=lane,runner="windows-2025",
                measurement=False)


def validate(record,ctx,lane):
    fixed = header(ctx,lane)
    require(type(record) is dict and record.keys()==fixed.keys()|{"allocation","cpu","stack"}
            and encode({k:record[k] for k in fixed})==encode(fixed),"wrong inventory role or producer")
    require(type(record["allocation"]) is str and re.fullmatch("[a-f0-9]{32}",record["allocation"]),
            "allocation identifier")
    cpu.validate(record["cpu"])
    stack.validate(record["stack"])


def collect(folder):
    require(sys.platform=="win32" and os.environ["RUNNER_OS"]=="Windows"
            and os.environ["RUNNER_ARCH"]=="X64" and os.environ["RUNNER_ENVIRONMENT"]=="github-hosted",
            "expected hosted Windows x64")
    lane = os.environ["GITHUB_JOB"]
    ctx = actions_context()
    fixed = header(ctx,lane)
    folder.mkdir(exist_ok=False)
    with TemporaryDirectory(prefix="w4-host-") as tmp:
        tools = stack.collect()
        caps = cpu.collect(Path(tmp))
    require(ctx==actions_context(),"checkout changed during inventory")
    record = dict(fixed,allocation=uuid.uuid4().hex,cpu=caps,stack=tools)
    validate(record,ctx,lane)
    raw = encode(record)
    require(len(raw)<=MAX_BYTES,"oversized inventory")
    (folder/MEMBER).write_bytes(raw)
    with open(os.environ["GITHUB_OUTPUT"],"a",encoding="utf-8") as fh:
        print("listing="+digest(raw),file=fh)
    print("Inventory",lane,digest(raw),caps["features"],"FP16 unavailable",caps["missing_fp16"])


def read_zip(path, outputs, ctx, lane):
    require(set(outputs)=={"listing","artifact","digest"} and
            re.fullmatch("[1-9][0-9]*",outputs["artifact"]),"artifact identity")
    require(path.is_file() and not path.is_symlink() and path.stat().st_size<=MAX_BYTES+4096,
            "inventory archive size")
    require(digest(path.read_bytes())==outputs["digest"].removeprefix("sha256:"),"inventory ZIP digest")
    with ZipFile(path) as z:
        require(z.namelist()==[MEMBER],"unexpected inventory members")
        item = z.getinfo(MEMBER)
        require(0<item.file_size<=MAX_BYTES and (item.external_attr>>28) in (0,8),
                "unexpected inventory type or size")
        raw = z.read(item)
    require(digest(raw)==outputs["listing"],"inventory payload digest")
    row = decode(raw)
    validate(row,ctx,lane)
    return row


def compare(folder, outputs, ctx):
    require(set(outputs)==set(LANES),"missing assigned job")
    rows = {lane:read_zip(folder/(lane+".zip"),outputs[lane],ctx,lane) for lane in LANES}
    require(len({v["artifact"] for v in outputs.values()})==len(LANES)
            and len({v["allocation"] for v in rows.values()})==len(LANES),"reused inventory")
    tools = [v["stack"] for v in rows.values()]
    drift = sorted(k for k in tools[0].keys() | tools[1].keys() if tools[0].get(k)!=tools[1].get(k))
    return dict(schema=SCHEMA,stage="awaiting stack review",context=ctx,producers=outputs,
                observations=rows,stack_differences=drift,controls_approved=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=["collect","compare"])
    parser.add_argument("folder",type=Path)
    args = parser.parse_args()
    if args.action=="collect":
        collect(args.folder)
        return
    require(os.environ["GITHUB_JOB"]=="aggregate","unexpected replay job")
    outputs = {lane:json.loads(os.environ[lane.upper()]) for lane in LANES}
    result = compare(args.folder,outputs,actions_context())
    with (args.folder/"w4_manifest.json").open("xb") as stream:
        stream.write(encode(result))
    print("Inventory only. Stack differences:",result["stack_differences"])
    for lane,record in result["observations"].items():
        print(lane,record["cpu"]["features"],"FP16 unavailable",record["cpu"]["missing_fp16"])


if __name__=="__main__":
    main()
