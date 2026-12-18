"""Offline H1 path commissioning. Read Decision 98 archives as data only.

Run: python3 -IB path_rehearse.py GATE_B RUN_DIRECTORY
Optional --assembly DIR --out NEW_DIR consumes DIR/{S1,...,M3}.s from
path_calls.cr. S modes use --cross-compile --emit asm with capture.MODES.
For M modes use --ll and llc on the HalfFloatDetail module at the original
optimization level. Never use --emit asm to stand in for multiple modules.
"""
import argparse
from collections import Counter
import gzip
from hashlib import file_digest
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

sys.path.insert(0,str(Path(__file__).resolve().parent))
import baseline_plan
import cpu
from inventory import decode, digest, encode, require
import numerical_plan
import path_instrument
import path_observer as observer
import path_plan as work
from w1a_binary import Image

# Decision 98, run 50158452340 attempt 1. Do not import these as new jobs.
ARCHIVES = {
    "first":"1e72c64c39c3e1c082c3541d5e4f1394506015a4a74bf9bb6f252a9ac519aacb",
    "repeat":"ace92cdc857ebb748494f407bc1bdb464b52afca02f495fd5f4b5a3d8e810200",
}


def _control(trial):
    """Exercise the wire grader. Never write simulated process receipts to disk."""
    from struct import pack
    supervised,responses = {},{}
    for i,role in enumerate(("plain","marked")):
        order = trial.events if i else ()
        child = dict(pid=i+1,created=1,status=0,stderr=b"",image=digest(role.encode()),
                     launch=digest(encode([role,trial.key])),request=digest(trial.request()))
        header = observer._header(trial,child,len(order))
        buf = header+b"\n"+trial.data+trial.want+pack(f"<{len(order)}I",*order)
        responses[role] = buf
        supervised[role] = dict(child,stdout=digest(buf))
    accepted = observer.grade(trial,supervised,responses)
    require(not accepted["qualification_credit"],"unexpected credit")
    # Change only the terminal and refresh the stdout receipt.
    responses["marked"] = responses["marked"][:-4]+bytes(4)
    supervised["marked"]["stdout"] = digest(responses["marked"])
    try:
        observer.grade(trial,supervised,responses)
    except ValueError as err:
        require(str(err)=="path event extent","unexpected negative control reason")
    else:
        raise ValueError("missed terminal corruption")


def _rehearse(archive,sites,scopes,catalog,assembly,out):
    plan = decode(archive.read("preflight.json"))
    actual = decode(archive.read("admission.json"))["inventory"]["cpu"]
    assigned = decode(archive.read("assignment.json"))["modes"]
    regs = actual["cpuid"].copy()
    regs[5] |= 1<<23
    simulated = cpu.inventory(actual["vendor"],actual["signature"],regs)
    totals = Counter()
    held_targets = Counter()
    with TemporaryDirectory() as tmp:
        for mode,scope in scopes.items():
            raw = gzip.decompress(archive.read(f"sealed/{mode}/startup.json.gz"))
            require(digest(raw)==plan["images"]["modes"][mode]["predictions"]["startup"],
                    "startup proof mismatch")
            proof = decode(raw)
            path = Path(tmp)/"image.data"
            path.write_bytes(archive.read(f"controls/layouts/startup/{mode}/probe.exe"))
            pe = Image(path)
            require(proof["mode"]==mode and proof["image"]==digest(pe.data),"wrong image")
            bound = work.bind(sites,proof,pe)
            if assembly:
                dest = out/mode
                dest.mkdir()
                mapping = path_instrument.generate(assembly/(mode+".s"),dest,proof,bound)
                (dest/"mapping.json").write_bytes(encode(mapping))
                print(mode,"companion COFF",len(mapping["markers"]),mapping["companion"])
            ready,held = observer.plan(bound,catalog,scope,actual)
            require(ready.keys()<=assigned[mode]["assigned"].keys() and
                    held.items()<=assigned[mode]["held_host_cap"].items(),"old assignment drift")
            for uid in held:
                held_targets[scope[uid]["key"][4]] += 1
            hypothetical,blocked = observer.plan(bound,catalog,scope,simulated)
            require(not blocked and hypothetical.keys()==ready.keys()|held.keys(),"missing FP16 plan")
            grid = list(observer.pilot_grid(bound,catalog,actual))
            for trial in grid:
                _control(trial)
            for rows in hypothetical.values():
                for trial in rows:
                    _control(trial)
            for uid,rows in ready.items():
                for t in rows:
                    _control(t)
                    if scope[uid]["key"][4] in work.PILOTS:
                        totals["pilot_keys"] += 1
                    if t.mask=="f16c" and t.op=="FP16.from_f32" and t.n==527:
                        phases = [bound["sites"][i]["phase"] for i in t.events]
                        require(mode in ("S1","S2") and phases.count("generated")==1
                                and phases.count("scalar")==7,"masked generated work")
                        totals["generated_527"] += 1
            totals.update(eligible=len(ready),held=len(held),grid=len(grid),sites=len(bound["sites"]),
                          simulated_fp16=sum(len(hypothetical[uid]) for uid in held))
    require(totals["pilot_keys"]==204 and totals["generated_527"]==8,"incomplete pilot schedule")
    return dict(totals=totals,held_targets=held_targets,other_targets="unassessed",
                execution="simulated controls only",qualification_credit=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gate_b",type=Path)
    parser.add_argument("run",type=Path)
    parser.add_argument("--assembly",type=Path)
    parser.add_argument("--out",type=Path)
    args = parser.parse_args()
    require(bool(args.assembly)==bool(args.out),"assembly requires fresh output directory")
    if args.out:
        args.out.mkdir()
    scopes = baseline_plan.manifest(args.gate_b)
    sites = work.load(args.gate_b)
    catalog = numerical_plan.load(args.gate_b)
    for lane,sha in ARCHIVES.items():
        path = args.run/f"w4-baseline-{lane}-1.zip"
        with path.open("rb") as f:
            require(file_digest(f,"sha256").hexdigest()==sha,"unknown H1 archive")
        with ZipFile(path) as z:
            result = _rehearse(z,sites,scopes,catalog,args.assembly if lane=="first" else None,args.out)
        print(lane,encode(result).decode().strip())


if __name__ == "__main__":
    main()
