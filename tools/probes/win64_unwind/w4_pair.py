"""Gate C diagnostics. Exit 3 is a completed measurement on hold, never qualification credit."""
import argparse
import json
import os
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent/"w4c"))
import baseline_plan
import controls
import gate_archive
import gate_driver
import gate_policy
import inventory as inv
from inventory import LANES, decode, digest, encode, require
from pair_sources import PAIRS


def external(file, variable):
    data = file.read_bytes()
    require(os.environ.get(variable) == digest(data), "missing or changed independent "+variable)
    return decode(data)


def publish(file, value, name):
    data = encode(value)
    with file.open("xb") as stream:
        stream.write(data)
    key = name+"_sha256="+digest(data)
    print(key)
    if os.environ.get("GITHUB_OUTPUT"):
        with open(os.environ["GITHUB_OUTPUT"],"a",encoding="utf-8") as stream:
            print(key,file=stream)


def arguments():
    parser = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    jobs = parser.add_subparsers(dest="command",required=True)
    for name in ("rehearse","verify-rehearsal","stage","policy","roster","ledger","baseline","pair",
                 "replay","aggregate"):
        p = jobs.add_parser(name,allow_abbrev=False)
        p.add_argument("out",type=Path)
        if name=="policy":
            p.add_argument("--event",choices=("push","workflow_dispatch"),required=True)
            p.add_argument("--profile",required=True)
            p.add_argument("--approval",type=Path,required=True)
            p.add_argument("--experiment",choices=("baseline",*PAIRS),required=True)
            continue
        if name in ("roster","ledger","baseline","pair","replay","aggregate"):
            p.add_argument("--policy",type=Path,required=True)
            if name=="roster":
                p.add_argument("--prior",type=Path)
                p.add_argument("--supplement",choices=LANES)
                continue
            p.add_argument("--roster",type=Path,required=True)
            if name=="ledger":
                p.add_argument("--prior",type=Path,help="prior ledger for a supplement")
                p.add_argument("--outputs",type=Path,required=True,help="trusted per-slot workflow outputs")
                continue
        p.add_argument("--gate-b",type=Path,required=True)
        if name in ("rehearse","verify-rehearsal","baseline","replay","aggregate"):
            p.add_argument("--h1",type=Path,required=True)
        if name in ("rehearse","verify-rehearsal","replay"):
            p.add_argument("--archive",type=Path,required=True)
            p.add_argument("--digest",required=True)
        if name=="verify-rehearsal":
            p.add_argument("--seal",required=True)
        if name in ("pair","replay","aggregate"):
            p.add_argument("--gate-a",type=Path,required=True)
        if name in ("stage","baseline","pair"):
            p.add_argument("--lane",choices=LANES,required=True)
            p.add_argument("--inventory",type=Path,required=True)
        if name=="baseline":
            p.add_argument("--staged",type=Path,required=True)
        if name=="pair":
            p.add_argument("--experiment",choices=PAIRS,required=True)
        if name=="replay":
            p.add_argument("--listing",required=True)
            p.add_argument("--slot",required=True)
        if name in ("replay","aggregate"):
            p.add_argument("--admissions",type=Path,required=True)
        if name=="aggregate":
            p.add_argument("--receipts",type=Path,required=True)
    return parser.parse_args()


def diagnostics(command, result):
    summary = result["summary"] if command=="replay" else result
    held = summary["status"]=="held"
    require((summary.get("experiment")!="baseline" or held) and summary["status"] in ("measured","held")
            and summary["qualification_credit"] is False
            and type(summary["holds"]) is list and held==bool(summary["holds"]), "invalid diagnostic outcome")
    print(command,digest(encode(result)),summary["status"],"diagnostics only, Gate C open")
    if held:
        print("Outstanding requirements",*summary["holds"])
        return 3
    return 0


def main():
    a = arguments()
    if a.command in ("rehearse","verify-rehearsal"):
        baseline_plan.rehearse(a.out,a.archive,a.digest,a.h1,a.gate_b,approved=getattr(a,"seal",None))
        return 0
    if a.command=="policy":
        policy = gate_policy.create(inv.checkout(inv.git("rev-parse","HEAD"),a.event),a.experiment,
                                    a.profile,decode(a.approval.read_bytes()),json.loads(controls.PINS.read_bytes()))
        publish(a.out,policy,"policy")
        return 0
    if a.command=="stage":
        # Build-only. No runtime approval can come from the staged files.
        review = gate_driver.stage(a.out,decode(a.inventory.read_bytes()),a.lane,a.gate_b)
        print("Private observer builds for review only",digest(encode(review)))
        return 0

    policy = external(a.policy,"W4_POLICY_SHA256")
    if a.command=="roster":
        gate_policy.check(policy)
        prior = external(a.prior,"W4_ROSTER_SHA256") if a.prior else None
        value = gate_policy.register(policy,inv.actions_context(),prior=prior,supplement=a.supplement)
        publish(a.out,value,"roster")
        return 0

    roster = external(a.roster,"W4_ROSTER_SHA256")
    if a.command=="ledger":
        # The replay job owns this file. Never use members of a measurement ZIP as job outputs.
        outputs = external(a.outputs,"W4_OUTPUTS_SHA256")
        prior = external(a.prior,"W4_ADMISSIONS_SHA256") if a.prior else None
        value = gate_archive.admissions(policy,roster,outputs,prior=prior)
        publish(a.out,value,"admissions")
        return 0

    paths = (getattr(a,"h1",None),a.gate_b,getattr(a,"gate_a",None))
    if a.command in ("aggregate","replay"):
        ledger = external(a.admissions,"W4_ADMISSIONS_SHA256")
        if a.command=="aggregate":
            result = gate_archive.aggregate(a.out,a.receipts,ledger,*paths,policy=policy,roster=roster)
        else:
            gate_archive.check_ledger(policy,roster,ledger)
            lane = roster["slots"][a.slot]["job"]
            result = gate_archive.replay(a.out,a.archive,a.digest,a.listing,lane,ledger["producers"][a.slot],
                                         ledger["tickets"][a.slot],*paths,policy=policy,roster=roster,slot=a.slot)
    else:
        record = decode(a.inventory.read_bytes())
        result = gate_driver.collect(a.out,policy,roster,record,a.lane,getattr(a,"experiment","baseline"),*paths,
                                     staged=a.staged.absolute() if a.command=="baseline" else None)
    return diagnostics(a.command,result)


if __name__ == "__main__":
    raise SystemExit(main())
