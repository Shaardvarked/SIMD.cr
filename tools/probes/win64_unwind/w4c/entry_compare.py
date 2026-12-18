"""Cross-host reconciliation of independently replayed R9 archives only."""
from collections import Counter

import controls
import entry_admission
import entry_baseline
import entry_scope
import entry_status
import gate_policy
from inventory import LANES, decode, digest, encode, require
from supplement_admission import pair
from supplement_compare import path_outcomes
import supplement_inputs


def _lane(registered, lane, replay, job):
    plan,summary,observed = replay
    preflight = decode(plan.preflight)
    record = preflight["inventory"]
    require(job.keys()=={"job","job_id","runner_id","context","artifact_id","result_id","conclusion"}
            and type(job["result_id"]) is int and job["result_id"]>0 and job["job"]==lane,
            "wrong external entry job")
    original,_ = entry_admission.admit(registered,job["context"],lane,record)
    require(preflight["schema"]=="w4-entry-preflight-1" and summary["schema"]=="w4-entry-result-1"
            and preflight["registration"]==gate_policy.seal(registered)
            and preflight["assignment"]==gate_policy.seal(original)
            and summary["preflight"]==digest(plan.preflight)
            and summary["nonce"]==preflight["nonce"] and summary["artifact_id"]==job["artifact_id"]
            and summary["status"]=="pending_review"
            and summary["qualification_credit"] is preflight["qualification_credit"] is False
            and encode(summary["baseline"]["cpu"])==encode(record["cpu"]),"wrong entry replay")
    require(observed.keys()==summary["modes"].keys()==preflight["paths"].keys()==set(controls.MODES),
            "incomplete entry modes")
    parity = entry_status.parity(preflight["status"],{k:r["status"] for k,r in summary["modes"].items()},
                                 summary["baseline"]["numerical"])
    require(encode(parity)==encode(summary["parity"]),"wrong numerical comparison")
    receipt = dict(job,allocation=record["allocation"],challenge=summary["challenge"],
                   nonce=preflight["nonce"],preflight=summary["preflight"],summary=gate_policy.seal(summary))
    return receipt,preflight


def _paths(bound, scope, plans, results):
    expected = {u:[u] for u,v in scope.items() if v["key"][6] in ("public","witness")}
    checks,accesses,rows = Counter(),{},{}
    for lane in LANES:
        scheduled = plans[lane]
        paths = results[lane]
        require(paths["plan"]==gate_policy.seal(scheduled) and paths["mode"]==bound["mode"] and
                scheduled["binding"]==gate_policy.seal(bound) and scheduled["scope"]==gate_policy.seal(scope)
                and paths["assigned"]==expected and not paths["held"] and
                paths["qualification_credit"] is scheduled["qualification_credit"] is False,
                "entry path identity or eligibility")
        grid = set(paths["grid"])
        require(len(grid)==len(paths["grid"])==140 and not grid.intersection(expected) and
                paths["results"].keys()==expected.keys()|grid and
                len(scheduled["trials"])==len(paths["results"]),"incomplete entry trials")
        rows[lane] = path_outcomes(bound,scheduled,paths,accesses,checks)
    require(checks["shared_trials"]==len(accesses)==len(expected)+140 and
            checks["generated_frozen"]==(8 if bound["mode"] in ("S1","S2") else 0),
            "path or generated-loop coverage disagreement")
    return dict(lanes=rows,checks=dict(checks))


def compare(registered, replays, jobs):
    require(replays.keys()==jobs.keys()==set(LANES),"entry requires both jobs")
    receipts,plans = {},{}
    for lane in LANES:
        receipts[lane],plans[lane] = _lane(registered,lane,replays[lane],jobs[lane])
    pair(registered,receipts)
    require(len({r[k] for r in receipts.values() for k in ("artifact_id","result_id")})==4,
            "shared entry publication")
    baseline = entry_baseline.compare({k:s["baseline"] for k,(_,s,_) in replays.items()})
    _,bounds = supplement_inputs.load()
    modes = {}
    for mode,scope in entry_scope.scopes().items():
        results = {lane:s["modes"][mode] for lane,(_,s,_) in replays.items()}
        paths = _paths(bounds[mode],scope,{k:p["paths"][mode] for k,p in plans.items()},
                       {k:r["paths"] for k,r in results.items()})
        status = entry_status.compare({k:p["status"][mode] for k,p in plans.items()},
                    {k:r["status"] for k,r in results.items()},{k:o[mode] for k,(_,_,o) in replays.items()})
        modes[mode] = dict(paths=paths,status=status)
    return dict(schema="w4-entry-comparison-1",receipts=receipts,modes=modes,baseline=baseline,
                target_ids_per_host=entry_scope.TARGET,support_ids_per_host=entry_scope.SUPPORT,
                target_assignments=len(LANES)*sum(entry_scope.TARGET.values()),
                status="pending_review",qualification_credit=False)
