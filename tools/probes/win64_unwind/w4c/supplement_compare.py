"""Diagnostic comparison of two fully replayed lanes. No waiver or qualification."""
from collections import Counter

from inventory import LANES, decode, digest, encode, require
import controls
import gate_policy
import numerical_status
import path_plan
import supplement_admission as admission
import supplement_inputs


def _lane(registered, lane, plan, summary, job):
    preflight = decode(plan.preflight)
    record = preflight["inventory"]
    require(record["job"]==lane and preflight["registration"]==gate_policy.seal(registered)
            and summary["preflight"]==digest(plan.preflight)
            and summary["nonce"]==preflight["nonce"] and summary["artifact_id"]==job["artifact_id"]
            and summary["status"]=="held" and summary["qualification_credit"] is False,
            "wrong diagnostic replay")
    require(job.keys()=={"job_id","runner_id","conclusion","artifact_id","context","job"} and
            job["job"]==lane and encode(record["context"])==encode(job["context"]),"wrong external job")
    receipt = dict(job,allocation=record["allocation"],challenge=summary["challenge"],nonce=preflight["nonce"])
    return receipt,preflight


def shared_rows(first, repeat, first_batch, repeat_batch):
    """Check both graded input multisets before comparing their intersection."""
    for rows,batch in ((first,first_batch),(repeat,repeat_batch)):
        counts = {key:len(outputs) for key,outputs in rows.items()}
        require(sum(counts.values())==batch["count"] and
                numerical_status.occurrence_digest(counts)==batch["occurrences"],
                "wrong status input occurrences")
    count = 0
    for key in first.keys() & repeat.keys():
        a,b = first[key],repeat[key]
        n = min(len(a),len(b))
        require(n and a[:n]==b[:n],"cross-host status payload disagreement")
        count += n
    require(count,"no shared status inputs")
    return count


def path_outcomes(bound, scheduled, paths, accesses, checks):
    """Validate all generated remainders and reconcile each shared trial by identity."""
    rows = paths["results"]
    require(rows.keys()=={t["key"] for t in scheduled["trials"]} and
            paths["assigned"]==scheduled["assigned"] and paths["held"]==scheduled["held"]
            and paths["grid"]==scheduled["grid"],"incomplete path replay")
    pilots = Counter()
    phases = Counter()
    for t in scheduled["trials"]:
        key = t["key"]
        reply = rows[key]
        require(reply["order"]==t["events"] and reply["route"]==t["route"],"wrong path outcome")
        outcome = (t["request"],reply["output"],reply["order"],reply["route"])
        if key in accesses:
            require(accesses[key]==outcome,"cross-host path disagreement")
            checks["shared_trials"] += 1
        accesses[key] = outcome
        root = bound["sites"][reply["order"][0]]["name"]
        if root in path_plan.PILOTS:
            pilots[root] += 1
        events = [bound["sites"][i]["phase"] for i in reply["order"]]
        phases.update(events)
        if t["op"]=="FP16.from_f32" and t["mask"]=="f16c":
            remainder = t["n"]%16
            generated = int(bound["mode"] in ("S1","S2") and remainder>=8)
            tail = [phase for phase in events if phase in ("generated","scalar")]
            require(tail==["generated"]*generated+["scalar"]*(remainder-8*generated),
                    "wrong generated narrowing remainder")
            if generated and key in paths["assigned"]:
                checks["generated_frozen"] += 1
    require(pilots.keys()==set(path_plan.PILOTS),"untested pilot")
    return dict(assigned=len(paths["assigned"]),held=len(paths["held"]),grid=len(paths["grid"]),
                trials=len(rows),pilot_entries=dict(pilots),event_counts=dict(phases))


def _mode(bound, plans, outcomes, observed):
    """Compare common calls even when other scheduled calls require different hardware."""
    accesses,values,entries = {},{},{}
    checks = Counter()
    lanes = {}
    for lane in LANES:
        paths = outcomes[lane]["paths"]
        status = outcomes[lane]["status"]
        scheduled = plans[lane]["paths"][bound["mode"]]
        batches = plans[lane]["status"][bound["mode"]]["batches"]
        lanes[lane] = path_outcomes(bound,scheduled,paths,accesses,checks)
        masks = {g["mask"] or "unset" for g in batches.values()}
        require(status["values"].keys()==masks==observed[lane].keys(),"unmeasured status mask")
        if lane!=LANES[0]:
            require(masks==values.keys(),"cross-host status mask disagreement")
        for mask,value in status["values"].items():
            batch = batches[mask+"/0"]
            if mask in values:
                other = entries[mask]
                common = shared_rows(observed[LANES[0]][mask],observed[lane][mask],other,batch)
                checks["shared_status_rows"] += common
                # Compare like inputs. Grading independently checks routes and
                # every flag, including legitimate differences between tiers.
                if batch["queries"]==other["queries"]:
                    require(common==batch["count"] and values[mask]==value,"cross-host numerical disagreement")
                    checks["shared_status_masks"] += 1
                else:
                    require(batch["active"]!=other["active"],"same-host status input drift")
                    checks["different_status_streams"] += 1
            entries[mask],values[mask] = batch,value
        lanes[lane].update(batches=len(batches),calls=sum(g["count"] for g in batches.values()))
    return dict(lanes=lanes,checks=dict(checks))


def compare(registered, replays, jobs):
    """Jobs come from the independently verified workflow attempt, never from the captures."""
    require(replays.keys()==jobs.keys()==set(LANES),"missing diagnostic job")
    receipts,plans = {},{}
    for lane in LANES:
        receipts[lane],plans[lane] = _lane(registered,lane,replays[lane][0],replays[lane][1],jobs[lane])
    admission.pair(registered,receipts)
    _,bounds = supplement_inputs.load()
    modes = {m:_mode(bounds[m],plans,{k:s["modes"][m] for k,(_,s,_) in replays.items()},
                     {k:rows[m] for k,(_,_,rows) in replays.items()})
             for m in controls.MODES}
    return dict(schema="w4-diagnostic-comparison-1",receipts=receipts,modes=modes,
                status="held",qualification_credit=False)
