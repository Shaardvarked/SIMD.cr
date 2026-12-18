"""Replay complete jobs before comparing their coverage. No validation receipt or native credit."""
from pathlib import Path, PurePosixPath
import re
import shutil
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

sys.path.insert(0,str(Path(__file__).resolve().parent))
import gate_driver
import gate_policy
import gate_jobs
import gate_coverage
import prerequisites
import positions
import baseline_plan
import baseline_results
import baseline_capabilities
import correspondence
from baseline_evidence import Evidence
from controls import sha
from inventory import LANES, decode, digest, encode, require
from recovery_plan import save


def extract(archive, root, expected, listing):
    require(sha(archive) == expected, "job ZIP digest")
    with ZipFile(archive) as z:
        info = z.infolist()
        require(0 < len(info) <= 50000 and sum(i.file_size for i in info) <= 8*1024**3 and
                len({i.filename.casefold() for i in info}) == len(info) and
                all(not i.flag_bits & 1 and i.external_attr >> 28 in (0,8,4) for i in info),
                "job ZIP types, count or size")
        names = {i.filename for i in info if not i.is_dir()}
        dirs = {p.as_posix()+"/" for name in names for p in PurePosixPath(name).parents if p.parts}
        require("files.json" in names and z.getinfo("files.json").file_size <= 16*1024**2 and
                all(i.filename in dirs and not i.file_size for i in info if i.is_dir()), "job listing")
        raw = z.read("files.json")
        require(digest(raw) == listing, "job listing digest")
        files = decode(raw)
        require(set(files) == names-{"files.json"}, "job member set")
        for name in names:
            p = PurePosixPath(name)
            require(re.fullmatch("[A-Za-z0-9._,+/-]+",name) and p.parts and not p.is_absolute()
                    and p.as_posix()==name and ".." not in p.parts and
                    all(not s.endswith(".") for s in p.parts), "job member path")
        root.mkdir()
        for name in sorted(names):
            target = root/name
            target.parent.mkdir(parents=True,exist_ok=True)
            with z.open(name) as src, target.open("xb") as dst:
                shutil.copyfileobj(src,dst)
            require(sha(target) == (listing if name == "files.json" else files[name]), "job member digest")


def _producer(producer, ticket, expected, listing):
    """All producer fields come from pinned job outputs outside the measured ZIP."""
    require(set(producer) == {"artifact","summary","archive","listing","conclusion","vm","job_id"}
            and producer["conclusion"] == "success"
            and all(re.fullmatch("[1-9][0-9]*",producer[k]) for k in ("artifact","job_id"))
            and re.fullmatch("[a-f0-9]{64}",producer["vm"])
            and producer["archive"] == expected and producer["listing"] == listing
            and producer["summary"]["admission"] == digest(encode(ticket))
            and producer["summary"]["experiment"] == ticket["experiment"], "producer outcome or identity")


def admissions(policy,roster,outputs,*,prior=None):
    """Linux builds the ledger from its trusted roster, per-job outputs and Actions metadata."""
    gate_policy.check(policy)
    gate_policy.validate_roster(policy,roster)
    experiment = policy["experiment"]
    require(type(outputs) is dict, "expected per-job outputs")
    slots = roster["slots"]
    tickets,producers = {},{}
    if len(slots)>len(LANES):
        # Previously attested jobs retain their outcomes even when uploads have expired.
        last = max(slots,key=gate_coverage.order)
        previous = dict(roster,slots={k:v for k,v in slots.items() if k!=last})
        check_ledger(policy,previous,prior)
        tickets.update(prior["tickets"])
        producers.update(prior["producers"])
        require(last not in producers and not outputs.keys() & (tickets.keys() | producers.keys()),
                "cannot replace prior job outcomes")
    else:
        require(prior is None, "unexpected prior ledger")
    for slot,seat in slots.items():
        if slot in tickets:
            continue
        lane = seat["job"]
        ctx = gate_policy.context(policy,seat)
        raw = outputs.get(slot,{})
        tickets[slot] = None
        outcome = {}
        try:
            outcome = gate_jobs.outcome(ctx,lane,experiment,raw)
            if outcome["conclusion"]!="success":
                producers[slot] = outcome
                continue
            record = decode((raw["w4_inventory"]+"\n").encode())
            ticket,_ = gate_policy.bind(policy,roster,record,lane,experiment,ctx,slot=slot)
            summary = decode((raw["w4_summary"]+"\n").encode())
            if experiment == "baseline":
                # These outputs were written before the first observation. The
                # summary is written at completion and rebuilt again from the ZIP.
                for field in ("preflight","launches"):
                    require(re.fullmatch("[a-f0-9]{64}", summary[field])
                            and raw["baseline_"+field] == summary[field],
                            "baseline "+field+" differs from pre-observation seal")
                require(summary["status"] == "held" and summary["holds"], "unqualified baseline required")
            require(raw["w4_assignment"]==summary["assignment"] and raw["w4_admission"]==summary["admission"]
                    and summary["pair_id"]==ticket["pair_id"] and summary["job"]==lane
                    and raw["direct_plan"]==summary["direct_plan"]
                    and raw["w4_status"]==summary["status"] and summary["qualification_credit"] is False,
                    "changed producer outputs")
            producer = dict(outcome,artifact=raw["artifact"],archive=raw["digest"].removeprefix("sha256:"),
                            listing=raw["w4_listing"],summary=summary)
            _producer(producer,ticket,producer["archive"],producer["listing"])
            tickets[slot],producers[slot] = ticket,producer
        except (ValueError,KeyError,TypeError,AttributeError) as error:
            producers[slot] = dict(outcome,conclusion="invalid",error=str(error))
    for name in outputs.keys()-tickets.keys():
        producers[name] = dict(conclusion="undeclared")
    return dict(schema="w4-admissions-2",experiment=experiment,roster=gate_policy.seal(roster),
                tickets=tickets,producers=producers)


def check_ledger(policy,roster,ledger):
    gate_policy.validate_roster(policy,roster)
    require(type(ledger) is dict and ledger.keys()=={"schema","experiment","tickets","producers","roster"}
            and ledger["schema"]=="w4-admissions-2" and ledger["experiment"]==policy["experiment"]
            and ledger["roster"]==gate_policy.seal(roster)
            and type(ledger["tickets"]) is dict and type(ledger["producers"]) is dict
            and ledger["tickets"].keys()==roster["slots"].keys(), "invalid job ledger")


def replay(out, archive, expected, listing, lane, producer, ticket, h1, gate_b, gate_a, *, policy,roster,slot):
    _producer(producer,ticket,expected,listing)
    with TemporaryDirectory(prefix="w4-replay-") as temp:
        root = Path(temp)/"job"
        extract(archive,root,expected,listing)
        diagnostics = None
        if ticket["experiment"] == "baseline":
            scopes = baseline_plan.manifest(gate_b)
            diagnostics = Evidence(scopes,ticket["inventory"]["cpu"])
        result = gate_driver.verify(root,ticket,lane,producer["summary"],h1,gate_b,gate_a,
                                    policy=policy,roster=roster,slot=slot,diagnostics=diagnostics)
        job = decode((root/"assignment.json").read_bytes())
        direct = decode((root/"controls/fixtures.json").read_bytes())["direct"]
        out.mkdir()
        reports = {}
        if ticket["experiment"] == "baseline":
            images = decode((root/"preflight.json").read_bytes())["images"]["modes"]
            reports["diagnostics"] = diagnostics.finish(job,images,direct)
            reports["correspondence"] = correspondence.verify(root)
            # Keep source identities for fixed controls. Bind each body to the
            # actual ordered two-seed response vector as well.
            values = {uid:r["expected"] for rows in scopes.values() for uid,r in rows.items()
                      if gate_coverage.baseline_observable(r)}
            reports["tables"] = baseline_results.write(out,root,job,scopes,values)
            held = {uid:reason for m in job["modes"].values() for uid,reason in m["held_host_cap"].items()}
        else:
            result_rows = decode((root/"pair/results.json").read_bytes())["observations"]
            values = gate_coverage.paired_values(job,result_rows)
            held = {uid:job["missing"] for uid in job["held_host_cap"]}
        entry = dict(summary=result, artifact=producer["artifact"], archive=expected, listing=listing,
                     stack=job["stack"], context=job["context"], allocation=job["allocation"],
                     manifest=decode((root/"controls/assignment.json").read_bytes())["manifest"],
                     vm=producer["vm"], job_id=producer["job_id"], conclusion=producer["conclusion"],
                     checked=sorted(values), values=values, held_host_cap=held, challenge=direct["challenge"],
                     stream=direct["process"]["result"], qualification_credit=False, **reports)
        save(out/"review.json",encode(entry),False)
        return entry


def _expected(gate_b, experiment):
    if experiment == "baseline":
        scopes = baseline_plan.manifest(gate_b).values()
    else:
        require(experiment in prerequisites.PAIRS, "unknown campaign")
        data = prerequisites.reconcile(gate_b,positions.INDEX)
        scopes = (s for name,s in data["scopes"].items() if name.startswith(experiment+"/"))
    return {k:v for scope in scopes for k,v in scope.items()}


def _collect(rows, outcomes, errors, out, receipts, admissions, h1, gate_b, gate_a, policy, roster):
    tickets, producers = admissions["tickets"], admissions["producers"]
    slots = sorted(tickets,key=gate_coverage.order)
    present = {p.name for p in receipts.iterdir()} if receipts.is_dir() else set()
    for name in sorted((present | producers.keys())-tickets.keys()):
        errors[name] = "undeclared result or payload"
    for slot in slots:
        producer = producers.get(slot,{})
        ticket = tickets[slot]
        path = receipts/slot
        try:
            conclusion = producer.get("conclusion","missing")
            outcomes[slot] = dict(conclusion=conclusion, admission=digest(encode(ticket)) if ticket else None,
                                  artifact_present=slot in present, job_id=producer.get("job_id"))
            require(conclusion=="success", "job "+str(conclusion)+" "+producer.get("error",""))
            require(slot in present and path.is_dir() and not path.is_symlink()
                    and {p.name for p in path.iterdir()} == {"job.zip"}
                    and not (path/"job.zip").is_symlink(), "missing or unexpected lane payload")
            lane = ticket["job"]
            require(lane in LANES and (slot not in LANES or lane == slot)
                    and ticket["experiment"] == admissions["experiment"], "wrong admitted lane or experiment")
            rows[slot] = replay(out/slot,path/"job.zip",producer["archive"],producer["listing"],lane,
                                producer,ticket,h1,gate_b,gate_a,policy=policy,roster=roster,slot=slot)
            outcomes[slot]["status"] = rows[slot]["summary"]["status"]
        except Exception as error:
            # Save every independently admissible pair and report all failures together.
            errors[slot] = f"{type(error).__name__}: {error}"


def aggregate(out,receipts,admissions,h1,gate_b,gate_a,*,policy,roster):
    """The independently sealed ledger lists even unsuccessful jobs without a ZIP."""
    out.mkdir()
    rows, outcomes, errors = {}, {}, {}
    expected, slots = {}, set(LANES)
    try:
        gate_policy.check(policy)
        gate_policy.validate_roster(policy,roster)
        slots.update(roster["slots"])
        expected = _expected(gate_b,policy["experiment"])
        check_ledger(policy,roster,admissions)
        _collect(rows,outcomes,errors,out,receipts,admissions,h1,gate_b,gate_a,policy,roster)
    except Exception as error:
        errors["ledger"] = f"{type(error).__name__}: {error}"
    contributors, capability_hash = set(), None
    if not errors and policy["experiment"] == "baseline" and rows and rows.keys() == slots:
        try:
            coverage = baseline_capabilities.reconcile(gate_b,expected,rows,admissions["tickets"])
            capability_hash = save(out/"capabilities.json",encode(coverage),False)
            contributors = baseline_capabilities.contributors(coverage,gate_coverage.order)
        except (KeyError,TypeError,ValueError) as error:
            errors["capabilities"] = str(error)
    result = gate_coverage.compare(rows,expected,slots,interval_contributors=contributors)
    if capability_hash:
        result["capabilities"] = capability_hash
    result.update(admissions=digest(encode(admissions)), outcomes=outcomes, errors=errors,
                  missing_jobs=sorted(slots-rows.keys()))
    failures = any(result[k] for k in ("errors","missing_jobs","missing","extra","duplicated","conflicting"))
    holds = [k for k in ("unobservable","pending_witness","held_host_cap","pending_exclusions",
                          "diagnostic_only") if result.get(k)]
    if not failures and policy["experiment"]=="baseline" and not holds:
        holds.append("independent path and numerical witnesses")
    result.update(status="failed" if failures else "held" if holds else "measured", holds=holds)
    save(out/"coverage.json",encode(result),False)
    require(not failures, "incomplete or conflicting native coverage, see coverage.json")
    return result
