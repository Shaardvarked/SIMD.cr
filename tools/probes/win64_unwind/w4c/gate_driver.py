"""One admitted W4 job. Rehearsals and historical control layouts never enter this path."""
import json
import os
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

sys.path.insert(0,str(Path(__file__).resolve().parent))
import inventory as inv
from inventory import decode, digest, encode, require
import controls
import baseline_plan as baseline
import baseline_observe
import layout
import libraries
import gate_policy
import prerequisite_driver as pairs
import public_process
import value_process
from recovery_plan import save


def _strict(root,record,original,pins,producer):
    """The old three probes retain the independent strict validator."""
    meta = decode((root/"files.json").read_bytes())
    require({p.name for p in root.iterdir()} ==
            {"strict.zip","frames","direct","guards","layouts","files.json","assignment.json","fixtures.json"}
            and set(meta) == {"strict","files"} and
            meta["files"] == {f.relative_to(root).as_posix():controls.sha(f)
                              for f in root.rglob("*") if f.is_file() and f != root/"files.json"}
            and (root/"assignment.json").read_bytes() == encode(original),"control listing")
    proof = meta["strict"]
    with TemporaryDirectory(prefix="w4-strict-") as tmp:
        strict = Path(tmp)/"checked"
        # W3 derives its identity from the environment. Use the independently
        # admitted producer only in the validator subprocess, including on later replay.
        ctx = original["context"]
        require(record["context"] == ctx and record["job"] == original["job"], "strict producer")
        env = dict(os.environ, GITHUB_SHA=ctx["head"], GITHUB_RUN_ID=str(ctx["run"]),
                   GITHUB_RUN_ATTEMPT=str(ctx["attempt"]), GITHUB_JOB=original["job"])
        controls.python(controls.PROBE/"validate.py",strict,"--archive",root/"strict.zip",
                        "--expect","strict","--digest",proof["zip"],"--listing",proof["listing"],
                        "--job",original["job"],env=env)
        links = libraries.strict(pins,original["profile"],strict)
    groups = controls.fixtures(root,record,original,replay=True,direct_plan=producer["direct_plan"])
    require((root/"fixtures.json").read_bytes()==encode(groups), "fixture results")
    return links


def helper_fingerprint(layouts):
    return digest(encode({name:{sym:row["shape"] for sym,row in data["bodies"].items() if "/" in sym}
                          for name,data in layouts["images"].items() if name.startswith("startup/")}))


def stage(out, record, lane, gate_b):
    """Build the private images once. The pre-job policy pins both exact image sets."""
    require(sys.platform == "win32" and os.environ.get("GITHUB_JOB") == lane, "Windows producer only")
    controls.admit(record, inv.actions_context(), lane, json.loads(controls.PINS.read_bytes()))
    public_process.verify_host(record)
    public = public_process.plan(gate_b,record)
    out = out.resolve()
    out.mkdir()
    public_process.prepare(out/"public",gate_b,record)
    values = value_process.prepare(out/"values",public,record)
    published = public_process.observer_layout(out/"public",public,prepared=True)
    review = _review(record,published,values)
    save(out/"review.json", encode(review), False)
    return review


def _review(record, public, values):
    require(public["images"].keys() == values["images"].keys() == set(layout.MODES)
            and set(public["images"].values()).isdisjoint(values["images"].values()),
            "missing or shared companion images")
    return dict(inventory=digest(encode(record)), public=public, values=values,
                public_images=digest(encode(public["images"])), value_images=digest(encode(values["images"])))


def _baseline(root, layouts, assignment, scopes, record, approved, h1, gate_b, runtime, staged=None,
              *, host_mask, diagnostics=None):
    collect = runtime is not None
    prepared = root/"sealed"
    mapping = root/"controls/layouts"
    images = baseline.seal(prepared,mapping,layouts,h1,gate_b,scopes,assignment,replay=not collect)
    plan = baseline.preflight(prepared,images,gate_b,scopes,assignment,record)
    plan["helpers"] = helper_fingerprint(layouts)
    if collect:
        expected = plan["public"]["runtime"]
        require({p.name:controls.sha(p) for p in runtime.iterdir()} == expected, "startup runtime drift")
        require(staged is not None and not staged.is_symlink() and
                {p.name for p in staged.iterdir()} == {"public","values","review.json"},
                "missing private observer stage")
    candidate = staged/"public" if collect else root/"public/layouts"
    companion = staged/"values" if collect else root/"values/layouts"
    numeric = public_process.observer_layout(companion,value_process.assignment_for(plan)[0],prepared=collect)
    public_layout = public_process.observer_layout(candidate,plan["public"],prepared=collect)
    review = _review(record,public_layout,numeric)
    if collect:
        require((staged/"review.json").read_bytes() == encode(review), "changed staged observer builds")
    plan.update(public_images=public_layout["images"],value_images=numeric["images"])
    path = root/"preflight.json"
    preflight = save(path,encode(plan),not collect)
    if collect:
        with open(os.environ["GITHUB_OUTPUT"],"a",encoding="utf-8") as stream:
            print("baseline_preflight="+preflight,file=stream)
        print("Sealed startup and ordinary predictions",preflight,flush=True)
    reviewed = (plan["helpers"] == approved["helpers"] and
                all(review[k] == approved[k] for k in ("public_images","value_images")))
    if not reviewed and collect:
        # Keep unrecognized layouts for review. Never retain runtime DLLs.
        for label,src in (("public",candidate),("values",companion)):
            for mode in layout.MODES:
                folder = root/"unreviewed"/label/mode
                folder.mkdir(parents=True)
                shutil.copyfile(src/mode/public_process.EXE,folder/public_process.EXE)
    require(reviewed, "unreviewed baseline helpers or observer images")
    result = baseline_observe.observe(root/"observations",prepared,plan,gate_b,scopes,assignment,
                                      runtime=runtime,layouts=mapping,host_mask=host_mask,diagnostics=diagnostics)
    approval = dict(prepared=str(candidate), assignment=public_layout["assignment"],
                    seal=digest(encode(public_layout)))
    if collect:
        public = public_process.collect(root/"public",gate_b,record,approval)
    else:
        public = public_process.replay(root/"public",gate_b,record,approval,diagnostics=diagnostics)
    values = value_process.run(root/"values",plan,gate_b,numeric,prepared=companion if collect else None,
                               diagnostics=diagnostics.numerical if diagnostics else None)
    require(controls.sha(path) == preflight, "modified native preflight")
    return dict(preflight=preflight, launches=result["seal"], modes=result["modes"],
                public=digest(encode(public)), values=values, held=public["held"]+[
                    "direct and division path witnesses", "VDP calibration", "full numerical status"],
                qualification_credit=False)


def _job(root,ticket,verified,h1,gate_b,gate_a,*,producer=None,staged=None,diagnostics=None):
    collect = producer is None
    record,original,pins = verified
    experiment = ticket["experiment"]
    main = experiment == "baseline"
    if main:
        scopes = baseline.manifest(gate_b)
        assignment = baseline.assign(scopes,record,original)
    else:
        assignment = pairs.plan(gate_b,record,experiment)
    assignment_hash = save(root/"assignment.json",encode(assignment),not collect)
    admission = save(root/"admission.json",encode(ticket),not collect)
    folder = root/"controls"
    with TemporaryDirectory(prefix="w4-private-") as tmp:
        runtime = Path(tmp)/"runtime" if collect and main else None
        if collect:
            with open(os.environ["GITHUB_OUTPUT"],"a",encoding="utf-8") as stream:
                print("w4_inventory="+encode(record).decode().strip(),file=stream)
                print("w4_admission="+admission,file=stream)
                print("w4_assignment="+assignment_hash,file=stream)
            inventory = Path(tmp)/"inventory"
            inventory.mkdir()
            (inventory/inv.MEMBER).write_bytes(encode(record))
            if runtime:
                runtime.mkdir()
            links = controls.collect(folder,inventory,runtime=runtime,strict_dir=Path(tmp)/"strict")
            direct_plan = controls.sha(folder/"direct/plan.json")
        else:
            links = _strict(folder,record,original,pins,producer)
            direct_plan = producer["direct_plan"]
        require(digest(encode(json.loads(controls.PINS.read_bytes()))) == original["manifest"],
                "changed controls profile")
        layouts = layout.verify(folder/"layouts",stack=record["stack"],baseline=main)
        require(links == layouts["libraries"], "strict/control library mismatch")
        if main:
            # Both paths independently verified the standalone FXSAVE trailer.
            direct = decode((folder/"fixtures.json").read_bytes())["direct"]
            result = _baseline(root,layouts,assignment,scopes,record,ticket["approval"],h1,gate_b,runtime,staged,
                               host_mask=direct["mask"],diagnostics=diagnostics)
        else:
            run = pairs.collect if collect else pairs.replay
            result = run(root/"pair",gate_b,record,experiment,gate_a=gate_a,links=links)
    expected = {"assignment.json","admission.json","controls","results.json"}
    expected.update({"sealed","observations","preflight.json","public","values"} if main else {"pair"})
    summary = dict(assignment=assignment_hash, admission=admission, pair_id=ticket["pair_id"],
                   experiment=experiment, job=record["job"], direct_plan=direct_plan,
                   controls=controls.sha(folder/"files.json"), result=digest(encode(result)),
                   qualification_credit=False)
    # A successful producer may have a valid but incomplete measurement.
    # These reasons are recomputed on replay, never copied from the producer.
    holds = list(result["held"]) if main else []
    scopes = assignment["modes"].values() if main else (assignment,)
    if any(scope["held_host_cap"] for scope in scopes):
        holds.append("held_host_cap")
    summary.update(status="held" if holds else "measured", holds=holds)
    if main:
        summary.update(preflight=result["preflight"],launches=result["launches"])
    save(root/"results.json",encode(summary),not collect)
    if not collect:
        expected.add("files.json")
    require({p.name for p in root.iterdir()} == expected, "job members")
    return summary


def collect(out, policy, roster, record, lane, experiment, h1, gate_b, gate_a, *, staged=None):
    require(sys.platform == "win32" and os.environ.get("GITHUB_JOB")==lane,
            "requires a fresh admitted Windows allocation")
    ctx = inv.actions_context()
    ticket,verified = gate_policy.bind(policy,roster,record,lane,experiment,ctx)
    require(ticket["roster"] == gate_policy.seal(roster), "old slot in a supplemental run")
    public_process.verify_host(verified[0])
    out.mkdir()
    summary = _job(out,ticket,verified,h1,gate_b,gate_a,staged=staged)
    require(ctx == inv.actions_context(), "producer changed")
    payload = {p.relative_to(out).as_posix():controls.sha(p) for p in sorted(out.rglob("*")) if p.is_file()}
    listing = save(out/"files.json",encode(payload),False)
    with open(os.environ["GITHUB_OUTPUT"],"a",encoding="utf-8") as stream:
        print("w4_listing="+listing,file=stream)
        print("w4_summary="+encode(summary).decode().strip(),file=stream)
    return summary


def verify(root,ticket,lane,producer,h1,gate_b,gate_a,*,policy,roster,slot,diagnostics=None):
    ctx = gate_policy.context(policy,roster["slots"][slot])
    rebuilt,verified = gate_policy.bind(policy,roster,ticket["inventory"],lane,
                                       producer["experiment"],ctx,slot=slot)
    require(encode(rebuilt)==encode(ticket), "wrong pre-observation binding")
    result = _job(root,ticket,verified,h1,gate_b,gate_a,producer=producer,diagnostics=diagnostics)
    require(encode(producer) == encode(result), "producer preflight or job identity changed")
    return result
