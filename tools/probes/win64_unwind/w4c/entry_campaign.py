"""R9 producer and Linux reconstruction. No enrollment or fallback to a prior job."""
from dataclasses import dataclass
from pathlib import Path
import re
import secrets
from tempfile import TemporaryDirectory

import baseline_capabilities
import baseline_inputs
import controls
import entry_admission as admission
import entry_baseline
import entry_products as products
import entry_scope
import entry_status
import gate_archive
import gate_driver
import gate_policy
import inventory as inv
from inventory import decode, digest, encode, require
import layout
import numerical_plan
import path_process
import public_process
from recovery_plan import save
import supplement_build as images


@dataclass(frozen=True)
class Schedule:
    preflight: bytes
    catalog: dict
    paths: dict


def schedule(registered, record, original, nonce, checks, proofs, baseline, bounds, ref, *, scopes=None):
    """Seal the whole linked baseline as well as every new status and path input."""
    require(type(nonce) is str and re.fullmatch("[a-f0-9]{64}",nonce),"entry nonce")
    catalog = numerical_plan.load(baseline_inputs.PATH)
    if scopes is None:
        scopes = entry_scope.scopes()
    cpu = record["cpu"]
    baseline_capabilities.validate(scopes,catalog["table"],cpu)
    paths,status = {},{}
    for mode,scope in scopes.items():
        paths[mode] = path_process.plan(bounds[mode],catalog,scope,cpu,ref["path_pairs"][mode])
        require(not paths[mode].seal["held"],"unavailable target route")
        status[mode] = entry_status.plan(catalog,scope,cpu,mode,ref["status_images"][mode])
    preflight = dict(schema="w4-entry-preflight-1",nonce=nonce,inventory=record,
                     registration=gate_policy.seal(registered),assignment=gate_policy.seal(original),
                     controls=checks,products=proofs,baseline=baseline,paths={k:p.seal for k,p in paths.items()},
                     status=status,qualification_credit=False)
    return Schedule(encode(preflight),catalog,paths)


def _controls(folder, record, original, pins, outputs):
    expected = dict(assignment=gate_policy.seal(original),controls_listing=controls.sha(folder/"files.json"),
                    direct_plan=controls.sha(folder/"direct/plan.json"))
    require(encode(outputs)==encode(expected),"entry control step outputs")
    links = gate_driver._strict(folder,record,original,pins,outputs)
    layouts = layout.verify(folder/"layouts",stack=record["stack"],baseline=True)
    helpers = gate_driver.helper_fingerprint(layouts)
    require(links==layouts["libraries"] and
            helpers==pins["profiles"][original["profile"]]["baseline_images"]["helpers"],
            "entry helper identity or link inputs")
    return layouts,dict(outputs,libraries=gate_policy.seal(links),helpers=helpers)


def _reconstruct(root, registered, record, original, pins, nonce, outputs, *, replay):
    ref = products.reference()
    layouts,checks = _controls(root/"controls",record,original,pins,outputs)
    proofs = products.verify(root/"images",ref,pins)
    baseline = entry_baseline.seal(root,layouts,record,original,ref["all_images"],replay=replay)
    bounds = products.bind_paths(root,ref)
    return schedule(registered,record,original,nonce,checks,proofs,baseline,bounds,ref)


def prepare(root, registered, inventory_dir, lane):
    """Run only controls and build. Never upload the private runtime libraries."""
    record = decode((inventory_dir/inv.MEMBER).read_bytes())
    context = inv.actions_context()
    admission.check_approval(registered,context)
    inv.validate(record,context,lane)
    # Preserve a valid inventory even when this VM cannot run the assigned probes.
    root.mkdir()
    save(root/inv.MEMBER,encode(record),False)
    original,pins = admission.admit(registered,context,lane,record)
    public_process.verify_host(record)
    images.installed(pins,original["profile"])
    guard = products.reference()["all_images"]["guard/S1"]
    with TemporaryDirectory(prefix="w4-controls-") as tmp:
        runtime = Path(tmp)/"runtime"
        runtime.mkdir()
        controls.collect(root/"controls",inventory_dir,runtime=runtime,strict_dir=Path(tmp)/"strict",
                         guard_image=guard)
        require(images.members(runtime)==pins["guard_runtime"],"unapproved startup runtime")
    products.build(root/"images",record,pins)
    public_process.verify_host(record)


def seal(root, registered, lane, outputs):
    record = decode((root/inv.MEMBER).read_bytes())
    original,pins = admission.authorize(registered,inv.actions_context(),lane,record)
    plan = _reconstruct(root,registered,record,original,pins,secrets.token_hex(32),outputs,replay=False)
    public_process.verify_host(record)
    file = root/"preflight.json"
    save(file,plan.preflight,False)
    return file


def _observe(root, plan, sealed, challenge, stage, observed, *, pids=None, ref=None, scopes=None, edited=False):
    """Enforce chronological PID reuse across all H1, path and status observers."""
    collecting = stage is not None
    require(encode({k:p.seal for k,p in plan.paths.items()})==encode(sealed["paths"]),
            "entry path schedule drift")
    if pids is None:
        pids = {}
    results = {}
    baseline = entry_baseline.observe(root,sealed["baseline"],sealed["inventory"],challenge,
                stage=stage/"baseline" if collecting else None,pids=pids,scopes=scopes,edited=edited)
    responses = root/"responses"
    if collecting:
        if ref is None:
            ref = products.reference()
        pins = admission.manifest()
        responses.mkdir()
    for mode in controls.MODES:
        folder = responses/mode
        exes = {}
        if collecting:
            folder.mkdir()
            images.check_mode(stage/"supplement",mode,ref,pins)
            exes = {k:stage/"supplement"/mode/k/v for k,v in images.FILES.items()}
        status = entry_status.observe(plan.catalog,sealed["status"][mode],challenge,folder/"status",pids,
                    executable=exes.pop("status",None),
                    observed=observed.setdefault(mode,{}) if observed is not None else None)
        paths = path_process.observe(plan.paths[mode],folder/"paths",challenge,
                                     executables=exes if collecting else None,pids=pids)
        if collecting:
            images.check_mode(stage/"supplement",mode,ref,pins)
        require({p.name for p in folder.iterdir()}=={"paths","status"},"unexpected entry responses")
        results[mode] = dict(status=status,paths=paths)
    require({p.name for p in responses.iterdir()}==set(controls.MODES),"entry mode set")
    parity = entry_status.parity(sealed["status"],{m:v["status"] for m,v in results.items()},
                                 baseline["numerical"])
    return dict(baseline=baseline,modes=results,parity=parity)


def _finish(root, plan, archive, metadata, *, stage=None, observed=None):
    replay = stage is None
    sealed = decode(plan.preflight)
    before = save(root/"preflight.json",plan.preflight,True)
    challenge = admission.publication(archive,metadata,sealed)
    save(root/"publication.json",encode(metadata),replay)
    outcomes = _observe(root,plan,sealed,challenge,stage,observed)
    save(root/"preflight.json",plan.preflight,True)
    products.check_products(root/"images",products.reference())
    summary = dict(schema="w4-entry-result-1",preflight=before,challenge=challenge,nonce=sealed["nonce"],
                   artifact_id=metadata["id"],status="pending_review",qualification_credit=False,**outcomes)
    save(root/"summary.json",encode(summary),replay)
    expected = {inv.MEMBER,"preflight.json","publication.json","controls","images","sealed",
                "baseline","responses","summary.json"}
    require({p.name for p in root.iterdir()}==expected|({"files.json"} if replay else set()),
            "entry members")
    files = images.members(root)
    files.pop("files.json",None)
    require(not any(name.lower().endswith(".dll") for name in files),"private runtime in archive")
    save(root/"files.json",encode(files),replay)
    return summary


def _receipt(root, summary):
    return dict(listing=controls.sha(root/"files.json"),summary=gate_policy.seal(summary),
                preflight=summary["preflight"],challenge=summary["challenge"])


def collect(root, registered, lane, archive, metadata, outputs):
    record = decode((root/inv.MEMBER).read_bytes())
    original,pins = admission.authorize(registered,inv.actions_context(),lane,record)
    public_process.verify_host(record)
    nonce = decode((root/"preflight.json").read_bytes())["nonce"]
    plan = _reconstruct(root,registered,record,original,pins,nonce,outputs,replay=True)
    with TemporaryDirectory(prefix="w4-entry-") as tmp:
        stage = Path(tmp)/"runtime"
        ref = products.reference()
        distribution = images.installed(pins,original["profile"])
        products.stage(root/"images",stage,distribution,ref,pins)
        summary = _finish(root,plan,archive,metadata,stage=stage)
        products.check_stage(stage,ref,pins)
    public_process.verify_host(record)
    return _receipt(root,summary)


def replay_lane(root, registered, context, lane, publication, metadata, capture, expected, producer, outputs):
    """Consume both independent provider artifacts. No native process can start here."""
    gate_archive.extract(capture,root,expected,producer["listing"])
    record = decode((root/inv.MEMBER).read_bytes())
    original,pins = admission.authorize(registered,context,lane,record)
    nonce = decode((root/"preflight.json").read_bytes())["nonce"]
    plan = _reconstruct(root,registered,record,original,pins,nonce,outputs,replay=True)
    observed = {}
    summary = _finish(root,plan,publication,metadata,observed=observed)
    require(encode(producer)==encode(_receipt(root,summary)),"changed entry receipt")
    return plan,summary,observed
