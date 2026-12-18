"""Diagnostic producer and archive reader. The adapter handles external job outcomes.

First prepare and publish preflight.json. Only then may a separately admitted
producer consume the retrieved artifact. Neither workflow outputs from the
measurement step nor files inside its final archive establish publication.
"""
from dataclasses import dataclass
import json
from pathlib import Path
import re
import secrets
from tempfile import TemporaryDirectory

import baseline_capabilities
import baseline_inputs
import baseline_plan
import commission_observers
import controls
import gate_archive
import gate_driver
import gate_policy
import inventory as inv
from inventory import decode, digest, encode, require
import layout
import numerical_plan
import numerical_status
import path_process
import public_process
from recovery_plan import save
import supplement_admission as admission
import supplement_build as images
import supplement_inputs


@dataclass(frozen=True)
class Schedule:
    preflight: bytes
    catalog: dict
    paths: dict
    status: dict


def schedule(registered, context, lane, record, proofs, checks, nonce):
    original,_ = admission.admit(registered,context,lane,record)
    require(type(nonce) is str and re.fullmatch("[a-f0-9]{64}",nonce),"preflight nonce")
    reference,bounds = supplement_inputs.load()
    catalog = numerical_plan.load(baseline_inputs.PATH)
    scopes = baseline_plan.manifest(baseline_inputs.PATH)
    cpu = record["cpu"]
    baseline_capabilities.validate(scopes,catalog["table"],cpu)
    paths,status = {},{}
    for mode in controls.MODES:
        paths[mode] = path_process.plan(bounds[mode],catalog,scopes[mode],cpu,reference["path_pairs"][mode])
        status[mode] = numerical_status.plan(catalog,cpu,mode,reference["status_images"][mode])
        require(len(status[mode]["batches"])==6,"incomplete diagnostic mask pairs")
    preflight = dict(schema="w4-diagnostic-preflight-1",nonce=nonce,inventory=record,
                     registration=gate_policy.seal(registered),assignment=gate_policy.seal(original),
                     controls=checks,images=proofs,paths={k:p.seal for k,p in paths.items()},
                     status=status,qualification_credit=False)
    return Schedule(encode(preflight),catalog,paths,status)


def _checks(folder, record, original, pins, outputs):
    """Replay the same strict, standalone and layout checks before publication and at readback."""
    expected = dict(assignment=gate_policy.seal(original),controls_listing=controls.sha(folder/"files.json"),
                    direct_plan=controls.sha(folder/"direct/plan.json"))
    require(encode(outputs)==encode(expected),"standalone control step outputs")
    links = gate_driver._strict(folder,record,original,pins,outputs)
    layouts = layout.verify(folder/"layouts",stack=record["stack"])
    require(links==layouts["libraries"],"diagnostic controls link inputs")
    return dict(outputs,libraries=gate_policy.seal(links))


def _reconstruct(root, registered, context, lane, record, nonce, outputs):
    original,pins = admission.admit(registered,context,lane,record)
    checks = _checks(root/"controls",record,original,pins,outputs)
    proofs = images.verify(root/"images")
    return schedule(registered,context,lane,record,proofs,checks,nonce)


def prepare(root, registered, inventory_dir, lane):
    """Run controls and build on Windows. Retain the independent control step outputs."""
    record = decode((inventory_dir/inv.MEMBER).read_bytes())
    context = inv.actions_context()
    _,pins = admission.authorize(registered,context,lane,record)
    public_process.verify_host(record)
    root.mkdir()
    save(root/inv.MEMBER,encode(record),False)
    with TemporaryDirectory(prefix="w4-strict-") as tmp:
        controls.collect(root/"controls",inventory_dir,strict_dir=Path(tmp)/"strict")
    (root/"images").mkdir()
    commission_observers.build(root/"images",record,pins)
    public_process.verify_host(record)


def seal(root, registered, lane, outputs):
    """Publish the returned file by itself, before starting any diagnostic process."""
    context = inv.actions_context()
    record = decode((root/inv.MEMBER).read_bytes())
    admission.authorize(registered,context,lane,record)
    plan = _reconstruct(root,registered,context,lane,record,secrets.token_hex(32),outputs)
    public_process.verify_host(record)
    file = root/"preflight.json"
    save(file,plan.preflight,False)
    return file


def _observe(root, plan, challenge, *, stage=None, observed=None):
    """One process-identity ledger spans both observers and all seven modes."""
    collecting = stage is not None
    sealed = decode(plan.preflight)
    require(encode(plan.status)==encode(sealed["status"]) and
            encode({k:p.seal for k,p in plan.paths.items()})==encode(sealed["paths"]),
            "changed diagnostic schedules")
    if collecting:
        root.mkdir()
    require(root.is_dir() and not root.is_symlink(),"diagnostic output folder")
    pids,results = {},{}
    if collecting:
        reference,_ = supplement_inputs.load()
        pins = json.loads(controls.PINS.read_bytes())
    for mode in controls.MODES:
        folder = root/mode
        if collecting:
            folder.mkdir()
            images.check_mode(stage,mode,reference,pins)
        require(folder.is_dir() and not folder.is_symlink(),"diagnostic mode folder")
        exes = {k:stage/mode/k/v for k,v in images.FILES.items()} if collecting else {}
        status = numerical_status.observe(plan.catalog,plan.status[mode],challenge,folder/"status",pids,
                                          executable=exes.pop("status",None),
                                          observed=observed.setdefault(mode,{}) if observed is not None else None)
        paths = path_process.observe(plan.paths[mode],folder/"paths",challenge,
                                     executables=exes if collecting else None,pids=pids)
        require({p.name for p in folder.iterdir()}=={"paths","status"},"unexpected mode directory")
        if collecting:
            images.check_mode(stage,mode,reference,pins)
        results[mode] = dict(status=status,paths=paths)
    require({p.name for p in root.iterdir()}==set(controls.MODES),"diagnostic mode set")
    return results


def _finish(root, plan, nonce, archive, metadata, *, stage=None, observed=None):
    replay = stage is None
    seal = root/"preflight.json"
    subject = save(seal,plan.preflight,True)
    challenge = admission.publication(archive,metadata,decode(plan.preflight))
    save(root/"publication.json",encode(metadata),replay)
    outcomes = _observe(root/"responses",plan,challenge,stage=stage,observed=observed)
    save(seal,plan.preflight,True)
    images.check_products(root/"images")
    summary = dict(schema="w4-diagnostic-result-1",preflight=subject,challenge=challenge,nonce=nonce,
                   artifact_id=metadata["id"],modes=outcomes,status="held",qualification_credit=False)
    save(root/"summary.json",encode(summary),replay)
    expected = {inv.MEMBER,"preflight.json","publication.json","controls","images","responses","summary.json"}
    require({p.name for p in root.iterdir()}==expected|({"files.json"} if replay else set()),
            "diagnostic members")
    files = images.members(root)
    files.pop("files.json",None)
    save(root/"files.json",encode(files),replay)
    return summary


def collect(root, registered, lane, archive, metadata, outputs):
    """Consume the prior gate_jobs.published step without its API credentials."""
    context = inv.actions_context()
    record = decode((root/inv.MEMBER).read_bytes())
    original,pins = admission.authorize(registered,context,lane,record)
    public_process.verify_host(record)
    nonce = decode((root/"preflight.json").read_bytes())["nonce"]
    plan = _reconstruct(root,registered,context,lane,record,nonce,outputs)
    with TemporaryDirectory(prefix="w4-observers-") as tmp:
        stage = Path(tmp)/"runtime"
        reference,_ = supplement_inputs.load()
        distribution = images.installed(pins,original["profile"])
        images.stage(root/"images",stage,distribution,reference,pins)
        summary = _finish(root,plan,nonce,archive,metadata,stage=stage)
        images.check_stage(stage,reference,pins)
    public_process.verify_host(record)
    return dict(listing=controls.sha(root/"files.json"),summary=gate_policy.seal(summary),
                preflight=summary["preflight"],challenge=summary["challenge"])


def replay_lane(root, registered, context, lane, publication, metadata, capture, expected, producer, outputs):
    """Linux readback needs separately retrieved preflight and producer ZIPs."""
    gate_archive.extract(capture,root,expected,producer["listing"])
    record = decode((root/inv.MEMBER).read_bytes())
    admission.authorize(registered,context,lane,record)
    nonce = decode((root/"preflight.json").read_bytes())["nonce"]
    plan = _reconstruct(root,registered,context,lane,record,nonce,outputs)
    observed = {}
    summary = _finish(root,plan,nonce,publication,metadata,observed=observed)
    require(encode(producer)==encode(dict(listing=controls.sha(root/"files.json"),
            summary=gate_policy.seal(summary),preflight=summary["preflight"],challenge=summary["challenge"])),
            "changed diagnostic receipt")
    return plan,summary,observed
