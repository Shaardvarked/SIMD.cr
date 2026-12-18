"""Shared hosted transport. Each campaign owns admission, observation and comparison."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import ModuleType
from typing import NamedTuple

sys.path.insert(0,str(Path(__file__).resolve().parent))
import controls
import gate_jobs
from gate_policy import seal
import inventory as inv
from inventory import decode, encode, require
from recovery_plan import save
import supplement_admission as admission
import supplement_campaign as campaign
import supplement_compare

CONTROL_KEYS = ("assignment","direct_plan","controls_listing")
RECEIPT_KEYS = ("listing","summary","preflight","challenge")


class Protocol(NamedTuple):
    name: str
    admission: ModuleType
    campaign: ModuleType
    comparison: ModuleType
    status: str


DIAGNOSTIC = Protocol("diagnostic",admission,campaign,supplement_compare,"held")


def _outputs(values):
    with open(os.environ["GITHUB_OUTPUT"],"a",encoding="utf-8") as stream:
        for key,value in values.items():
            require(re.fullmatch(r"[a-z_0-9]+",key) and re.fullmatch(r"[a-z0-9]+",value),
                    "invalid workflow output")
            print(f"{key}={value}",file=stream)


def _sha(value):
    require(type(value) is str and re.fullmatch("[0-9a-f]{64}",value),"missing or invalid digest")
    return value


def _upload(identifier, value):
    require(type(identifier) is str and re.fullmatch("[1-9][0-9]*",identifier)
            and type(value) is str,"invalid upload")
    return dict(id=identifier,digest=_sha(value.removeprefix("sha256:")))


def _download(folder, name, upload):
    """Only download an authenticated artifact ID. Preserve ZIP bytes on Windows."""
    path = folder/(name+".zip")
    endpoint = "repos/"+inv.REPOSITORY+"/actions/artifacts/"+upload["id"]+"/zip"
    with path.open("xb") as stream:
        subprocess.run(["gh","api","--hostname","github.com",endpoint],
                       stdout=stream,timeout=600,check=True)
    require(controls.sha(path)==upload["digest"],"changed "+name+" archive")
    return path


def _registration(context, job, stage, temp, protocol=DIAGNOSTIC):
    linux = stage in ("register","replay")
    expected = ("prepare",) if stage=="register" else ("aggregate",) if linux else inv.LANES
    require(job in expected and os.environ["RUNNER_ENVIRONMENT"]=="github-hosted"
            and os.environ["RUNNER_OS"]==("Linux" if linux else "Windows")
            and os.environ["RUNNER_ARCH"]=="X64","wrong "+protocol.name+" job")
    if stage in ("prepare","seal","observe"):
        require(not any(os.environ.get(key) for key in ("GH_TOKEN","GITHUB_TOKEN")),
                "unexpected API credentials in native step")
    registered = protocol.admission.registration(context)
    protocol.admission.check_approval(registered,context)
    facts = dict(experiment=protocol.name,policy_sha256=seal(registered["policy"]),
                 roster_sha256=seal(registered["roster"]))
    if stage=="register":
        root = temp/"w4-registration"
        root.mkdir()
        for key,value in registered.items():
            save(root/(key+".json"),encode(value),False)
        _outputs(facts)
    else:
        require(all(os.environ.get("W4_"+key.upper())==value for key,value in facts.items()),
                "changed external campaign registration")
    return registered


def _inputs():
    return {key:_sha(os.environ["W4_"+key.upper()]) for key in CONTROL_KEYS}


def _published(root, temp, context, lane, protocol=DIAGNOSTIC):
    """Credentialed retrieval has its own step and never invokes any observer."""
    upload = _upload(os.environ["W4_PREFLIGHT_ID"],os.environ["W4_PREFLIGHT_DIGEST"])
    meta = gate_jobs.published(context,lane,upload["id"],upload["digest"])
    private = temp/"w4-publication"
    private.mkdir()
    archive = _download(private,"preflight",upload)
    raw = (root/"preflight.json").read_bytes()
    require(inv.digest(raw)==_sha(os.environ["W4_SEALED"]),"changed preflight before download")
    challenge = protocol.admission.publication(archive,meta,decode(raw))
    save(private/"metadata.json",encode(meta),False)
    _outputs(dict(published=challenge))


def _observe(root, temp, registered, lane, protocol=DIAGNOSTIC):
    private = temp/"w4-publication"
    archive = private/"preflight.zip"
    meta = decode((private/"metadata.json").read_bytes())
    raw = (root/"preflight.json").read_bytes()
    require(inv.digest(raw)==_sha(os.environ["W4_SEALED"]) and
            protocol.admission.publication(archive,meta,decode(raw))==_sha(os.environ["W4_PUBLISHED"]),
            "publication changed before observation")
    receipt = protocol.campaign.collect(root,registered,lane,archive,meta,_inputs())
    require(receipt["preflight"]==os.environ["W4_SEALED"]
            and receipt["challenge"]==os.environ["W4_PUBLISHED"],"wrong collection commitment")
    _outputs(receipt)


def _producer(context, registered, lane, entry, folder, protocol=DIAGNOSTIC):
    """Preserve the job result even when there are no successful step outputs."""
    name = protocol.name
    entry["stage"] = "producer identity"
    source,repo_id = gate_jobs.diagnostic_job(context,lane,name)
    entry.update(provider=source["conclusion"],job_id=source["id"])
    require(entry["result"]=="success","job result disagrees with provider")
    entry["stage"] = "upload identity"
    outputs = json.loads(os.environ.get(lane.upper()) or "{}")
    require(type(outputs) is dict,"invalid producer outputs")
    if name=="entry":
        valid = {"entry_"+key for key in CONTROL_KEYS+RECEIPT_KEYS}
        valid.update(("entry_id","entry_digest","preflight_id","preflight_digest","sealed","published"))
        require(all(k in valid or v in (None,"") for k,v in outputs.items()),"mixed producer outputs")
    before = _upload(outputs.get("preflight_id"),outputs.get("preflight_digest"))
    result = _upload(outputs.get(name+"_id"),outputs.get(name+"_digest"))
    entry.update(uploads=dict(preflight=before,results=result))
    meta,job = gate_jobs.diagnostic_uploads(context,lane,source,repo_id,before,result,name)
    entry["identity"] = job
    entry["stage"] = "pre-observation commitments"
    earlier = {k:_sha(outputs.get(name+"_"+k)) for k in CONTROL_KEYS}
    producer = {k:_sha(outputs.get(name+"_"+k)) for k in RECEIPT_KEYS}
    require(producer["preflight"]==outputs.get("sealed") and producer["challenge"]==outputs.get("published"),
            "producer changed the independent commitments")
    entry.update(controls=earlier,receipt=producer)
    entry["stage"] = "archive download"
    preflight = _download(folder,"preflight",before)
    archive = _download(folder,"results",result)
    entry["stage"] = "archive replay"
    replay = protocol.campaign.replay_lane(folder/"checked",registered,context,lane,preflight,meta,
                                           archive,result["digest"],producer,earlier)
    del entry["stage"]
    entry["replayed"] = True
    return job,replay


def _ledger(root, data):
    path = root/"ledger.json"
    pending = root/"ledger.tmp"
    pending.write_bytes(encode(data))
    pending.replace(path)


def _pending(protocol, context):
    lanes = {lane:dict(result=os.environ.get(lane.upper()+"_RESULT","missing"),
                       provider="unverified",replayed=False) for lane in inv.LANES}
    return dict(schema=f"w4-{protocol.name}-ledger-1",context=context,registration=None,
                producers=lanes,status="incomplete",qualification_credit=False)


def replay(root, registered, context, protocol=DIAGNOSTIC):
    """Reconstruct each producer independently, including when its peer failed."""
    root.mkdir()
    name = protocol.name
    ledger = _pending(protocol,context)
    ledger["registration"] = seal(registered)
    lanes = ledger["producers"]
    _ledger(root,ledger)
    jobs,replays,errors = {},{},[]
    for lane,row in lanes.items():
        try:
            with TemporaryDirectory(prefix=f"w4-{name}-") as scratch:
                job,replayed = _producer(context,registered,lane,row,Path(scratch),protocol)
                jobs[lane],replays[lane] = job,replayed
        except Exception as error:
            if isinstance(error,gate_jobs.Unavailable):
                row.update(provider=error.conclusion,job_id=error.job_id)
            row["error"] = type(error).__name__
            phase = row.setdefault("stage","replay workspace")
            error.add_note(f"{name} lane {lane} during {phase}")
            errors.append(error)
        finally:
            _ledger(root,ledger)
    if errors:
        raise ExceptionGroup("incomplete Windows "+name,errors)
    try:
        if name=="entry":
            # still replay a valid peer even if the readers or another producer failed
            require(os.environ.get("W4_READERS")=="success","Linux reader prerequisite failed")
            for key in ("job_id","runner_id"):
                require(len({j[key] for j in jobs.values()})==len(inv.LANES),"reused "+key)
            uploads = {j[k] for j in jobs.values() for k in ("artifact_id","result_id")}
            require(len(uploads)==2*len(inv.LANES),"reused producer upload")
        result = protocol.comparison.compare(registered,replays,jobs)
        require(result["status"]==protocol.status and result["qualification_credit"] is False,
                "automatic qualification is prohibited")
    except Exception as error:
        ledger["comparison_error"] = type(error).__name__
        _ledger(root,ledger)
        raise
    ledger.update(status=protocol.status,comparison=save(root/"comparison.json",encode(result),False))
    _ledger(root,ledger)
    print(f"Both {name} producers replayed. Gate C remains open.",ledger["comparison"])
    return 3 if protocol.status=="held" else 0


def main(protocol=DIAGNOSTIC):
    parser = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument("stage",choices=("register","prepare","seal","fetch","observe","replay"))
    stage = parser.parse_args().stage
    temp = Path(os.environ["RUNNER_TEMP"]).resolve(strict=True)
    review = temp/f"w4-{protocol.name}-review"
    context = None
    try:
        context = inv.actions_context()
        job = os.environ["GITHUB_JOB"]
        registered = _registration(context,job,stage,temp,protocol)
    except Exception as error:
        if stage=="replay":
            # Preserve reported outcomes even when no registration can be trusted.
            review.mkdir()
            _ledger(review,dict(_pending(protocol,context),registration_error=type(error).__name__))
        raise
    dest = temp/f"w4-{protocol.name}"
    if stage=="prepare":
        inventory = temp/f"w4-{protocol.name}-inventory"
        inv.collect(inventory)
        protocol.campaign.prepare(dest,registered,inventory,job)
    elif stage=="seal":
        path = protocol.campaign.seal(dest,registered,job,_inputs())
        _outputs(dict(sealed=controls.sha(path)))
    elif stage=="fetch":
        _published(dest,temp,context,job,protocol)
    elif stage=="observe":
        _observe(dest,temp,registered,job,protocol)
    elif stage=="replay":
        return replay(review,registered,context,protocol)


if __name__=="__main__":
    raise SystemExit(main())
