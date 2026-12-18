"""Workflow boundary for the bounded W4 diagnostic. No approval or native credit."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory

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


def _registration(context, job, stage, temp):
    linux = stage in ("register","replay")
    expected = ("prepare",) if stage=="register" else ("aggregate",) if linux else inv.LANES
    require(job in expected and os.environ["RUNNER_ENVIRONMENT"]=="github-hosted"
            and os.environ["RUNNER_OS"]==("Linux" if linux else "Windows")
            and os.environ["RUNNER_ARCH"]=="X64","wrong diagnostic job")
    if stage in ("prepare","seal","observe"):
        require(not any(os.environ.get(key) for key in ("GH_TOKEN","GITHUB_TOKEN")),
                "unexpected API credentials in native diagnostic step")
    registered = admission.registration(context)
    admission.check_approval(registered,context)
    facts = dict(experiment="diagnostic",policy_sha256=seal(registered["policy"]),
                 roster_sha256=seal(registered["roster"]))
    if stage=="register":
        root = temp/"w4-registration"
        root.mkdir()
        for key,value in registered.items():
            save(root/(key+".json"),encode(value),False)
        _outputs(facts)
    else:
        require(all(os.environ.get("W4_"+key.upper())==value for key,value in facts.items()),
                "changed external diagnostic registration")
    return registered


def _inputs():
    return {key:_sha(os.environ["W4_"+key.upper()]) for key in CONTROL_KEYS}


def _published(root, temp, context, lane):
    """Credentialed retrieval has its own step and never invokes any observer."""
    upload = _upload(os.environ["W4_PREFLIGHT_ID"],os.environ["W4_PREFLIGHT_DIGEST"])
    meta = gate_jobs.published(context,lane,upload["id"],upload["digest"])
    private = temp/"w4-publication"
    private.mkdir()
    archive = _download(private,"preflight",upload)
    raw = (root/"preflight.json").read_bytes()
    require(inv.digest(raw)==_sha(os.environ["W4_SEALED"]),"changed preflight before download")
    challenge = admission.publication(archive,meta,decode(raw))
    save(private/"metadata.json",encode(meta),False)
    _outputs(dict(published=challenge))


def _observe(root, temp, registered, lane):
    private = temp/"w4-publication"
    archive = private/"preflight.zip"
    meta = decode((private/"metadata.json").read_bytes())
    raw = (root/"preflight.json").read_bytes()
    require(inv.digest(raw)==_sha(os.environ["W4_SEALED"]) and
            admission.publication(archive,meta,decode(raw))==_sha(os.environ["W4_PUBLISHED"]),
            "publication changed before observation")
    receipt = campaign.collect(root,registered,lane,archive,meta,_inputs())
    require(receipt["preflight"]==os.environ["W4_SEALED"]
            and receipt["challenge"]==os.environ["W4_PUBLISHED"],"wrong collection commitment")
    _outputs(receipt)


def _producer(context, registered, lane, entry, folder):
    """Preserve the job result even when there are no successful step outputs."""
    source,repo_id = gate_jobs.diagnostic_job(context,lane)
    entry.update(provider=source["conclusion"],job_id=source["id"])
    require(entry["result"]=="success","job result disagrees with provider")
    outputs = json.loads(os.environ.get(lane.upper()) or "{}")
    require(type(outputs) is dict,"invalid producer outputs")
    before = _upload(outputs.get("preflight_id"),outputs.get("preflight_digest"))
    result = _upload(outputs.get("diagnostic_id"),outputs.get("diagnostic_digest"))
    entry.update(uploads=dict(preflight=before,results=result))
    meta,job = gate_jobs.diagnostic_uploads(context,lane,source,repo_id,before,result)
    entry["identity"] = job
    earlier = {k:_sha(outputs.get("diagnostic_"+k)) for k in CONTROL_KEYS}
    producer = {k:_sha(outputs.get("diagnostic_"+k)) for k in RECEIPT_KEYS}
    require(producer["preflight"]==outputs.get("sealed") and producer["challenge"]==outputs.get("published"),
            "producer changed the independent commitments")
    entry.update(controls=earlier,receipt=producer)
    preflight = _download(folder,"preflight",before)
    archive = _download(folder,"results",result)
    replay = campaign.replay_lane(folder/"checked",registered,context,lane,preflight,meta,
                                  archive,result["digest"],producer,earlier)
    entry["replayed"] = True
    return job,replay


def _ledger(root, data):
    path = root/"ledger.json"
    pending = root/"ledger.tmp"
    pending.write_bytes(encode(data))
    pending.replace(path)


def replay(root, registered, context):
    """Reconstruct each producer independently, including when its peer failed."""
    root.mkdir()
    lanes = {lane:dict(result=os.environ.get(lane.upper()+"_RESULT","missing"),
                       provider="unverified",replayed=False) for lane in inv.LANES}
    ledger = dict(schema="w4-diagnostic-ledger-1",context=context,registration=seal(registered),
                  producers=lanes,status="incomplete",qualification_credit=False)
    _ledger(root,ledger)
    jobs,replays,errors = {},{},[]
    for lane,row in lanes.items():
        try:
            with TemporaryDirectory(prefix="w4-diagnostic-") as scratch:
                job,replayed = _producer(context,registered,lane,row,Path(scratch))
                jobs[lane],replays[lane] = job,replayed
        except Exception as error:
            if isinstance(error,gate_jobs.Unavailable):
                row.update(provider=error.conclusion,job_id=error.job_id)
            row["error"] = type(error).__name__
            error.add_note("diagnostic lane "+lane)
            errors.append(error)
        finally:
            _ledger(root,ledger)
    if errors:
        raise ExceptionGroup("incomplete Windows diagnostic",errors)
    try:
        result = supplement_compare.compare(registered,replays,jobs)
        require(result["status"]=="held" and result["qualification_credit"] is False,
                "diagnostic qualification is prohibited")
    except Exception as error:
        ledger["comparison_error"] = type(error).__name__
        _ledger(root,ledger)
        raise
    ledger.update(status="held",comparison=save(root/"comparison.json",encode(result),False))
    _ledger(root,ledger)
    print("Both diagnostic producers replayed. Gate C remains open.",ledger["comparison"])
    return 3


def main():
    parser = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument("stage",choices=("register","prepare","seal","fetch","observe","replay"))
    stage = parser.parse_args().stage
    context = inv.actions_context()
    job = os.environ["GITHUB_JOB"]
    temp = Path(os.environ["RUNNER_TEMP"]).resolve(strict=True)
    registered = _registration(context,job,stage,temp)
    dest = temp/"w4-diagnostic"
    if stage=="prepare":
        inventory = temp/"w4-diagnostic-inventory"
        inv.collect(inventory)
        campaign.prepare(dest,registered,inventory,job)
    elif stage=="seal":
        path = campaign.seal(dest,registered,job,_inputs())
        _outputs(dict(sealed=controls.sha(path)))
    elif stage=="fetch":
        _published(dest,temp,context,job)
    elif stage=="observe":
        _observe(dest,temp,registered,job)
    elif stage=="replay":
        return replay(temp/"w4-diagnostic-review",registered,context)


if __name__=="__main__":
    raise SystemExit(main())
