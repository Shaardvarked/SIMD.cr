"""Read producer metadata independently of its ZIP and job-supplied VM labels.

Linux replay supplies the reviewed inventory.context() and the trusted outputs
of the named workflow job. The artifact API identifies the run, not the job.
The workflow must bind each artifact ID and archive digest to its producer.
"""
from datetime import datetime, timedelta
import json
import re
import subprocess

import inventory as inv
from inventory import digest, encode, require
from pair_sources import PAIRS


def _get(path, *, pages=False):
    cmd = ["gh","api","--hostname","github.com","--method","GET"]
    if pages:
        cmd.extend(["--paginate","--slurp"])
    cmd.append(f"repos/{inv.REPOSITORY}/actions/{path}")
    try:
        response = subprocess.run(cmd, check=True, capture_output=True, timeout=60)
        result = json.loads(response.stdout)
    except (OSError, subprocess.SubprocessError, ValueError) as error:
        raise ValueError("could not read GitHub Actions metadata for "+path) from error
    require(type(result) is (list if pages else dict), "unexpected Actions response")
    return result


def _positive(n):
    return type(n) is int and n > 0


def _attempt(ctx):
    require(ctx.get("repository")==inv.REPOSITORY and ctx.get("branch")==inv.BRANCH
            and _positive(ctx.get("run")) and _positive(ctx.get("attempt"))
            and ctx.get("event") in ("push","workflow_dispatch")
            and type(ctx.get("head")) is str and re.fullmatch("[0-9a-f]{40}",ctx["head"]),
            "wrong producer context")
    path = f"runs/{ctx['run']}/attempts/{ctx['attempt']}"
    run = _get(path)
    # GitHub can append a ref to the workflow path in the attempt response.
    valid = (inv.WORKFLOW, inv.WORKFLOW+"@"+inv.BRANCH, inv.WORKFLOW+"@refs/heads/"+inv.BRANCH)
    require(_positive(run.get("id")) and run["id"]==ctx["run"]
            and _positive(run.get("run_attempt")) and run["run_attempt"]==ctx["attempt"]
            and run.get("head_sha")==ctx["head"] and run.get("head_branch")==inv.BRANCH
            and run.get("event")==ctx["event"] and run.get("path") in valid,
            "wrong workflow run or attempt")
    for field in ("repository","head_repository"):
        repo = run.get(field)
        require(type(repo) is dict and repo.get("full_name")==inv.REPOSITORY
                and _positive(repo.get("id")), "wrong run repository")
    repo_id = run["repository"]["id"]
    require(run["head_repository"]["id"]==repo_id, "wrong head repository")
    return path,repo_id


def _find(ctx, lane, experiment):
    require(lane in inv.LANES and experiment in ("build","baseline","diagnostic","entry",*PAIRS), "unknown producer")
    path,repo_id = _attempt(ctx)
    pages = _get(path+"/jobs?per_page=100", pages=True)
    jobs = {}
    target = f"W4 {experiment} {lane}"
    matches = []
    for page in pages:
        require(type(page) is dict and type(page.get("jobs")) is list
                and type(page.get("total_count")) is int, "invalid jobs page")
        for job in page["jobs"]:
            require(type(job) is dict and _positive(job.get("id")) and job["id"] not in jobs
                    and type(job.get("name")) is str, "invalid or repeated job")
            jobs[job["id"]] = job
            if job["name"]==target:
                matches.append(job)
    require(pages and all(p["total_count"]==len(jobs) for p in pages), "incomplete jobs list")
    require(len(matches)<=1, "ambiguous producer job")
    if not matches:
        return None,repo_id
    job, = matches
    # The attempt-specific endpoint also covers older job records without run_attempt.
    attempt = job.get("run_attempt",ctx["attempt"])
    require(_positive(job.get("run_id")) and job["run_id"]==ctx["run"]
            and _positive(attempt) and attempt==ctx["attempt"]
            and job.get("head_sha")==ctx["head"] and job.get("head_branch",inv.BRANCH)==inv.BRANCH,
            "wrong job run or revision")
    if job.get("conclusion")=="success":
        runner = job.get("runner_id")
        require(job.get("status")=="completed" and job.get("labels")==[inv.header(ctx,lane)["runner"]]
                and _positive(runner) and type(job.get("runner_name")) is str
                and job["runner_name"].strip(), "missing Windows runner identity")
        require(sum(j.get("runner_id")==runner for j in jobs.values())==1, "reused runner")
    return job,repo_id


def outcome(ctx, lane, experiment, outputs):
    """Failed jobs can have no upload, summary or inventory at all."""
    require(experiment not in ("diagnostic","entry"),"campaign requires both artifact receipts")
    job,repo_id = _find(ctx,lane,experiment)
    if job is None:
        return dict(conclusion="missing")
    require(job.get("status")=="completed" and job.get("conclusion"), "job still running")
    if job["conclusion"]!="success":
        return dict(conclusion=job["conclusion"], job_id=str(job["id"]))
    return _artifact(ctx,lane,experiment,outputs["artifact"],outputs["digest"].removeprefix("sha256:"),
                     job,repo_id)


def _artifact_info(ctx,lane,experiment,artifact,archive,repo_id):
    require(type(artifact) is str and re.fullmatch("[1-9][0-9]*",artifact)
            and type(archive) is str and re.fullmatch("[0-9a-f]{64}",archive), "artifact identity")
    info = _get("artifacts/"+artifact)
    run = info.get("workflow_run")
    require(_positive(info.get("id")) and str(info["id"])==artifact
            and info.get("name")==f"w4-{experiment}-{lane}-{ctx['attempt']}"
            and info.get("expired") is False and info.get("digest")=="sha256:"+archive
            and type(run) is dict and _positive(run.get("id")) and run["id"]==ctx["run"]
            and run.get("head_sha")==ctx["head"] and run.get("head_branch")==inv.BRANCH
            and all(_positive(run.get(k)) and run[k]==repo_id for k in ("repository_id","head_repository_id")),
            "artifact metadata mismatch")
    return info


def _artifact(ctx,lane,experiment,artifact,archive,job,repo_id):
    _artifact_info(ctx,lane,experiment,artifact,archive,repo_id)
    # The hosted-job policy supplies VM isolation. runner_id is an independent
    # allocation discriminator, not hardware attestation or a producer nonce.
    vm = digest(encode(["github.com","runner",job["runner_id"]]))
    return dict(job_id=str(job["id"]), vm=vm, conclusion=job["conclusion"])


def _provider_time(record,key):
    value = record.get(key)
    utc = r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}(?:\.[0-9]{1,6})?Z"
    require(type(value) is str and re.fullmatch(utc,value),
            "invalid provider timestamp "+key)
    return datetime.fromisoformat(value)


def _publication(ctx,lane,artifact,archive,repo_id):
    info = _artifact_info(ctx,lane,"preflight",artifact,archive,repo_id)
    receipt = dict(id=info["id"],run=ctx["run"],attempt=ctx["attempt"],job=lane,name=info["name"],
                   head=ctx["head"],repository=ctx["repository"],sha256=archive)
    return receipt,_provider_time(info,"created_at")


def published(ctx,lane,artifact,archive):
    """Authenticate the separate preflight upload before launch."""
    require(lane in inv.LANES,"unknown preflight lane")
    _,repo_id = _attempt(ctx)
    receipt,_ = _publication(ctx,lane,artifact,archive,repo_id)
    return receipt


_OBSERVE = "Run {} observers"
_PHASES = ("Run {} controls and build", "Seal {} preflight", "Publish {} preflight",
           "Retrieve {} preflight", _OBSERVE, "Publish {} results")
DIAGNOSTIC_STEPS = tuple(label.format("diagnostic") for label in _PHASES)
ENTRY_STEPS = tuple(label.format("entry") for label in _PHASES)


class Unavailable(ValueError):
    """A producer without a successful completion may have no outputs at all."""
    def __init__(self, job):
        self.conclusion = "missing" if job is None else job.get("conclusion") or "incomplete"
        self.job_id = None if job is None else job["id"]
        super().__init__("producer "+self.conclusion)


def diagnostic_job(ctx,lane,experiment="diagnostic"):
    """Read the outcome before interpreting potentially missing step outputs."""
    require(experiment in ("diagnostic","entry"),"wrong publication protocol")
    if experiment=="entry":
        require(ctx["event"]=="push" and ctx["attempt"]==1,"wrong entry attempt")
    job,repo_id = _find(ctx,lane,experiment)
    if job is None or job.get("conclusion")!="success":
        raise Unavailable(job)
    return job,repo_id


def diagnostic_uploads(ctx,lane,job,repo_id,preflight,results,experiment="diagnostic"):
    """Bind both immutable uploads to this producer's ordered steps."""
    require(experiment in ("diagnostic","entry"),"wrong publication protocol")
    names = ENTRY_STEPS if experiment=="entry" else DIAGNOSTIC_STEPS
    steps = job.get("steps",[])
    phases = {}
    for name in names:
        matching = [s for s in steps if s.get("name")==name]
        require(len(matching)==1 and matching[0].get("conclusion")=="success"
                and _positive(matching[0].get("number")),"missing or unsuccessful step "+name)
        phases[name] = matching[0]
    order = [step["number"] for step in phases.values()]
    require(order==sorted(set(order)),"campaign publication order")
    observer = phases[_OBSERVE.format(experiment)]
    started = _provider_time(observer,"started_at")
    finished = _provider_time(observer,"completed_at")
    receipt,before = _publication(ctx,lane,preflight["id"],preflight["digest"],repo_id)
    require(preflight["id"]!=results["id"],"reused campaign upload")
    result = _artifact_info(ctx,lane,experiment,results["id"],results["digest"],repo_id)
    after = _provider_time(result,"created_at")
    # GitHub reports the step and artifact clocks separately. Tolerate one
    # second only at upload boundaries. Entry must still bracket observation.
    tick = timedelta(seconds=1)
    if experiment=="entry":
        boundaries = [_provider_time(step,key) for step in phases.values()
                      for key in ("started_at","completed_at")]
        require(boundaries==sorted(boundaries),"entry step chronology")
        require(before<=started and finished<=after,"entry publication chronology")
        for artifact,step in ((before,"Publish entry preflight"),(after,"Publish entry results")):
            upload = phases[step]
            require(_provider_time(upload,"started_at")-tick<=artifact<=_provider_time(upload,"completed_at")+tick,
                    "entry artifact outside upload step")
    else:
        require(started<=finished and before<=after and before-started<=tick and finished-after<=tick,
                "campaign publication chronology")
    identity = dict(job_id=job["id"],runner_id=job["runner_id"],job=lane,context=ctx,
                    artifact_id=receipt["id"],conclusion=job["conclusion"])
    if experiment=="entry":
        identity["result_id"] = result["id"]
    return receipt,identity
