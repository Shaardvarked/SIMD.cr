"""Bind a reviewed prerequisite or H1 baseline to two hosted Windows jobs.

The push commit only carries the precomputed policy digest for its sole parent.
The tree cannot change. The actual producer policy also binds the push SHA.
The baseline requires its own marker and exact image approvals. No replacement attempts.
"""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parent))
import controls
import gate_archive
import gate_policy
import inventory as inv
from inventory import encode, require
import pair_numeric_fixture
from pair_sources import PAIRS
import pair_static_fixture

PROFILE = "20261213.340.1"
EXPERIMENTS = (*PAIRS, "baseline")


def candidate(checkout, experiment):
    require(experiment in EXPERIMENTS and checkout["event"] == "push", "expected a campaign push")
    pins = json.loads(controls.PINS.read_bytes())
    profile = pins["profiles"][PROFILE]
    approval = dict(controls_review=profile["native_controls_review"])
    if experiment == "baseline":
        images = profile.get("baseline_images", {})
        require(images.keys() == set(gate_policy.BASELINE_IMAGES), "missing H1 review")
        approval.update(images)
    return gate_policy.create(checkout, experiment, PROFILE, approval, pins)


def approved(checkout, message, parents, tree):
    marker = re.fullmatch(r"(?:\[w4-pair\] (h0-p|p-g)|\[w4-baseline\]) ([0-9a-f]{64})", message)
    require(marker and re.fullmatch("[0-9a-f]{40}", parents) and tree == checkout["tree"],
            "expected one empty campaign approval commit")
    experiment, expected = marker.groups()
    if experiment is None:
        experiment = "baseline"
    original = candidate(dict(checkout, head=parents), experiment)
    require(gate_policy.seal(original) == expected, "unapproved campaign policy or parent")
    return candidate(checkout, experiment)


def policy_at_head(checkout):
    return approved(checkout, inv.git("log", "-1", "--format=%B"),
                    inv.git("log", "-1", "--format=%P"), inv.git("rev-parse", "HEAD^1^{tree}"))


def registration(context):
    checkout = context.copy()
    attempt = checkout.pop("attempt")
    checkout.pop("run")
    require(attempt == 1, "cannot replace an earlier campaign attempt")
    policy = policy_at_head(checkout)
    return policy, gate_policy.register(policy, context)


def save(root, name, value):
    with (root/(name+".json")).open("xb") as out:
        out.write(encode(value))
    return gate_policy.seal(value)


def register(root, stage):
    job = os.environ["GITHUB_JOB"]
    allowed = {"prepare":("prepare",), "worker":inv.LANES, "replay":("aggregate",)}
    require(job in allowed[stage], "wrong pair campaign job")
    policy, roster = registration(inv.actions_context())
    root.mkdir()
    facts = dict(experiment=policy["experiment"], policy_sha256=save(root,"policy",policy),
                 roster_sha256=save(root,"roster",roster))
    if stage == "prepare":
        with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as stream:
            for key, value in facts.items():
                print(f"{key}={value}", file=stream)
        print("Registered both Windows allocations", facts, flush=True)
    else:
        require(all(os.environ["W4_"+key.upper()] == value for key,value in facts.items()),
                "policy, experiment or roster differs from preparation job")
    return policy, roster


def replay(root, policy, roster):
    # Keep partial output bindings even if a job later failed or upload was cancelled.
    outputs = {lane:json.loads(os.environ[lane.upper()]) for lane in inv.LANES}
    save(root, "outputs", outputs)
    ledger = gate_archive.admissions(policy, roster, outputs)
    print("Admission ledger", save(root, "ledger", ledger), flush=True)
    with TemporaryDirectory(prefix="w4-receipts-") as temp:
        receipts = Path(temp)
        for lane, row in ledger["producers"].items():
            print(lane, row["conclusion"], row.get("job_id"), row.get("error", ""), flush=True)
            if row["conclusion"] != "success":
                continue
            endpoint = "repos/"+inv.REPOSITORY+"/actions/artifacts/"+row["artifact"]+"/zip"
            # A transport error must not suppress replay of the other lane, nor
            # present a partial download as a complete receipt.
            try:
                with TemporaryDirectory(dir=temp) as staging:
                    folder = Path(staging)/lane
                    folder.mkdir()
                    with (folder/"job.zip").open("xb") as target:
                        subprocess.run(["gh","api","--hostname","github.com",endpoint],
                                       stdout=target, check=True, timeout=600)
                    folder.rename(receipts/lane)
            except (subprocess.SubprocessError, OSError) as error:
                save(root, lane+"-download-error", dict(kind=type(error).__name__, artifact=row["artifact"]))
                print(lane, "download failed", type(error).__name__, flush=True)
        if policy["experiment"] == "baseline":
            import baseline_inputs
            import baseline_static_fixture
            inputs = baseline_static_fixture.PATH, baseline_inputs.PATH, None
        else:
            inputs = None, pair_numeric_fixture.PATH, pair_static_fixture.PATH
        result = gate_archive.aggregate(root/"comparison", receipts, ledger, *inputs,
                                        policy=policy, roster=roster)
    if policy["experiment"] == "baseline":
        require(result["status"] == "held" and result["holds"] and not result["complete"]
                and result["qualification_credit"] is False, "baseline requires independent witnesses")
        print("Baseline comparison", gate_policy.seal(result), "held", result["checked"],
              {k:len(result[k]) for k in ("pending_witness", "unobservable", "held_host_cap", "diagnostic_only", "pending_exclusions")},
              "diagnostics only, Gate C open")
        return 3
    print("Pair comparison", gate_policy.seal(result), result["status"], result["holds"],
          "diagnostics only, Gate C open")
    require(result["status"] == "measured" and result["qualification_credit"] is False,
            "pair comparison incomplete")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument("stage", choices=("candidate","check","prepare","worker","replay"))
    parser.add_argument("out", type=Path)
    parser.add_argument("--experiment", choices=EXPERIMENTS)
    args = parser.parse_args()
    require((args.stage == "candidate") == bool(args.experiment), "only candidate takes an experiment")
    if args.stage in ("candidate","check"):
        checkout = inv.checkout(inv.git("rev-parse","HEAD"), "push")
        value = candidate(checkout,args.experiment) if args.experiment else policy_at_head(checkout)
        with args.out.open("xb") as stream:
            stream.write(encode(value))
        print(gate_policy.seal(value))
        return
    policy, roster = register(args.out, args.stage)
    if args.stage == "replay":
        return replay(args.out, policy, roster)


if __name__ == "__main__":
    raise SystemExit(main())
