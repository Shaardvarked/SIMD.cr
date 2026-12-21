"""Pre-register a cost-only run of an independently commissioned paired observer."""

from pathlib import Path
import re

import controls
import entry_admission
from gate_policy import seal
import inventory as inv
from inventory import decode, encode, require
import pilot_sources
import pilot_timing as timing
import prerequisites
import timing_calibration
import timing_sources as sources
from supplement_admission import publication as publication
import supplement_build

REFERENCE = Path(__file__).with_name("timing_products.json")
CORRECTNESS = "223a429957f64a741ef107761082f94bb942925768d7db453615b025210c4625"


def products():
    ref = decode(REFERENCE.read_bytes().replace(b"\r\n", b"\n"))
    images = ref["images"]
    require(
        ref.keys() == {"build", "run", "review", "images"}
        and re.fullmatch("[a-f0-9]{40}", ref["build"])
        and type(ref["run"]) is int
        and ref["run"] > 0
        and timing.sha(ref["review"]),
        "timing commissioning receipt",
    )
    sources.verify(images)
    return ref


def contract(pins):
    require(pilot_sources.verify() == pilot_sources.SIDES, "timing source pair")
    sources.original()
    # Bind every tracked file except the approvals file. The policy covers that
    # file independently and binds the complete checkout again after approval.
    paths = inv.git("ls-tree", "-r", "HEAD").splitlines()
    manifest = controls.PINS.relative_to(inv.ROOT).as_posix()
    code = [line for line in paths if line.split("\t", 1)[1] != manifest]
    require(len(code) + 1 == len(paths), "missing approval file")
    return dict(
        schema="w4-calibration-contract-2",
        calibration=timing_calibration.protocol(),
        profile=timing.PROFILE,
        stack=seal(pins["profiles"][timing.PROFILE]["stack"]),
        trees=sources.TREES,
        historical=dict(head=sources.COMMIT, fixture=sources.FIXTURE, products=sources.PRODUCTS),
        fixture=pilot_sources.SHA,
        exceptions=pilot_sources.REVIEW,
        correctness=CORRECTNESS,
        commission=products(),
        runtime=supplement_build.runtime("marked", pins),
        code=seal(code),
        features=list(prerequisites.COMMON),
        pairs=timing.PAIRS,
        lanes=list(inv.LANES),
        qualification_credit=False,
    )


def registration(context):
    return entry_admission.register(context, contract)


def marker(policy, message, parent, tree):
    prior = dict(policy, checkout=dict(policy["checkout"], head=parent))
    require(
        re.fullmatch("[0-9a-f]{40}", parent)
        and tree == policy["checkout"]["tree"]
        and message == "[w4-time] " + seal(prior),
        "timing requires an unchanged parent and its policy digest",
    )


def check_approval(registered, context):
    require(
        encode(registered) == encode(registration(context)),
        "changed timing registration",
    )
    policy = registered["policy"]
    profile = entry_admission.manifest()["profiles"][timing.PROFILE]
    require(
        profile.get("timing_approval") == seal(policy["contract"]), "no timing approval"
    )
    require(
        inv.checkout(context["head"], context["event"]) == policy["checkout"],
        "timing checkout",
    )
    marker(
        policy,
        inv.git("log", "-1", "--format=%B"),
        inv.git("log", "-1", "--format=%P"),
        inv.git("rev-parse", "HEAD^1^{tree}"),
    )


def capacity(registered, context, lane, record):
    """Only missing CPU features on an otherwise valid VM can justify replacing it."""
    policy = registered["policy"]
    original = controls.admit(record, context, lane, entry_admission.manifest())
    require(
        original["manifest"] == policy["manifest"]
        and original["profile"] == timing.PROFILE
        and original["stack"] == policy["contract"]["stack"],
        "timing host drift",
    )
    missing = sorted(set(prerequisites.COMMON) - set(record["cpu"]["features"]))
    if missing:
        return dict(
            schema="w4-cost-capacity-1",
            registration=seal(registered),
            job=lane,
            inventory=seal(record),
            missing=missing,
            observations=0,
        )
    return None
