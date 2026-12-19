"""Separate prospective approval for paired correctness. No timing or automatic credit."""

import re

import entry_admission
import gate_policy
import inventory as inv
from inventory import encode, require
import pilot_products
import pilot_sources
import pilot_static
from supplement_admission import publication as publication

PREFLIGHT = "w4-pilot-preflight-1"
RESULT = "w4-pilot-result-1"
SIDES = pilot_sources.SIDES
WRONG = {
    "fp16_from_f32_avx512": 71,
    "fp16_to_f32_avx512": 31,
    "fp16_to_f32_f16c_128": 25,
    "fp16_dot_f32_avx2_f16c_fma": 4,
}


def contract(pins):
    prior = entry_admission.contract(pins)
    references = {side: pilot_products.reference(side) for side in SIDES}
    require(
        all(
            ref["profile"] == prior["profile"]
            and ref["stack"] == prior["stack"]
            and ref["source"] == SIDES[side]
            and ref["side"] == side
            for side, ref in references.items()
        ),
        "inconsistent pilot products",
    )
    require(references["H1"]["build_products"] == prior["products"], "different H1 products")
    require(
        inv.digest(pilot_static.PATH.read_bytes()) == pilot_static.SHA256,
        "pilot static projection",
    )
    require(pilot_sources.verify() == SIDES, "different source pair")
    return dict(
        prior,
        schema="w4-pilot-contract-1",
        preflight=PREFLIGHT,
        result=RESULT,
        trees=SIDES,
        fixture=pilot_sources.SHA,
        exceptions=pilot_sources.REVIEW,
        static=pilot_static.SHA256,
        products={k: gate_policy.seal(v) for k, v in references.items()},
        expected_wrong=WRONG,
        paired_on_each_vm=True,
        timing=False,
    )


def registration(context):
    return entry_admission.register(context, contract)


def admit(registered, context, lane, record):
    require(
        encode(registered) == encode(registration(context)),
        "changed pilot registration",
    )
    return entry_admission.admit_host(registered["policy"], context, lane, record)


def marker(policy, message, parent, tree):
    previous = dict(policy, checkout=dict(policy["checkout"], head=parent))
    require(
        re.fullmatch("[0-9a-f]{40}", parent)
        and tree == policy["checkout"]["tree"]
        and message == "[w4-pilot] " + gate_policy.seal(previous),
        "unapproved pilot push",
    )


def check_approval(registered, context):
    require(
        encode(registered) == encode(registration(context)),
        "changed pilot registration",
    )
    policy = registered["policy"]
    profile = entry_admission.manifest()["profiles"][policy["contract"]["profile"]]
    require(
        profile.get("pilot_approval") == gate_policy.seal(policy["contract"]),
        "no paired execution approval",
    )
    require(
        encode(inv.checkout(context["head"], context["event"])) == encode(policy["checkout"]),
        "pilot checkout",
    )
    marker(
        policy,
        inv.git("log", "-1", "--format=%B"),
        inv.git("log", "-1", "--format=%P"),
        inv.git("rev-parse", "HEAD^1^{tree}"),
    )


def authorize(registered, context, lane, record):
    check_approval(registered, context)
    return entry_admission.admit_host(registered["policy"], context, lane, record)
