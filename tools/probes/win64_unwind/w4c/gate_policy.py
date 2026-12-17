"""Reviewed campaign policy, append-only run roster and pre-observation assignment.

Only the first two inputs cross the external approval boundary. A ticket is a
deterministic binding of those inputs to a fresh inventory, never an approval.
"""
import json
import re

import controls
import gate_coverage
import inventory as inv
import pair_sources
import prerequisites
from inventory import LANES, digest, encode, require

BASELINE_IMAGES = ("helpers", "public_images", "value_images")


def seal(value):
    return digest(encode(value))


def _sha(value):
    return type(value) is str and re.fullmatch("[0-9a-f]{64}",value)


def create(checkout, experiment, profile, approval, pins):
    """Construct an exact policy from reviewed inputs before a runner exists."""
    require(experiment in ("baseline", *pair_sources.PAIRS), "unsupported W4 experiment")
    require(type(approval) is dict and all(_sha(v) for v in approval.values()),
            "missing independent layout or controls review")
    fields = {"controls_review"}
    if experiment == "baseline":
        fields.update(BASELINE_IMAGES)
    require(approval.keys() == fields and profile in pins["profiles"], "invalid policy approvals or profile")
    stack = pins["profiles"][profile]
    require(stack.get("native_controls_review") == approval["controls_review"],
            "unapproved controls decision for this stack")
    if experiment == "baseline":
        require(stack.get("baseline_images") == {key:approval[key] for key in BASELINE_IMAGES},
                "unapproved baseline images for this stack")
    if experiment in pair_sources.PAIRS:
        observers = stack.get("prerequisite_observers",{})
        text = stack.get("prerequisite_text",{})
        missing = [f"{experiment}/{mode}/{side}" for mode in controls.MODES
                   for side in pair_sources.PAIRS[experiment]
                   if not all(_sha(table.get(f"{experiment}/{mode}/{side}")) for table in (observers,text))]
        require(not missing, "missing reviewed paired observer fingerprints "+str(missing))
    return dict(schema="w4-policy-1", checkout=checkout, experiment=experiment, profile=profile,
                manifest=seal(pins), obligations=prerequisites.OBLIGATIONS, approval=approval,
                lanes=list(LANES), supplements="uncovered-hardware-only")


def check(policy):
    source = policy["checkout"]
    checkout = inv.checkout(source["head"],source["event"])
    pins = json.loads(controls.PINS.read_bytes())
    expected = create(checkout,policy["experiment"],policy["profile"],policy["approval"],pins)
    require(encode(policy)==encode(expected), "changed campaign policy or checkout")
    return pins


def register(policy, context, *, prior=None, supplement=None):
    """Register the initial pair or append one seat before starting its Windows job."""
    require(encode(context)==encode(dict(policy["checkout"],run=context["run"],attempt=context["attempt"])),
            "wrong campaign checkout")
    identity = dict(run=context["run"],attempt=context["attempt"])
    if prior is None:
        require(supplement is None, "supplement requires prior roster")
        slots = {name:dict(identity,job=name) for name in LANES}
    else:
        validate_roster(policy,prior)
        require(supplement in LANES, "missing supplemental lane")
        slots = prior["slots"].copy()
        slots["supplement-"+str(len(slots)-len(LANES)+1)] = dict(identity,job=supplement)
    roster = dict(schema="w4-roster-1",policy=seal(policy),slots=slots)
    validate_roster(policy,roster)
    return roster


def validate_roster(policy, roster):
    require(type(roster) is dict and roster.keys()=={"schema","policy","slots"}
            and roster["schema"]=="w4-roster-1" and roster["policy"]==seal(policy)
            and type(roster["slots"]) is dict and set(LANES)<=roster["slots"].keys(),
            "missing or changed roster")
    slots = roster["slots"]
    seen = set()
    for n, name in enumerate(sorted(slots,key=gate_coverage.order)):
        seat = slots[name]
        require(gate_coverage.order(name)==n and type(seat) is dict and seat.keys()=={"run","attempt","job"}
                and all(type(seat[k]) is int and seat[k]>0 for k in ("run","attempt"))
                and seat["job"] in LANES and (name not in LANES or seat["job"]==name),
                "bad roster slot")
        if name in LANES:
            require(seat==dict(slots[LANES[0]],job=name), "mixed initial attempts")
        key = (seat["run"],seat["attempt"],seat["job"])
        require(key not in seen,"duplicate roster producer")
        seen.add(key)


def context(policy, seat):
    return dict(policy["checkout"],run=seat["run"],attempt=seat["attempt"])


def bind(policy, roster, record, lane, experiment, ctx, *, slot=None):
    """Use the actual producer context on Windows and the trusted roster on replay."""
    pins = check(policy)
    validate_roster(policy, roster)
    require(experiment==policy["experiment"], "wrong experiment")
    matches = [name for name,seat in roster["slots"].items()
               if seat["job"]==lane and encode(ctx)==encode(context(policy,seat))]
    require(len(matches)==1 and slot in (None,matches[0]), "unassigned job or attempt")
    slot = matches[0]
    original = controls.admit(record,ctx,lane,pins)
    require(original["profile"]==policy["profile"] and original["manifest"]==policy["manifest"],
            "unapproved campaign stack")
    # Only bind the roster prefix that existed when the allocation was admitted.
    end = max(gate_coverage.order(slot),len(LANES)-1)
    prefix = {k:v for k,v in roster["slots"].items() if gate_coverage.order(k)<=end}
    binding = dict(stage="w4-c-native-2", policy=seal(policy), roster=seal(dict(roster,slots=prefix)),
                   slot=slot, experiment=experiment, job=lane, inventory=seal(record), controls=seal(original))
    ticket = dict(binding, inventory=record, pair_id=seal(binding), approval=policy["approval"])
    return ticket, (record,original,pins)
