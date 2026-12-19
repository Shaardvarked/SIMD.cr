"""Seal two independently rebuilt schedules under one pre-observation publication."""

from dataclasses import dataclass
import re

import baseline_static_fixture
import controls
import entry_baseline
import entry_campaign
import entry_scope
from gate_policy import seal
from inventory import decode, digest, encode, require
import pilot_admission as admission
import pilot_commission
import pilot_products
import pilot_static
import pilot_sources

SIDES = admission.SIDES


@dataclass(frozen=True)
class Pair:
    preflight: bytes
    schedules: dict


def scopes(side):
    require(side in SIDES, "unknown schedule side")
    return entry_scope.scopes() if side == "H1" else pilot_static.scopes()


def schedule(folder, side, layouts, registered, record, original, pins, nonce, checks, *, replay):
    """The same VM and the same case IDs, with distinct code, recovery and path coordinates."""
    scope = scopes(side)
    ref = pilot_products.reference(side)
    require(
        registered["policy"]["contract"]["products"][side] == seal(ref),
        "substituted pilot product",
    )
    proofs = pilot_products.verify(folder / "images", ref, pins)
    static = baseline_static_fixture.PATH if side == "H1" else pilot_static.PATH
    baseline = entry_baseline.seal(
        folder,
        layouts,
        record,
        original,
        ref["all_images"],
        scopes=scope,
        fixture=static,
        replay=replay,
    )
    bounds = pilot_products.bind_paths(folder, ref)
    seed = seal([nonce, side, SIDES[side]])
    return entry_campaign.schedule(
        registered,
        record,
        original,
        seed,
        checks,
        proofs,
        baseline,
        bounds,
        ref,
        scopes=scope,
    )


def _same_inputs(mode, left, right):
    """Keep observers and site addresses separate. Only input and oracle fields must agree."""
    for group in ("grid", "frozen"):
        a, b = (row["status"][mode][group] for row in (left, right))
        require(
            a["image"] != b["image"] and encode(dict(a, image=b["image"])) == encode(b),
            "different status inputs or reused image " + mode,
        )
    a, b = (row["paths"][mode] for row in (left, right))
    require(
        a["approved"] != b["approved"]
        and all(
            encode(a[k]) == encode(b[k])
            for k in ("mode", "manifest", "cpu", "assigned", "held", "grid", "trials")
        ),
        "different path requests, events or oracle " + mode,
    )
    x, y = (row["baseline"]["images"]["modes"][mode] for row in (left, right))
    require(x["image"] != y["image"] and x["seal"] != y["seal"], "shared startup " + mode)
    x, y = left["baseline"], right["baseline"]
    num, other = x["numerical"][mode], y["numerical"][mode]
    require(
        encode(dict(num, assignment=other["assignment"], image=other["image"])) == encode(other),
        "different value inputs " + mode,
    )
    # The packet hash binds a side-specific instruction address or live-table request.
    # Compare the complete child roster independently of these three physical fields.
    for child, trial in zip(x["programs"][mode], y["programs"][mode], strict=True):
        logical = dict(child, image=trial["image"], seal=trial["seal"], request=trial["request"])
        require(encode(logical) == encode(trial), "different startup child " + mode)
    require(
        x["public_images"][mode] != y["public_images"][mode]
        and x["value_images"][mode] != y["value_images"][mode],
        "shared observer " + mode,
    )


def bind(registered, record, original, nonce, schedules):
    require(schedules.keys() == SIDES.keys(), "both pilot schedules required")
    require(type(nonce) is str and re.fullmatch("[a-f0-9]{64}", nonce), "paired nonce")
    plans = {side: decode(v.preflight) for side, v in schedules.items()}
    for side, row in plans.items():
        require(
            row["registration"] == seal(registered)
            and row["assignment"] == seal(original)
            and encode(row["inventory"]) == encode(record)
            and row["nonce"] == seal([nonce, side, SIDES[side]])
            and row["qualification_credit"] is False,
            "unmatched preflight " + side,
        )
    require(
        encode(plans["H1"]["baseline"]["public"]) == encode(plans["pilot"]["baseline"]["public"]),
        "different public workloads",
    )
    for mode in controls.MODES:
        _same_inputs(mode, plans["H1"], plans["pilot"])
    publication = dict(
        schema=admission.PREFLIGHT,
        inventory=record,
        nonce=nonce,
        registration=seal(registered),
        assignment=seal(original),
        trees=SIDES,
        sides=plans,
        qualification_credit=False,
    )
    return Pair(encode(publication), schedules)


def challenge(published, side, schedule):
    require(side in SIDES, "unknown launch side")
    return seal([admission.PREFLIGHT, published, side, SIDES[side], digest(schedule.preflight)])


def check_layouts(folder, layouts, side, profile, caches):
    pilot_commission.check_paths(folder, layouts, side, caches)
    return pilot_commission.check_layouts(layouts, side, pilot_sources.fixture(), profile)
