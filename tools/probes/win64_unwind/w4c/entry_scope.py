"""Revision 9 subset of the immutable Gate B manifest. No diagnostic receipts."""
from collections import Counter

import baseline_inputs
import baseline_plan
from inventory import digest, encode, require
import path_plan

# Canonical union of target_ids and additional_control_ids from Decision 116.
MEMBERS = "cafae0351962b849356c4fe86f0f4740811aa56b7daf492354df6171062329e8"
TARGETS = (*path_plan.PILOTS, path_plan.SIBLING)
TARGET = dict(direct_abi=308, numerical=560, public=130, witness=130)
SUPPORT = dict(static=1142, synthetic=1191, control=329, validation=350)


def scopes():
    inventory = baseline_plan.manifest(baseline_inputs.PATH)
    chosen, seen, selected = {}, set(), {}
    for mode, rows in inventory.items():
        require(not seen.intersection(rows), "shared obligation across modes")
        seen.update(rows)
        chosen[mode] = {uid:row for uid,row in rows.items()
                        if row["key"][4] in TARGETS or row["key"][6] in SUPPORT}
        selected.update(chosen[mode])
    require(len(seen)==14416 and digest(encode(selected))==MEMBERS and
            Counter(v["key"][6] for v in selected.values())==TARGET|SUPPORT,
            "entry scope or multiplicity drift")
    return chosen
