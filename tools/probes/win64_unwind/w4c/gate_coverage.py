"""Compare verified logical results across independently attested Windows jobs."""
from collections import Counter, defaultdict
import re

from inventory import LANES, digest, encode, require
from baseline_evidence import classification


def order(name):
    if name in LANES:
        return LANES.index(name)
    match = re.fullmatch("supplement-([1-9][0-9]{0,8})", name)
    require(match is not None, "unknown admission slot")
    return len(LANES) + int(match[1])-1


def paired_values(job, observations):
    """All keys of one graded ordered stream inherit its result, without process addresses."""
    cases = job["cases"]
    values = {uid:cases[uid]["expected"] for uid in job["static"]}
    require(observations.keys() == job["launches"].keys(), "missing graded process")
    for name, observed in observations.items():
        require(observed["cases"] == job["launches"][name]["cases"], "case ownership")
        for uid in observed["cases"]:
            require(uid not in values, "duplicate graded case")
            row = cases[uid]
            path = row["key"][5]
            if path == "reject":
                # The reader requires the exact two operation/trace rejection records.
                require(row["route"] == "reject", "wrong rejection route")
                result = "rejected"
            else:
                kind = "direct" if path == "direct-sweep" else row["coordinates"]["backend"]
                if path == "thresholds":
                    kind = "threshold/"+kind
                result = observed["streams"][kind]
            values[uid] = digest(encode([row["expected"],result]))
    require(values.keys() == cases.keys()-set(job["held_host_cap"]), "incomplete paired values")
    return values


def _campaign(row):
    # A supplemental job may be on a later run. Preserve all source, workflow,
    # environment, experiment and reviewed policy identities.
    ctx = {k:v for k,v in row["context"].items() if k not in ("run","attempt")}
    return ctx, row["stack"], row["summary"]["experiment"], row["manifest"]


def baseline_observable(row):
    """Replay currently compares complete recovery, legacy and object vectors."""
    return classification(row) == "checked"


def _observed(row, categories, slot, conflict):
    """Replayed payloads and intervals have separate ownership and scope."""
    data = row.get("diagnostics", {})
    if data.get("qualification_credit") is not False:
        conflict.append([slot,"missing diagnostic replay or invalid credit"])
        return {}
    held = set(row["held_host_cap"])
    result = {}
    for field, category in (("values","diagnostic"), ("intervals","interval")):
        expected = {uid for uid,c in categories.items() if c == category} - held
        actual = data.get(field,{})
        if actual.keys() != expected:
            conflict.extend([slot,uid,field+" membership"] for uid in sorted(actual.keys() ^ expected))
        for uid in sorted(actual.keys() & expected):
            value = actual[uid]
            if field == "intervals":
                result[uid] = (value["route"], (value["records"], value["output"]))
            elif uid in data["vdp"]:
                scope = data["vdp"][uid]
                result[uid] = ((scope["vendor"],scope["signature"]), value)
            elif uid in data.get("sinks",{}):
                result[uid] = (data["sinks"][uid], value)
            else:
                result[uid] = (None,value)
    return result


def compare(rows, expected, declared, *, interval_contributors=()):
    owners = defaultdict(set)
    diagnostic_values = {}
    flag_values = {}
    categories = {k:classification(r) for k,r in expected.items() if r["key"][0] == "baseline"}
    seen, values = {}, {}
    extra, duplicate, conflict = [], [], []
    first = rows.get(LANES[0]) or rows.get(LANES[1])
    needed = {uid:(len(declared) if v["key"][6] in ("static","synthetic") else v["hosts"])
              for uid,v in expected.items()}
    for slot in sorted(rows, key=order):
        row = rows[slot]
        issues = len(duplicate)+len(conflict)+len(extra)
        initial = slot in LANES
        if (not first or _campaign(row) != _campaign(first) or
                (initial and (row["context"] != first["context"] or row["summary"]["job"] != slot))):
            conflict.append([slot,"campaign or attempt"])
        context = row["context"]
        identifiers = dict(pair_id=row["summary"]["pair_id"],
                           producer=(context["run"],context["attempt"],row["summary"]["job"]))
        for k in ("archive","artifact","allocation","vm","job_id","challenge","stream"):
            identifiers[k] = row[k]
        for k,value in identifiers.items():
            previous = seen.setdefault((k,value),slot)
            if previous != slot:
                duplicate.append([slot,k,previous])
        checked, held = set(row["checked"]), set(row["held_host_cap"])
        duplicate.extend([slot,uid] for uid,n in Counter(row["checked"]).items() if n>1)
        extra.extend([slot,uid] for uid in sorted((checked|held)-expected.keys()))
        conflict.extend([slot,uid] for uid in sorted(checked & held))
        if checked != row["values"].keys():
            conflict.append([slot,"value membership"])
        for uid in sorted(checked & row["values"].keys()):
            if uid in values and values[uid] != row["values"][uid]:
                conflict.append([slot,uid])
        additional = {}
        if categories:
            additional = _observed(row,categories,slot,conflict)
            diagnostics = row.get("diagnostics",{})
            expected_vdp = {k for k in additional if expected[k]["key"][5] == "vdp"}
            if set(diagnostics.get("vdp",{})) != expected_vdp:
                conflict.append([slot,"VDP scope membership"])
            sinks = {k for k in additional if expected[k]["key"][5] == "stderr"}
            if set(diagnostics.get("sinks",{})) != sinks:
                conflict.append([slot,"trace sink membership"])
            flags = diagnostics.get("statuses",{})
            if set(flags) != expected_vdp | {k for k in additional if expected[k]["key"][6]=="numerical"}:
                conflict.append([slot,"numerical status membership"])
            for uid,(branch,status) in flags.items():
                if flag_values.get((uid,branch),status) != status:
                    conflict.append([slot,uid,"status mismatch"])
            for uid in sorted(checked & categories.keys()):
                if categories[uid] != "checked":
                    conflict.append([slot,uid,"invalid qualification promotion"])
            for uid,(scope,value) in additional.items():
                if diagnostic_values.get((uid,scope),value) != value:
                    conflict.append([slot,uid,"diagnostic mismatch"])
        if not initial and slot not in interval_contributors and not any(
                type(needed[uid]) is int and len(owners[uid]) < needed[uid] and
                any(uid in r["held_host_cap"] for name,r in rows.items() if name in LANES)
                for uid in (checked | additional.keys()) & expected.keys()):
            conflict.append([slot,"no outstanding hardware obligation"])
        if issues == len(duplicate)+len(conflict)+len(extra):
            values.update(row["values"])
            for uid,(scope,value) in additional.items():
                diagnostic_values[uid,scope] = value
            if categories:
                for uid,(branch,status) in flags.items():
                    flag_values[uid,branch] = status
            for uid in checked | additional.keys():
                owners[uid].add(slot)
    missing, intervals, witnesses, capacity = [], [], [], []
    diagnostic, exclusions = [], []
    for uid in sorted(needed):
        n = needed[uid]
        row = expected[uid]
        if n == "per dispatch interval" and row["key"][0] == "baseline":
            intervals.append(uid)
        elif type(n) is not int or n < 1:
            conflict.append([uid,"unknown host obligation"])
        elif categories.get(uid) in ("witness","exclusions"):
            available = sum(uid not in r["held_host_cap"] for r in rows.values())
            if rows.keys() == set(declared) and available < n and available < len(rows):
                capacity.append(uid)
            elif categories[uid] == "witness":
                witnesses.append(uid)
            else:
                exclusions.append(uid)
        elif len(owners[uid]) < n:
            # Missing evidence from an eligible host remains a failure.
            if (rows.keys() == set(declared) and row["key"][6] not in ("static","synthetic")
                    and all(slot in owners[uid] or uid in r["held_host_cap"] for slot,r in rows.items())
                    and any(uid in r["held_host_cap"] for r in rows.values())):
                capacity.append(uid)
            else:
                missing.append(uid)
        elif categories.get(uid) == "diagnostic":
            diagnostic.append(uid)
    return dict(checked=len(values), missing=missing, extra=extra, duplicated=duplicate,
                diagnostic_only=diagnostic, pending_exclusions=exclusions,
                diagnostic_owners={k:sorted(owners[k]) for k in diagnostic},
                unobservable=intervals, pending_witness=witnesses, held_host_cap=capacity,
                conflicting=conflict, lanes=rows, qualification_credit=False, complete=False)
