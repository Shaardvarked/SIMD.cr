"""Compare verified logical results across independently attested Windows jobs."""
from collections import Counter, defaultdict
import re

from inventory import LANES, digest, encode, require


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
    return row["key"][6] == "synthetic" or row["key"][5] in ("legacy","object")


def compare(rows, expected, declared):
    owners = defaultdict(set)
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
        if not initial and not any(
                type(needed[uid]) is int and len(owners[uid]) < needed[uid] and
                any(uid in r["held_host_cap"] for name,r in rows.items() if name in LANES)
                for uid in checked & expected.keys()):
            conflict.append([slot,"no outstanding hardware obligation"])
        if issues == len(duplicate)+len(conflict)+len(extra):
            values.update(row["values"])
            for uid in checked:
                owners[uid].add(slot)
    missing, intervals, witnesses, capacity = [], [], [], []
    for uid in sorted(needed):
        n = needed[uid]
        row = expected[uid]
        if n == "per dispatch interval" and row["key"][0] == "baseline":
            intervals.append(uid)
        elif type(n) is not int or n < 1:
            conflict.append([uid,"unknown host obligation"])
        elif row["key"][0] == "baseline" and not baseline_observable(row):
            witnesses.append(uid)
            # A missing path witness and a missing capable host can apply to
            # the same case. An eligible VM supplies capacity, never evidence.
            if rows.keys() == set(declared):
                available = sum(uid not in r["held_host_cap"] for r in rows.values())
                if available < n and available < len(rows):
                    capacity.append(uid)
        elif len(owners[uid]) < n:
            # Missing evidence from an eligible host remains a failure.
            if (rows.keys() == set(declared) and row["key"][6] not in ("static","synthetic")
                    and all(slot in owners[uid] or uid in r["held_host_cap"] for slot,r in rows.items())
                    and any(uid in r["held_host_cap"] for r in rows.values())):
                capacity.append(uid)
            else:
                missing.append(uid)
    return dict(checked=len(values), missing=missing, extra=extra, duplicated=duplicate,
                unobservable=intervals, pending_witness=witnesses, held_host_cap=capacity,
                conflicting=conflict, lanes=rows, qualification_credit=False, complete=False)
