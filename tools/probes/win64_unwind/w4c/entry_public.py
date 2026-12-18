"""Compare public dispatch intervals without treating guard totals as row observations."""
from collections import Counter

import baseline_inputs
from inventory import digest, encode, require
import public_observer
import public_process

INPUT = baseline_inputs.PATH
MODES = public_process.MODES


def matrix_hashes(raw, segments):
    """Hash actual graded lines in the operation/backend/length order of _cases."""
    lines = raw.split(b"\n")
    parts = []
    start = 0
    for _,_,lo,hi,_ in segments:
        stop = start+hi-lo
        require(stop>start and stop<=len(lines)-2,"short public matrix range")
        parts.append(digest(b"\n".join(lines[start:stop])))
        start = stop
    require(lines[start:]==[b"END",b""],"public matrix extent")
    return parts


def check(rows, result):
    """Validate host-specific guard denominators, never credit rejected backends."""
    manifest, table = public_process._frozen(INPUT)
    segments = public_process._intervals(table,result["cpu"])
    extras, guards, groups = {}, {}, {}
    used = set()
    for mode in MODES:
        assigned = manifest["scopes"]["baseline/23/"+mode]
        for spec in public_process._schedule(assigned,segments):
            kind = spec["kind"]
            if kind not in ("matrix","stderr","guard-start","guard-end"):
                continue
            uid, = spec["expected"]
            route = spec["expected"][uid]
            count = spec["records"]
            if kind.startswith("guard-"):
                boundary = kind.removeprefix("guard-")
                require(rows[uid]["key"][5] == kind and 0 < count <= rows[uid]["count"],
                        "unsupported guard count")
                payload = f"PASS {boundary} {count} guarded calls\n".encode()
                guards[uid] = dict(records=count,route=route,output=digest(payload))
                groups[uid] = kind,segments[spec["mask"],True],None
            else:
                if kind == "stderr":
                    word = public_observer.features(result["cpu"])[1]
                    route = public_observer.select(table,"FP16.add","Auto",44,word)
                actual = result["public_extra"][uid]
                require(actual["route"] == route and actual["records"] == count, "extra public schedule")
                extras[uid] = actual
                if kind=="matrix":
                    ordered = segments[spec["mask"],False]
                    signature = actual["output"]
                    used.add(signature)
                    require(signature in result["matrix"] and len(result["matrix"][signature])==len(ordered),
                            "missing public matrix ranges")
                    groups[uid] = kind,ordered,result["matrix"][signature]
    require(encode(result["intervals"]) == encode(guards) and extras.keys() == result["public_extra"].keys(),
            "incorrect public interval binding")
    require(used==result["matrix"].keys(),"unbound public matrix ranges")
    return groups


def compare(first, repeat):
    """The UID binds mode, mask, trace and role. Each segment binds the remaining axes."""
    require(first.keys()==repeat.keys(),"public group disagreement")
    totals = {}
    for uid,(kind,left,a) in first.items():
        other,right,b = repeat[uid]
        require(kind==other and len(left)==len(right),"public interval ownership")
        counts = totals.setdefault(kind,Counter())
        mixed = left!=right
        for j,(x,y) in enumerate(zip(left,right,strict=True)):
            require(x[:4]==y[:4],"different public coordinates")
            n = x[3]-x[2]
            if kind!="matrix":
                # The wire returns one validated total per guard child. Count
                # supported schedule overlap only, excluding rejected backends.
                if x[4]!="reject":
                    counts["first_total"] += n
                if y[4]!="reject":
                    counts["repeat_total"] += n
                if "reject" in (x[4],y[4]):
                    if x[4]!=y[4]:
                        counts["repeat_only" if x[4]=="reject" else "first_only"] += n
                    continue
            if x[4]!=y[4]:
                counts["different"] += n
                continue
            if kind=="matrix":
                require(a[j]==b[j],f"common matrix disagreement {uid} {x[:4]}")
            counts["shared"] += n
            if mixed:
                counts["shared_in_mixed"] += n
    return {key:dict(value) for key,value in totals.items()}
