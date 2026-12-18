"""Prospective R9 pre-trace status. Frozen numerical IDs and the extra grid stay separate."""
from hashlib import sha256
from io import BytesIO
from itertools import groupby
import re
from struct import pack

import baseline_observe as supervisor
from capture import MODES
from inventory import LANES, digest, encode, require
from live_image import features
import numerical_flags
import numerical_plan
import numerical_samples as wire
import numerical_status as grid
from supplement_compare import shared_rows

# Fixed launch order survives canonical JSON sorting and Windows PID recycling.
MASKS = (None,"avx2","fma")
ORDER = tuple(f"{mask or 'unset'}/{trace}" for mask in MASKS for trace in (0,1))


def _expectations(catalog, frozen):
    """Seal ordered, self-delimiting inputs (including every duplicate) before launch.

    Plain and traced inputs are identical. Use the traced expansion for route
    bytes because untraced responses must return 255 instead of a route.
    """
    seals = {}
    for key in ORDER:
        batch = frozen["batches"][key]
        if not batch["trace"]:
            continue
        requests = wire._requests(catalog,frozen,key)
        for ident,rows in groupby(requests,lambda row:row[1]["id"]):
            operands,routes,status = sha256(),sha256(),sha256()
            calls = 0
            for _,row,query,route,_ in rows:
                flags = numerical_flags.expected(row,wire.ROUTES[route],batch["active"],query)
                require(type(flags) is int and 0 <= flags < 64, "missing R9 sticky prediction")
                operands.update(query[4:])
                routes.update(bytes([route]))
                status.update(pack("<II",wire.CLEAN,wire.CLEAN|flags))
                calls += 1
            require(ident not in seals, "duplicate R9 numerical stream")
            seals[ident] = dict(calls=calls,flag_checks=calls,operands=operands.hexdigest(),
                                routes=routes.hexdigest(),status=status.hexdigest())
    return {uid:dict(seals[ident]) for b in frozen["batches"].values() for uid,ident in b["streams"]}


def plan(catalog, scope, cpu, mode, image):
    """Bind the exact five-target streams and the complete supplementary grid to W4N3."""
    numerical = {uid:r for uid,r in scope.items() if r["key"][6] == "numerical"}
    selected = numerical_plan.subset(catalog,numerical,mode)
    batches = {}
    for mask in MASKS:
        raw,active = features(cpu,mask)
        rows = [r for r in selected["streams"].values() if r["mask"] == mask]
        require(rows and all(not r["required"] & ~active for r in rows), "unsupported R9 status host")
        for trace in (False,True):
            streams = [[numerical_plan._obligation(selected,mode,r,trace,False)[0],r["id"]] for r in rows]
            batches[f"{mask or 'unset'}/{int(trace)}"] = dict(mask=mask,trace=trace,hardware=raw,
                active=active,count=sum(r["count"] for r in rows),streams=streams)
    frozen = dict(schema="w4-entry-frozen-status-1",mode=mode,image=image,observer=grid.SHA,
                  manifest=catalog["checks"]["manifest"],batches=batches,qualification_credit=False)
    frozen["expected"] = _expectations(selected,frozen)
    require(len(frozen["expected"]) == 80, "missing R9 status obligations")
    return dict(grid=grid.plan(catalog,cpu,mode,image), frozen=frozen)


def _binding(schedule):
    frozen,extra = schedule["frozen"],schedule["grid"]
    require(frozen["mode"] == extra["mode"] and frozen["image"] == extra["image"]
            and frozen["observer"] == extra["observer"] == grid.SHA
            and frozen["manifest"] == extra["manifest"]
            and frozen["qualification_credit"] is extra["qualification_credit"] is False
            and set(frozen["batches"]) == set(ORDER)
            and set(extra["batches"]) == {f"{m or 'unset'}/{t}" for m in grid.MASKS for t in (0,1)},
            "R9 status product or process set")


def _check_frozen(frozen, receipts):
    expected = frozen["expected"]
    require(receipts.keys() == expected.keys() and len(expected) == 80, "incomplete R9 status")
    plain,seen = {},set()
    for key in ORDER:
        for uid,ident in frozen["batches"][key]["streams"]:
            row = receipts[uid]
            require(uid not in seen and row.keys() == expected[uid].keys() | {"raw","delegation"}
                    and encode({k:row[k] for k in expected[uid]}) == encode(expected[uid])
                    and re.fullmatch("[a-f0-9]{64}",row["raw"]), "wrong R9 input, route or status")
            require(plain.setdefault(ident,row) == row, "R9 plain/trace disagreement")
            seen.add(uid)
    require(seen == receipts.keys() and len(plain) == 40, "R9 numerical coverage")


def observe(catalog, schedule, launch, root, pids, *, executable=None, observed=None):
    """Collect or independently replay the unmodified W4N3 image in both roles."""
    _binding(schedule)
    if executable is not None:
        root.mkdir()
    extra = grid.observe(catalog,schedule["grid"],launch,root/"grid",pids,
                         executable=executable,observed=observed)
    frozen = schedule["frozen"]
    selected = dict(catalog,streams=numerical_plan.entry_streams(catalog))
    receipts = {}
    for key in ORDER:
        group = frozen["batches"][key]
        folder = root/key.replace("/","-")
        token = wire.token(frozen,key,launch)
        if executable is not None:
            packet = BytesIO()
            wire.write(packet,selected,frozen,key,pre_trace=True)
            child = dict(key=key,image=frozen["image"],mask=group["mask"],trace=group["trace"])
            supervisor.launch(executable,folder,child,token,packet.getvalue(),[],"W4_NUMERIC_LAUNCH",600)
        info,raw = supervisor.read(folder)
        pid,created = info["pid"],info["created"]
        require(encode(info) == encode(dict(token=token,pid=pid,created=created,status=0,
                                            output=digest(raw),error=digest(b""))), "R9 status child")
        wire.grade(BytesIO(raw),selected,frozen,key,launch=launch,pid=pid,created=created,
                   exit_status=0,stderr=b"",diagnostics=receipts,pre_trace=True)
        require(created > pids.get(pid,0), "R9 status process reuse")
        pids[pid] = created
    require({p.name for p in root.iterdir()} == {"grid",*(k.replace("/","-") for k in ORDER)},
            "R9 status process set")
    _check_frozen(frozen,receipts)
    return dict(grid=extra,frozen=receipts,plan=digest(encode(schedule)),qualification_credit=False)


def _check(schedule, result):
    _binding(schedule)
    require(result["plan"] == digest(encode(schedule))
            and result["grid"]["plan"] == digest(encode(schedule["grid"]))
            and result["qualification_credit"] is result["grid"]["qualification_credit"] is False,
            "R9 status binding")
    _check_frozen(schedule["frozen"],result["frozen"])


def parity(plans, results, numerical):
    """Reconcile every original ID against the separately graded W4N2 receipts."""
    require(plans.keys() == results.keys() == MODES.keys(), "R9 status modes")
    rows = {}
    for mode,schedule in plans.items():
        require(schedule["frozen"]["mode"] == mode, "R9 status mode drift")
        _check(schedule,results[mode])
        rows.update(results[mode]["frozen"])
    require(len(rows) == 560 and encode(rows) == encode(numerical), "W4N2/W4N3 numerical disagreement")
    return dict(streams=len(rows),calls=sum(r["calls"] for r in rows.values()),digest=digest(encode(rows)))


def compare(plans, results, observed):
    """Compare exact IDs first, then every shared grid occurrence independently of ordinals."""
    require(plans.keys() == results.keys() == observed.keys() == set(LANES), "missing R9 status lane")
    masks = {m or "unset" for m in grid.MASKS}
    for lane in LANES:
        _check(plans[lane],results[lane])
        require(observed[lane].keys() == results[lane]["grid"]["values"].keys() == masks,
                "incomplete R9 status grid")
    first,repeat = LANES
    require(all(plans[first]["frozen"][field] == plans[repeat]["frozen"][field]
                for field in ("image","mode","manifest")), "cross-host R9 status identity")
    rows = results[first]["frozen"]
    require(encode(rows) == encode(results[repeat]["frozen"]), "cross-host R9 numerical disagreement")
    counts = {}
    for mask in sorted(masks):
        a,b = (plans[l]["grid"]["batches"][mask+"/0"] for l in LANES)
        common = shared_rows(observed[first][mask],observed[repeat][mask],a,b)
        if a["queries"] == b["queries"]:
            require(a["count"] == b["count"] == common and
                    results[first]["grid"]["values"][mask] == results[repeat]["grid"]["values"][mask],
                    "cross-host R9 grid disagreement")
        else:
            require(a["active"] != b["active"], "unexpected R9 grid drift")
        counts[mask] = common
    return dict(streams=len(rows),calls=sum(r["calls"] for r in rows.values()),digest=digest(encode(rows)),
                grid_shared_per_trace=counts)
