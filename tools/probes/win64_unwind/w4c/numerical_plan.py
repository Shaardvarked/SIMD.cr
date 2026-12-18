"""Bind Gate B numerical assignments to the verified Gate C image without observing it."""
import gzip
import json
from pathlib import Path
import struct
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from inventory import digest, encode, require
from live_image import FLAGS
from prerequisites import CONTROL, OBLIGATIONS, ROUTES, THRESHOLDS, _seal
from public_observer import select

CALLS = "numeric/calls.json"
# Gate B froze W4N1 and its unchanged per-call stream. Gate C requires the
# W4N2 process header with a second, child-side FILETIME measurement.
GATE_B_OBSERVER = "9caa9e6d28ea459f944df3eb5169f6de1d5081d272d21237853d65909abe19cc"
W4N2_OBSERVER = "59788d6b81a99f1b7ef39265b3ef58f0c0858d8218727a2d472742e15db7fffc"


def _references(objects):
    """Keep only the pinned source identity and intra-image call/tail offsets."""
    return {name: (v["key"], [(j,k,dst) for j,k,dst,_ in v["linked"]["references"]
                              if k in ("call","tail") and dst in objects])
            for name,v in objects.items()}


def load(gate_b):
    if gate_b.is_file():
        import baseline_inputs
        catalog = baseline_inputs.numerical(gate_b)
        require(catalog["observer"] == W4N2_OBSERVER, "unreviewed baseline observer")
        return catalog
    raw = (gate_b/"obligations/obligations.json.gz").read_bytes()
    require(digest(raw) == OBLIGATIONS, "unreviewed numerical obligations")
    sources = json.loads(gzip.decompress(raw))["sources"]

    def read(name):
        data = (gate_b/name).read_bytes()
        require(digest(data) == sources[name], "changed numerical source "+name)
        return json.loads(gzip.decompress(data) if name.endswith(".gz") else data)

    spec = read(CALLS)
    require(spec["schema"] == 1 and spec["observer"] == GATE_B_OBSERVER, "Gate B W4N1 observer")
    controls = read(CONTROL)["expectations"]
    fixtures = read(THRESHOLDS)
    table = read(ROUTES)["G"]
    conversions = controls["conversions"]
    binaries = {k:(gate_b/"numeric"/(k+".bin")).read_bytes() for k in conversions}
    streams = {c["id"]:c for c in spec["calls"]}
    checks = controls["values"]
    require(spec["experiment"] == "baseline" and spec["side"] == "H1" and
            spec["native"] is False and spec["traces"] == [False,True] and
            _seal(table) == spec["routes"] and _seal(fixtures) == spec["fixtures"] and
            _seal(conversions) == spec["conversions"] and
            {k:digest(v) for k,v in binaries.items()} == spec["binaries"] and
            checks["manifest"] == sources[CALLS] and len(streams) == checks["groups"] == len(spec["calls"])
            and sum(r["count"] for r in streams.values()) == checks["calls"], "numerical inputs")
    refs = {mode:_references(read("linked/23-"+mode+"/predictions.json.gz")["objects"])
            for mode in spec["modes"]}
    return dict(streams=streams, table=table, fixtures=fixtures, conversions=conversions,
                binaries=binaries, checks=checks, observer=W4N2_OBSERVER, refs=refs)


def _entries(catalog, proof):
    """Follow root -> dispatch -> endpoint per trace. Inlined work stays with its caller.

    Detached scalar loops exist even in images which never call them. Their
    symbol alone is not evidence of a transfer from a public dispatch body.
    """
    refs = catalog["refs"][proof["mode"]]
    objects = proof["objects"]
    require(refs.keys() == objects.keys(), "numerical image scope")
    names = {n.partition("<")[0]:n for n in refs if n.startswith(("probe_","*SIMD::HalfFloatDetail::",
                                                               "*SIMD::FP16::","*SIMD::BF16::"))}
    code = {}
    bindings = {}

    def address(name):
        obj = objects[name]
        require(obj["key"] == refs[name][0], "numerical body identity")
        return obj["linked"]["start"]

    def edge(src, dst):
        if src not in code:
            code[src] = dict(objects[src]["code"])
        sites = []
        for off, kind, callee in refs[src][1]:
            if callee != dst:
                continue
            pc = address(src)+off
            expected = (b"\xe8" if kind == "call" else b"\xe9")+struct.pack("<i",address(dst)-pc-5)
            require(code[src].get(pc) == expected.hex(), "numerical call site "+src)
            sites.append(pc)
        require(sites, "missing numerical transfer "+src)
        return sites

    for row in catalog["streams"].values():
        target = row["target"]
        if target in bindings:
            continue
        family, method = row["op"].split(".")
        stem = f"*SIMD::{family}::{method}"
        require(target == family.lower()+"_"+method+"_"+row["route"], "numerical target")
        root = names["probe_"+family.lower()+"_"+method]
        plain = names.get(stem+":backend",root)
        traced = names[stem+"_traced"]
        end = names.get(stem+"_scalar_loop" if row["route"] == "scalar"
                        else "*SIMD::HalfFloatDetail::"+target)
        root_sites = [] if plain == root else edge(root,plain)
        trace_sites = edge(plain,traced)
        binding = bindings[target] = dict(root=address(root), public=address(plain), traced=address(traced),
                                          public_sites=root_sites, traced_sites=trace_sites)
        for key, carrier in (("plain",plain),("trace",traced)):
            inline = not any(dest == end for _,_,dest in refs[carrier][1])
            require(not inline or row["route"] in ("scalar","sse2"), "unresolved numerical kernel")
            name = carrier if inline else end
            binding[key] = dict(name=name, rva=address(name), inline=inline,
                                sites=[] if inline else edge(carrier,name))
    return bindings


def _obligation(catalog, mode, row, trace, witness):
    held = row["kind"] == "vdp"
    require(held == row.get("held",False), "numerical control classification")
    coords = dict(stream=row["id"],trace=trace)
    if not witness:
        coords["held"] = held
    kind = "witness" if witness else "control" if held else "numerical"
    key = ["baseline","H1",mode,"half_float",row["target"],("division-" if witness else "")+row["kind"],
           kind,row["id"]+"/"+str(int(trace))]
    needs = sorted(k.lower() for i,k in enumerate(FLAGS) if row["required"] >> i & 1)
    v = dict(key=key, source=CALLS, route=row["route"], mask=row["mask"], needs=needs, hardware=[],
             without=[], count=row["count"], coordinates=coords, hosts=2 if row["route"].startswith("avx2") else 1)
    v["expected"] = _seal([v,catalog["checks"]["manifest"],row["events"] if witness else row])
    return _seal(key),v


def entry_streams(catalog, *, controls=False):
    """Project the original wire order to R9 targets and any scheduled VDP controls."""
    from path_plan import PILOTS, SIBLING
    targets = (*PILOTS,SIBLING)
    return {ident:row for ident,row in catalog["streams"].items()
            if row["target"] in targets or (controls and row["kind"] == "vdp")}


def subset(catalog, scope, mode):
    assigned = {uid:v for uid,v in scope.items() if v["source"] == CALLS}
    controls = any(v["key"][6] == "control" for v in assigned.values())
    streams = entry_streams(catalog,controls=controls)
    expected = dict(_obligation(catalog,mode,row,trace,False)
                    for row in streams.values() for trace in (False,True))
    require(len(expected) == 2*len(streams) == (82 if controls else 80)
            and encode(assigned) == encode(expected), "wrong entry numerical scope")
    return dict(catalog,streams=streams)


def plan(catalog, scope, proof, assignment):
    mode = proof["mode"]
    subject = digest(encode(assignment))
    require(assignment["obligations"] == OBLIGATIONS and proof["role"] == "startup" and
            proof["assignment"] == subject, "numerical assignment identity")
    available = assignment["modes"][mode]
    words = {m:(raw,active) for m,raw,active in assignment["features"]}
    used, batches, held, witnesses = set(), {}, {}, {}
    entries = _entries(catalog,proof)
    for row in catalog["streams"].values():
        mask = row["mask"]
        hardware, active = words[mask]
        missing = sorted(k.lower() for i,k in enumerate(FLAGS) if row["required"] & ~active & (1 << i))
        if not missing:
            for n in {row["n"],row.get("last_n",row["n"])}:
                route(catalog,row,n,active)
        for trace in (False,True):
            for witness in ((False,True) if "events" in row else (False,)):
                uid,expected = _obligation(catalog,mode,row,trace,witness)
                require(uid not in used and encode(scope.get(uid)) == encode(expected),
                        "numerical obligation "+uid)
                used.add(uid)
                require((available["assigned"].get(uid) == (None if missing else row["count"])) and
                        available["held_host_cap"].get(uid) == (missing or None), "numerical host assignment")
                if missing:
                    held[uid] = missing
                elif witness:
                    # No ordinary return value can prove fast/slow block selection.
                    witnesses[uid] = dict(stream=row["id"],trace=trace,events=row["events"])
                else:
                    batch = batches.setdefault(f"{mask or 'unset'}/{int(trace)}",
                            dict(mask=mask,trace=trace,hardware=hardware,active=active,count=0,streams=[]))
                    batch["count"] += row["count"]
                    batch["streams"].append([uid,row["id"]])
    require(used == {k for k,v in scope.items() if v["source"] == CALLS}, "numerical obligation set")
    return dict(schema="w4-numerical-plan-2", assignment=subject, mode=mode, image=proof["image"],
                gate_b_observer_source=GATE_B_OBSERVER,
                manifest=catalog["checks"]["manifest"], observer_source=catalog["observer"], entries=entries,
                batches=batches, held_host_cap=held, pending_division_witness=witnesses,
                executed=False, qualification_credit=False)


def route(catalog,row,n,active):
    expected = row["last_route"] if n == row.get("last_n") else row["route"]
    require(select(catalog["table"],row["op"],row["backend"],n,active) == expected,
            "ineligible numerical route "+row["id"])
    return expected
