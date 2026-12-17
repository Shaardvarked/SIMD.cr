"""Plan H0/P and P/G separately and reconcile all paired cases with Gate B.

These are input assignments. A candidate Windows allocation still needs fresh
builds, linked-image checks, process identity and independent stream grading.
"""
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import capture
import cpu
import pair_numeric_fixture
from inventory import digest, encode, require
from pair_sources import PAIRS


OBLIGATIONS = "c43bb483a21801143472808045dae11182c30a35c0660a9a6f9406a61d34a71e"
COMMON = ("avx2", "avx512", "f16c", "fma")
OPS = ("FP16.dot_f32", "FP16.l2_squared_f32")
WORDS = 65536
FALLBACK = (0, 0x8000, 1, 0x3c00, 0x7c00, 0x7c01, 0xfc01, 0xfe01)
CONTROL = "numeric/controls.json"
THRESHOLDS = "numeric/fixtures.json"
ROUTES = "public/routes.json"


def _seal(value):
    # Gate B seals compact JSON without the newline of W4c transport records.
    return digest(encode(value).removesuffix(b"\n"))


def _route(backend, mask, n):
    if backend == "AVX512":
        return "reject" if mask in ("fma", "fma,f16c") else "avx512"
    if n >= 16 and mask in (None, "f16c"):
        return "avx512"
    if n >= 8 and mask in (None, "fma"):
        return "avx2_f16c_fma" if mask is None else "avx2_f16c"
    return "scalar"


def processes():
    launches = []
    masks = {"H0": (None,), "P": (None, "f16c"), "G": (None, "f16c", "fma", "fma,f16c")}
    for pair, sides in PAIRS.items():
        for side in sides:
            for mask in masks[side]:
                wide = _route("AVX512", mask, 17)
                sweep = WORDS if wide == "avx512" else 0
                conversion = "evex" if side != "H0" else "vex"
                if not sweep:
                    conversion = "vex" if mask == "fma" else "integer"
                for trace in (False, True):
                    launches.append(dict(experiment=pair, side=side, mask=mask, trace=trace,
                                         Auto=_route("Auto", mask, 17), AVX512=wide,
                                         conversion=conversion, sweep=sweep,
                                         records_per_eligible_backend=4*(sweep or len(FALLBACK))))
    return launches


def _cases(pair, mode, inputs, sources, launches):
    """Reconstruct every complete row, including ordered threshold membership."""
    rows = {}

    def put(side, target, path, kind, ident, source, expected, route="", count=1, **coords):
        key = [pair, side, mode, "half_float", target, path, kind, ident]
        uid = _seal(key)
        require(uid not in rows, "duplicate prerequisite key")
        dynamic = "launch" in coords
        row = dict(key=key, source=source, count=count, route=route,
                   mask=expected["mask"] if dynamic else None, needs=[], without=[],
                   hardware=list(COMMON) if dynamic else [], coordinates=coords,
                   hosts=2 if route.startswith("avx2") else 1)
        row["expected"] = _seal([row, sources[source], expected])
        rows[uid] = row

    for side in PAIRS[pair]:
        put(side, "roots", "selection", "static", "source", ROUTES, inputs[ROUTES][side])
    for i, launch in enumerate(launches):
        if launch["experiment"] != pair:
            continue
        side, mask, trace = (launch[k] for k in ("side", "mask", "trace"))
        suffix = f"{mask or 'unset'}/{int(trace)}"
        for backend in ("Auto", "AVX512"):
            ident = backend+"/"+suffix
            route = launch[backend]
            groups = defaultdict(list)
            if route != "reject":
                for j, (n, *_) in enumerate(inputs[THRESHOLDS]["thresholds"]):
                    groups[_route(backend, mask, n)].append(j)
            for op in OPS:
                coords = dict(launch=i, trace=trace, backend=backend)
                if route == "reject":
                    put(side, op, "reject", "validation", ident, CONTROL, launch, route, **coords)
                    continue
                put(side, op, "stream", "numerical", ident, CONTROL, launch, route,
                    launch["records_per_eligible_backend"]//2, **coords)
                for actual, indices in groups.items():
                    put(side, op, "thresholds", "numerical", ident+"/"+actual, THRESHOLDS,
                        launch, actual, len(indices), indices=indices, **coords)
        if launch["sweep"]:
            put(side, "FP16.to_f32", "direct-sweep", "numerical", suffix, CONTROL, launch,
                launch["conversion"], launch["sweep"], launch=i, trace=trace)
    return rows


def _check_scope(expected, actual):
    require(expected.keys() == actual.keys(), "paired obligation key set")
    for uid, row in expected.items():
        require(encode(row) == encode(actual[uid]), "paired obligation contents "+uid)


def selectors(root, sources):
    if root.is_file():
        fixture = pair_numeric_fixture.read(root)
        require(fixture["sources"] == sources, "pair selection source")
        return fixture["routes"]
    data = (root/ROUTES).read_bytes()
    require(digest(data) == sources[ROUTES], "pair selection input changed")
    return json.loads(data)


def reconcile(root, index):
    """Rebuild all paired keys against either the original ledger or its sealed projection."""
    if root.is_file():
        fixture = pair_numeric_fixture.read(root)
        require(fixture["index"] == index, "Gate B input from a different Gate A index")
        inputs = {ROUTES:fixture["routes"], THRESHOLDS:{"thresholds":fixture["thresholds"]}}
        plan = _plan(inputs, fixture["sources"], processes())
        require(digest(encode(plan)) == fixture["plan"], "changed paired schedule")
        return plan
    packet = (root/"obligations/obligations.json.gz").read_bytes()
    require(digest(packet) == OBLIGATIONS, "unexpected Gate B obligations")
    manifest = json.loads(gzip.decompress(packet))
    require(manifest["index"] == index, "Gate B input from a different Gate A index")
    inputs, sources = {}, {}
    for name in (CONTROL, THRESHOLDS, ROUTES):
        data = (root/name).read_bytes()
        sources[name] = digest(data)
        require(sources[name] == manifest["sources"][name], "changed Gate B source "+name)
        inputs[name] = json.loads(data)
    launches = processes()
    require(encode(launches) == encode(inputs[CONTROL]["expectations"]["launch_plan"]),
            "Gate B process order")
    plan = _plan(inputs, sources, launches)
    require(plan["scopes"].keys() == {s for s in manifest["scopes"] if "/paired/" in s},
            "unassigned paired scope")
    for name, rows in plan["scopes"].items():
        _check_scope(rows, manifest["scopes"][name])
    return plan


def _plan(inputs, sources, launches):
    require(len(inputs[THRESHOLDS]["thresholds"]) == 763, "threshold count")
    scopes = {}
    for pair in PAIRS:
        for mode in capture.MODES:
            name = pair+"/paired/"+mode
            rows = _cases(pair, mode, inputs, sources, launches)
            scopes[name] = rows
    return dict(obligations=OBLIGATIONS, sources=sources, processes=launches, scopes=scopes,
                reduction=dict(length=17, varied_index=16, other=0x3c00, prefix=0,
                               operand_order=["a", "b"], operation_order=list(OPS),
                               exhaustive_words=WORDS, fallback_words=list(FALLBACK)))


def _features(features, mask):
    disabled = set(mask.split(",")) if mask else set()
    if "fma" in disabled:
        disabled.update(f for f in features if f.startswith("avx512"))
    return sorted(set(features)-disabled)


def schedule(plan, trees, host, allocation):
    """Project one inventory onto the entire schedule. Never pool machines or experiments."""
    cpu.validate(host)
    missing = sorted(set(COMMON)-set(host["features"]))
    result = dict(allocation=allocation, host=digest(encode(host)), missing=missing,
                  status="held_host_cap" if missing else "planned", builds={}, launches={},
                  static=[], executed=False, qualification_credit=False)
    # Static selection obligations remain even on an incapable host.
    for name, rows in plan["scopes"].items():
        pair, _, mode = name.split("/")
        for side in PAIRS[pair]:
            build = f"{pair}/{mode}/{side}"
            result["builds"][build] = dict(source=trees[side], flags=capture.MODES[mode])
        for uid, row in rows.items():
            side = row["key"][1]
            if row["key"][6] == "static":
                result["static"].append(uid)
                continue
            if missing:
                continue
            i = row["coordinates"]["launch"]
            process = plan["processes"][i]
            key = f"{pair}/{mode}/{i}"
            if key not in result["launches"]:
                result["launches"][key] = dict(build=f"{pair}/{mode}/{side}", process=i,
                    effective=_features(host["features"], process["mask"]), cases=[])
            result["launches"][key]["cases"].append(uid)
    return result


def capacity(plan, lanes):
    """Forecast per-stack shortfalls. Discovery allocations are not native receipts."""
    required = {uid: row["hosts"] for rows in plan["scopes"].values()
                for uid, row in rows.items() if row["key"][6] != "static"}
    groups = defaultdict(list)
    allocations = set()
    for lane, info in lanes.items():
        schedule = info["schedule"]
        require(schedule["allocation"] not in allocations, "repeated planning allocation")
        allocations.add(schedule["allocation"])
        cases = [uid for launch in schedule["launches"].values() for uid in launch["cases"]]
        eligible = not schedule["missing"]
        require(len(cases) == len(set(cases)) and set(cases) == (required.keys() if eligible else set()),
                "partial or duplicate planned assignment")
        group = groups[info["stack"]]
        if eligible:
            group.append(lane)
    return {stack: dict(eligible=eligible, held_host_cap=sorted(
                uid for uid, hosts in required.items() if hosts > len(eligible)))
            for stack, eligible in groups.items()}


def counts(plan):
    records, keys = Counter(), Counter()
    for rows in plan["scopes"].values():
        for row in rows.values():
            kind = row["key"][5]
            keys[kind] += 1
            records[kind] += row["count"]
    return dict(keys=dict(keys), records=dict(records))
