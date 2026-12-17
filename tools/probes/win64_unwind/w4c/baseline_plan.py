"""Gate C assignments and independent pre-observation seals. No observer import."""
from collections import Counter
from pathlib import Path
import gzip
import json
import sys
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parent))
import baseline_observe
import baseline_static_fixture
import inventory as inv
import prerequisite_driver
import public_process
from inventory import digest, encode, require
import layout
import live_image
import numerical_plan
import offline
import pair_sources
import positions
import prerequisites
import recovery_plan as recovery


def manifest(gate_b):
    if gate_b.is_file():
        import baseline_inputs
        data = baseline_inputs.manifest(gate_b)
    else:
        raw = (gate_b/"obligations/obligations.json.gz").read_bytes()
        require(digest(raw) == prerequisites.OBLIGATIONS, "unreviewed obligations")
        data = json.loads(gzip.decompress(raw))
    require(data["index"] == positions.INDEX and
            data["key"] == "experiment side mode probe target path check_kind case_id".split(),
            "baseline inventory definition")
    scopes = {m:data["scopes"]["baseline/23/"+m] for m in layout.MODES}
    for mode, scope in scopes.items():
        for uid, v in scope.items():
            key = v["key"]
            require(len(key) == 8 and key[:4] == ["baseline","H1",mode,"half_float"] and
                    prerequisites._seal(key) == uid and type(v["count"]) is int and v["count"] > 0,
                    "baseline key or count")
    return scopes


def _names(word):
    return {k.lower() for i,k in enumerate(live_image.FLAGS) if word & (1 << i)}


def eligibility(case, words):
    raw, active = map(_names, words[case["mask"]])
    missing = set(case["needs"])-active
    missing.update("hardware-"+k for k in set(case["hardware"])-raw)
    missing.update("without-"+k for k in set(case["without"]) & active)
    return sorted(missing)


def assign(scopes, record, assignment):
    words = {m:live_image.features(record["cpu"],m) for m in live_image.MASKS}
    modes = {}
    for mode, scope in scopes.items():
        active, held = {}, {}
        counts = Counter()
        for uid,v in sorted(scope.items()):
            reason = eligibility(v,words)
            kind = v["key"][6]
            if reason:
                require(kind not in ("synthetic","static"), "hardware-dependent structural obligation")
                held[uid] = reason
            else:
                active[uid] = v["count"]
                counts[kind] += v["count"]
        modes[mode] = dict(assigned=active, held_host_cap=held, counts=dict(counts))
    return dict(schema="w4-baseline-assignment-1", control=digest(encode(assignment)),
                profile=assignment["profile"], stack=assignment["stack"], job=assignment["job"],
                context=assignment["context"], allocation=record["allocation"],
                inventory=digest(encode(record)), obligations=prerequisites.OBLIGATIONS,
                missing_fp16=record["cpu"]["missing_fp16"], modes=modes,
                features=[[m,*words[m]] for m in live_image.MASKS])


def _directory(out,replay):
    if not replay:
        out.mkdir()
    require(out.is_dir() and not out.is_symlink(), "seal directory")


def seal(out, root, layouts, h1, gate_b, scopes, assignment, replay=False):
    """Complete all seven modes before permitting even one recovery request."""
    _directory(out,replay)
    subject = recovery.save(out/"assignment.json",encode(assignment),replay)
    index, inventory = baseline_static_fixture.inventory(h1)
    modes = {}
    for mode in layout.MODES:
        pair = recovery.derive(root,layouts,h1,gate_b,mode,inventory[mode],index,subject)
        scope = scopes[mode]
        for role, (_,proof) in pair.items():
            targets = {v["key"][4] for v in scope.values() if v["key"][5:7] == ["object","static"]}
            require(targets == proof["objects"].keys(), "static baseline inventory "+role)
        row = recovery.seal_mode(out/mode,pair,scope,replay)
        modes[mode] = row
        print(assignment["job"], mode, row["seal"], row["positions"], flush=True)
    require({p.name for p in out.iterdir()} == set(layout.MODES)|{"assignment.json"}, "baseline modes")
    return dict(assignment=subject, layouts=digest(encode(layouts)), modes=modes)


def preflight(folder, images, gate_b, scopes, assignment, record):
    programs = baseline_observe.prepare(folder,images["modes"],gate_b,scopes,assignment)
    public = public_process.plan(gate_b,record)
    catalog = numerical_plan.load(gate_b)
    observer = (inv.ROOT/"tools/probes/win64_unwind/w4c/numeric_calls.cr").read_bytes()
    require(digest(observer.replace(b"\r\n",b"\n")) == catalog["observer"], "numerical observer source")
    numerical = {}
    for mode in layout.MODES:
        raw = gzip.decompress((folder/mode/"startup.json.gz").read_bytes())
        require(digest(raw) == images["modes"][mode]["predictions"]["startup"], "numerical image")
        numerical[mode] = numerical_plan.plan(catalog,scopes[mode],inv.decode(raw),assignment)
    return dict(images=images, programs=programs, public=public, numerical=numerical,
                missing_fp16=assignment["missing_fp16"], qualification_credit=False)


def rehearse(out, archive, expected, h1, gate_b, *, approved=None):
    """Read-only treatment of incoming PE and COFF files. No native results accepted."""
    review = offline.read_review(archive,expected)
    pins = offline.producer_pins(review["context"])
    scopes = manifest(gate_b)
    trees = pair_sources.verify()
    pairs = prerequisites.reconcile(gate_b,positions.INDEX)
    replay = approved is not None
    _directory(out,replay)
    if replay:
        require(digest((out/"plan.json").read_bytes()) == approved, "external rehearsal seal")
    lanes = {}
    for lane in inv.LANES:
        with TemporaryDirectory(prefix="w4-rehearsal-") as tmp:
            root, layouts, record, original = offline.authenticated_lane(archive.parent,review,lane,tmp)
            assignment = assign(scopes,record,original)
            row = seal(out/lane,root,layouts,h1,gate_b,scopes,assignment,replay)
            schedule = prerequisites.schedule(pairs,trees,record["cpu"],record["allocation"])
            row["prerequisites"] = digest(encode(schedule))
            planned = preflight(out/lane,row,gate_b,scopes,assignment,record)
            plans = {e:prerequisite_driver.plan(gate_b,record,e,pins=pins) for e in pair_sources.PAIRS}
            planned["pairs"] = {e:digest(encode(p)) for e,p in plans.items()}
            print(lane,"baseline children",sum(map(len,planned["programs"].values())),
                  "paired",[(e,len(p["cases"]),len(p["launches"])) for e,p in plans.items()],
                  "missing FP16",planned["missing_fp16"],flush=True)
            lanes[lane] = planned
    plan = dict(schema="w4-rehearsal-1", archive=expected, context=review["context"],
                controls_only=True, sources=trees, pairs=prerequisites.counts(pairs), lanes=lanes,
                executed=False, qualification_credit=False)
    result = recovery.save(out/"plan.json",encode(plan),replay)
    require({p.name for p in out.iterdir()} == set(inv.LANES)|{"plan.json"}, "rehearsal members")
    print("OFFLINE ONLY",result,flush=True)
    return result
