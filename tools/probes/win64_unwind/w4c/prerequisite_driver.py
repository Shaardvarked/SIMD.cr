"""H0/P and P/G are independent source, build, launch and grading domains.

The outer driver owns admission, controls, trusted archive transport and the
two-host coverage decision. These functions never issue qualification credit.
"""
import json
import os
from pathlib import Path, PureWindowsPath as Win
import sys
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parent))
import controls
import inventory as inv
import libraries
import pair_sources
import positions
import prerequisite_build as build
import prerequisite_observer as observer
import prerequisite_process as process
import prerequisite_static as static
import prerequisite_stream as wire
import prerequisites as p
from inventory import digest, encode, require


def _pins():
    return json.loads(controls.PINS.read_bytes())


def _scoped(data, trees, record, experiment):
    require(experiment in pair_sources.PAIRS, "unsupported prerequisite experiment")
    subset = dict(data, scopes={k:v for k,v in data["scopes"].items() if k.split("/")[0] == experiment})
    schedule = p.schedule(subset, trees, record["cpu"], record["allocation"])
    cases = {uid:r for scope in subset["scopes"].values() for uid,r in scope.items()}
    launches = {}
    for key, row in schedule["launches"].items():
        launches[key] = dict(row, process=data["processes"][row["process"]])
    assigned = [uid for row in launches.values() for uid in row["cases"]] + schedule["static"]
    held = sorted(set(cases)-set(assigned))
    require(len(set(assigned)) == len(assigned) and set(assigned) <= cases.keys()
            and bool(held) == bool(schedule["missing"]), "incomplete pair schedule")
    return dict(experiment=experiment, counts=p.counts(subset), cases=cases, held_host_cap=held,
                **dict(schedule, launches=launches))


def plan(gate_b, inventory, experiment, *, pins=None):
    """Reconstruct every obligation and feature mask before building a side."""
    if pins is None:
        pins = _pins()
    assignment = controls.admit(inventory, inventory["context"], inventory["job"], pins)
    data = p.reconcile(gate_b, positions.INDEX)
    scoped = _scoped(data, pair_sources.verify(), inventory, experiment)
    return dict(schema="w4-prerequisite-2", inventory=digest(encode(inventory)), context=inventory["context"],
                job=inventory["job"], profile=assignment["profile"], stack=assignment["stack"],
                runtime=pins["guard_runtime"], manifest=assignment["manifest"],
                cpu=inventory["cpu"], harness=build.harness(), gate_a=static.INDEX,
                gate_b=p.OBLIGATIONS, gate_b_companion=build.GATE_B, sources=data["sources"],
                status_table=wire.STATUS, **scoped)


def _text(image):
    # Trace helpers and indirect recording callbacks can be outside the sampled bodies.
    sections = [s for s in image.sections.values() if s.name == ".text" or s.flags & 0x20000000]
    require(len(sections) == 1, "pair executable section set")
    section, = sections
    require((section.name, section.rva, section.flags) == (".text", 0x1000, 0x60000020)
            and 0 < section.size <= len(section.data) and not any(section.data[section.size:]),
            "pair executable layout or padding")
    return digest(image.read(section.rva, section.size, code=True))


def _proof(folder, mode, side, stack, gate_a, experiment, index, rows):
    prefix = experiment+"/"+side
    entry = index[prefix+"/23/"+mode]
    path = folder/"ordinary"
    image, _, objects, ordinary = build.read(path, "ordinary", mode, stack)
    proof, kernels = static.ordinary(path, image, objects, mode, gate_a, prefix, entry, rows)
    path = folder/"companion"
    image, _, objects, companion = build.read(path, "companion", mode, stack)
    bodies = static.companion_kernels(path, image, mode, rows, kernels)
    witness = dict(observer.verify(path, image, objects, side), text=_text(image))
    return dict(mode=mode, experiment=experiment, side=side, source=pair_sources.TREES[side],
                ordinary=ordinary, companion=companion, production=proof, observer=witness, kernels=bodies)


def _validate_builds(assignment, proofs, pins, strict_links):
    require(proofs.keys() == assignment["builds"].keys(), "missing pair build")
    profile = assignment["profile"]
    imports = libraries.approved(pins, profile)
    caches, images, links, sources = set(), {}, {}, set()
    missing = []
    for key, proof in proofs.items():
        experiment, mode, side = key.split("/")
        require((proof["experiment"],proof["mode"],proof["side"],proof["source"]) ==
                (experiment,mode,side,assignment["builds"][key]["source"]), "pair build identity")
        for role in ("ordinary","companion"):
            item = proof[role]
            source = Win(item["source_root"])
            sources.add(source.parent)
            require(source.is_absolute() and source.parts[-2:] == (experiment, side)
                    and len(sources) == 1, "pair source workspace")
            cache = Win(item["cache"]).parent
            require(cache not in caches, "pair cache reuse")
            caches.add(cache)
            require(images.setdefault(item["image"], (side,role)) == (side,role), "pair image reuse")
            for name, sha in item["libraries"].items():
                require(links.setdefault(name,sha) == sha, "different pair library")
            require(all(item["libraries"].get(name) == sha for name,sha in imports.items()),
                    "wrong pair import libraries")
        # New diagnostics include compiler-specific exception landing paths,
        # guard ladders and dispatch sinks. Unreviewed layouts can be archived
        # for inspection but cannot supply runtime permission or a route proof.
        stack = pins["profiles"][profile]
        if (stack.get("prerequisite_observers", {}).get(key) != proof["observer"]["fingerprint"]
                or stack.get("prerequisite_text", {}).get(key) != proof["observer"]["text"]):
            missing.append(key)
    require(links == strict_links, "pair libraries differ from strict controls")
    return sorted(missing)


def _save(path, value, collect):
    data = encode(value)
    if collect:
        with path.open("xb") as f:
            f.write(data)
    require(path.read_bytes() == data, "changed pair "+path.name)


def _run(out, gate_b, inventory, experiment, gate_a, links, collect):
    assignment = plan(gate_b, inventory, experiment)
    pins = _pins()
    require(digest(encode(pins)) == assignment["manifest"], "changed pair manifest")
    gate_a = gate_a if gate_a is not None else gate_b.parents[1]/"w4-gate-a-20261215"
    index, rows = static.inventory(gate_a, experiment)
    reference = wire.oracle(gate_b, assignment["sources"])
    selectors = p.selectors(gate_b, assignment["sources"])
    if collect:
        require(sys.platform == "win32" and os.environ.get("GITHUB_JOB") == assignment["job"]
                and inv.actions_context() == assignment["context"], "pair producer context")
        libraries.preflight(pins, assignment["profile"])
        out.mkdir(parents=True)
    require(not out.is_symlink() and not any(f.is_symlink() for f in out.rglob("*")), "pair symlink")
    _save(out/"assignment.json", assignment, collect)
    with TemporaryDirectory(prefix="w4-prerequisite-") as tmp:
        parent = Path(tmp).resolve()
        prepared = parent/"run" if collect else None
        pair_sources.exports(parent)
        sources = {side:build.install(parent/experiment/side, assignment["harness"], selectors[side])
                   for side in pair_sources.PAIRS[experiment]}
        if collect:
            for key in assignment["builds"]:
                _, mode, side = key.split("/")
                build.build(out/"builds"/key, sources[side], mode, inventory["stack"],
                            prepared/key, assignment["runtime"])
        proofs = {}
        for key in assignment["builds"]:
            _, mode, side = key.split("/")
            proofs[key] = _proof(out/"builds"/key, mode, side, inventory["stack"], gate_a, experiment,
                                 index, rows[side,mode])
        missing = _validate_builds(assignment, proofs, pins, links)
        _save(out/"builds.json", proofs, collect)
        require(not missing, "unreviewed paired observer layouts "+str(missing))
        observations = process.run(out, assignment, proofs, reference, prepared=prepared)
    result = dict(assignment=digest(encode(assignment)), builds=digest(encode(proofs)),
                  experiment=experiment, static=assignment["static"], held_host_cap=assignment["held_host_cap"],
                  observations=observations, executed=bool(observations), qualification_credit=False)
    _save(out/"results.json", result, collect)
    expected = {out/name for name in ("assignment.json","builds.json","launches.json","results.json")}
    for key in proofs:
        for role in ("ordinary","companion"):
            expected.update(f for f in (out/"builds"/key/role).rglob("*") if f.is_file())
    for key in observations:
        expected.update(out/"processes"/key/name for name in ("process.json","stream.gz"))
    require({f for f in out.rglob("*") if f.is_file()} == expected, "pair archive membership")
    return result


def collect(out, gate_b, inventory, experiment, *, gate_a=None, links=None):
    return _run(out, gate_b, inventory, experiment, gate_a, links, True)


def replay(out, gate_b, inventory, experiment, *, gate_a=None, links=None):
    return _run(out, gate_b, inventory, experiment, gate_a, links, False)
