"""W4 controls commissioning. W3 strict recovery runs independently.
Only isolated fixtures are executed for W4. H1 images are held for review.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess
import sys
from zipfile import ZipFile, ZIP_DEFLATED

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import inventory as inv
import libraries
from inventory import decode, digest, encode, require

PINS = HERE / "w4_manifest.json"
PROBE = HERE.parent
MAX_BYTES = 1024 ** 3
MODES = ("S1", "S2", "S3", "S4", "M1", "M2", "M3")


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def admit(record, ctx, lane, pins):
    inv.validate(record, ctx, lane)
    require(pins["source"] == inv.SOURCE and pins["stage"] == "isolated-controls-and-layouts"
            and pins["lanes"] == list(inv.LANES), "unexpected controls assignment")
    version = record["stack"]["image_version"]
    require(version in pins["profiles"], "unreviewed Windows stack " + version)
    profile = pins["profiles"][version]
    inv.stack.validate(profile["stack"])
    drift = sorted(k for k, v in record["stack"].items() if profile["stack"][k] != v)
    require(not drift, "unreviewed Windows stack " + str(drift))
    require(not {"W2_LANE", "W3_SIDE"} & os.environ.keys(), "unexpected paired environment")
    return dict(schema="w4-controls-layout-3", context=ctx, job=lane,
                profile=version, stack=digest(encode(profile["stack"])),
                crystal_imports=libraries.approved(pins, version),
                inventory=digest(encode(record)), manifest=digest(encode(pins)),
                allocation=record["allocation"], strict=dict(codegen=215, adjacent=17, distances=26),
                layouts=[f"{role}/{mode}" for role in ("ordinary", "startup") for mode in MODES],
                standalone={"frames": {"calibration":290, "legacy":41, "seeds":2,
                                       "masks":["plain","masked"]},
                            "direct":{"sequences":104, "calls_per_sequence":16, "echoes":64,
                                      "aliases":32, "status":1},
                            "guards":{"boundaries":["start","end"], "exit":86}},
                h1_execution=False)


def python(script, *args, capture=False, env=None):
    return subprocess.run([sys.executable, "-I", "-B", str(script), *args],
                          cwd=inv.ROOT, env=env, check=True, stdout=subprocess.PIPE if capture else None,
                          text=True).stdout


def strict(out, archive):
    python(PROBE / "w1c_shell.py")
    python(inv.ROOT / "tools/elementwise/check_win64_unwind.py", out, "--native", "--ci-default-gate")
    validator = PROBE / "validate.py"
    python(validator, out, "--expect", "strict")
    line = python(validator, out, "--index", capture=True).strip()
    require(line == "files_sha256=" + sha(out / "files.json"), "strict listing")
    with ZipFile(archive, "x", compression=ZIP_DEFLATED) as z:
        for path in sorted(out.rglob("*")):
            if path.is_file() and path.name.endswith((".json", ".json.gz")):
                z.write(path, path.relative_to(out).as_posix())
    return dict(zip=sha(archive), listing=sha(out / "files.json"))


def check_counts(expected, results):
    require(set(results) == set(expected), "missing fixture group")
    frame = results["frames"]
    direct = results["direct"]
    guard = results["guards"]["calibrations"]
    require(encode(dict(calibration=frame["states"]["calibration"], legacy=frame["states"]["legacy"],
                        seeds=frame["seeds"], masks=frame["masks"])) == encode(expected["frames"])
            and frame["launches"] == 4 and frame["isolated_fields"] == 20, "frame control counts")
    workload = expected["direct"]
    require(all(direct[key] == workload[key] for key in ("sequences","status","echoes","aliases"))
            and direct["calls"] == workload["sequences"] * workload["calls_per_sequence"],
            "direct control counts")
    require([item["boundary"] for item in guard] == expected["guards"]["boundaries"]
            and all(item["exit"] == expected["guards"]["exit"] for item in guard),
            "guard control counts")


def fixtures(dest, record, assignment, *, replay, direct_plan=None, guard_image=None):
    """Separate processes. Each verifier must reconstruct its own exact assignment."""
    import frames
    import direct
    import guards
    args = (digest(encode(assignment)), record["cpu"])
    if replay:
        require(isinstance(direct_plan, str) and re.fullmatch("[0-9a-f]{64}", direct_plan),
                "missing direct preflight output")
        args += (direct_plan,)
    tests = ((frames, ()), (direct, args), (guards, (record["cpu"],)))
    results = {}
    errors = []
    for module, args in tests:
        name = module.__name__
        folder = dest / name
        print("Verifying" if replay else "Running", name, flush=True)
        try:
            check = module.verify if replay else module.run
            if module is guards and guard_image is not None:
                require(not replay, "unexpected guard build on replay")
                results[name] = check(folder, *args, expected_image=guard_image)
            else:
                results[name] = check(folder, *args)
            require(isinstance(results[name], dict) and results[name], "empty control group")
        except (OSError, ValueError, subprocess.SubprocessError) as error:
            errors.append(error)
    if errors:
        raise ExceptionGroup("standalone control failures", errors)
    check_counts(assignment["standalone"], results)
    return results


def collect(dest, inventory, *, runtime=None, strict_dir=None, guard_image=None, source=None):
    from capture import HARNESS, build
    ctx = inv.actions_context()
    lane = os.environ["GITHUB_JOB"]
    record = decode((inventory / inv.MEMBER).read_bytes())
    pins = json.loads(PINS.read_bytes())
    assignment = admit(record, ctx, lane, pins)
    dest.mkdir()
    (dest / "assignment.json").write_bytes(encode(assignment))
    assignment_id = digest(encode(assignment))
    with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as out:
        print("assignment=" + assignment_id, file=out)
    print("Assigned before controls", lane, assignment_id, flush=True)
    libraries.preflight(pins, assignment["profile"])
    strict_dir = strict_dir or dest.parent / "w3-strict"
    proof = strict(strict_dir, dest / "strict.zip")
    links = libraries.strict(pins, assignment["profile"], strict_dir)
    print("Independent strict inventory passed", proof, flush=True)
    failures = []
    try:
        extra = {} if guard_image is None else {"guard_image":guard_image}
        groups = fixtures(dest, record, assignment, replay=False, **extra)
        (dest / "fixtures.json").write_bytes(encode(groups))
    except (ExceptionGroup, ValueError) as error:
        failures.append(error)
    # Compilation remains useful after an isolated fixture failure. The H1
    # images are data only. Never seal a success if either step failed.
    try:
        if runtime is None:
            build(dest / "layouts")
        else:
            require(not failures, "controls failed before baseline build")
            build(dest / "layouts",runtime=runtime,source=source or HARNESS)
        libraries.layouts(links, dest / "layouts")
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        failures.append(error)
    if failures:
        raise ExceptionGroup("controls or layout capture failed", failures)
    require(ctx == inv.actions_context(), "producer checkout changed")
    files = {p.relative_to(dest).as_posix(): sha(p) for p in sorted(dest.rglob("*")) if p.is_file()}
    raw = encode(dict(strict=proof, files=files))
    (dest / "files.json").write_bytes(raw)
    with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as out:
        print("controls_listing=" + digest(raw), file=out)
    print("Standalone controls passed. W4 layouts for review only", len(files), digest(raw))
    return links


def unpack(archive, target, expected):
    require(0 < archive.stat().st_size <= MAX_BYTES and
            sha(archive) == expected["digest"].removeprefix("sha256:"), "control archive digest")
    target.mkdir()
    with ZipFile(archive) as z:
        entries = z.infolist()
        members = [i for i in entries if not i.is_dir()]
        directories = {p.as_posix() + "/" for i in members for p in PurePosixPath(i.filename).parents
                       if p.parts}
        require(len(entries) == len(set(z.namelist())) and
                all(i.file_size == 0 and i.filename in directories for i in entries if i.is_dir()),
                "unexpected directory entry")
        require(0 < len(entries) <= 12000 and sum(i.file_size for i in members) <= MAX_BYTES
                and all((i.external_attr >> 28) in (0, 8) and i.file_size > 0 for i in members),
                "unexpected archive sizes or types")
        names = {i.filename for i in members}
        require(len(names) == len(members) and {"files.json","strict.zip","assignment.json","fixtures.json"} <= names,
                "duplicate or missing controls")
        raw = z.read("files.json")
        require(digest(raw) == expected["listing"], "control listing digest")
        listing = decode(raw)
        require(set(listing) == {"files", "strict"} and set(listing["files"]) == names - {"files.json"},
                "control member set")
        for name, signature in listing["files"].items():
            p = PurePosixPath(name)
            require(name in ("strict.zip", "assignment.json", "fixtures.json") or (
                re.fullmatch(r"(?:layouts|frames|direct|guards)/[A-Za-z0-9_./-]+",name) and p.as_posix()==name
                and ".." not in p.parts), "unexpected control member")
            out = target / p
            out.parent.mkdir(parents=True, exist_ok=True)
            with z.open(name) as source, out.open("xb") as dest:
                shutil.copyfileobj(source,dest)
            require(sha(out) == signature, "control file digest")
    return listing["strict"]


def check_lanes(reviews):
    """A fresh launch per job, one set of link inputs per approved stack."""
    by_stack = {}
    challenges, streams = set(), set()
    for row in reviews.values():
        stack = row["assignment"]["stack"]
        links = row["layouts"]["libraries"]
        require(by_stack.setdefault(stack, links) == links, "same-stack library drift")
        direct = row["fixtures"]["direct"]
        challenge, stream = direct["challenge"], direct["process"]["result"]
        require(challenge not in challenges and stream not in streams, "reused direct launch or stream")
        challenges.add(challenge)
        streams.add(stream)


def replay(root, outputs, ctx):
    from layout import verify
    require(set(outputs) == set(inv.LANES), "missing controls allocation")
    roles = ("inventory", "controls")
    require(all(set(row)==set(roles) for row in outputs.values()), "unexpected controls role")
    ids = [v[k]["artifact"] for v in outputs.values() for k in roles]
    require(len(set(ids)) == 4 and all(re.fullmatch("[1-9][0-9]*", i) for i in ids),
            "artifact identity reused or missing")
    result = inv.compare(root, {lane: row["inventory"] for lane, row in outputs.items()}, ctx)
    # Each record is a separate experiment. Never union coverage across stacks.
    pins = json.loads(PINS.read_bytes())
    profiles = {}
    reviews = {}
    for lane in inv.LANES:
        record = result["observations"][lane]
        assignment = admit(record, ctx, lane, pins)
        require(digest(encode(assignment)) == outputs[lane]["controls"]["assignment"],
                "wrong pre-observation assignment")
        profiles.setdefault(assignment["stack"], []).append(lane)
        dest = root / lane
        proof = unpack(root / (lane + "-controls.zip"), dest, outputs[lane]["controls"])
        require((dest / "assignment.json").read_bytes() == encode(assignment), "wrong assignment")
        python(PROBE / "validate.py", root / ("review-" + lane), "--archive", dest / "strict.zip",
               "--expect", "strict", "--digest", proof["zip"], "--listing", proof["listing"],
               "--job", lane)
        stack = record["stack"]
        links = libraries.strict(pins, assignment["profile"], root / ("review-" + lane))
        groups = fixtures(dest, record, assignment, replay=True,
                          direct_plan=outputs[lane]["controls"].get("direct_plan"))
        require(encode(groups) == (dest / "fixtures.json").read_bytes(), "standalone controls drift")
        layouts = verify(dest / "layouts", stack=stack)
        require(layouts["libraries"] == links, "W4 and strict library identities differ")
        require(set(layouts["images"]) == set(assignment["layouts"]), "missing native build")
        reviews[lane] = dict(assignment=assignment, producer=outputs[lane]["controls"],
                             strict=proof, fixtures=groups, layouts=layouts)
    check_lanes(reviews)
    require((len(profiles)>1) == bool(result["stack_differences"]), "profile grouping")
    result.update(stage="awaiting native layout review", reviews=reviews,
                  separate_experiments=profiles, qualification_credit=False)
    print("Separate discovery experiments by exact stack", profiles)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("action", choices=["collect","replay"])
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    if args.action == "collect":
        collect(args.folder, args.folder.parent / "w4-inventory")
        return
    require(os.environ["GITHUB_JOB"] == "aggregate", "unexpected controls replay job")
    outputs = {}
    for lane in inv.LANES:
        row = json.loads(os.environ[lane.upper()])
        outputs[lane] = {role:{key:row[prefix+key] for key in ("listing", "artifact", "digest")}
                         for role,prefix in (("inventory", ""), ("controls", "controls_"))}
        for name in ("assignment", "direct_plan"):
            outputs[lane]["controls"][name] = row[name]
    result = replay(args.folder, outputs, inv.actions_context())
    with (args.folder / "w4_layouts.json").open("xb") as stream:
        stream.write(encode(result))
    print("W3 strict replay complete. W4 layouts captured for review. Standalone controls replayed. H1 execution remains disabled.")


if __name__ == "__main__":
    main()
