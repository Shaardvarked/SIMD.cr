"""Two Windows allocations, offline Linux readback. Never launch a W4 image."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parent))
import capture
import controls
import gate_archive
import gate_driver
import gate_jobs
import guards
import inventory as inv
import layout
import public_process
import commission_pairs
import commission_observers
import pilot_commission as pilot
from inventory import decode, digest, encode, require


def observer_campaign(message):
    tags = message.casefold()
    if "[w4-observers]" not in tags:
        return False
    require("[w4-build-only]" in tags and
            not any(tag in tags for tag in ("[w4-pair]", "[w4-baseline]", "[w4-diagnostic]")),
            "observers require a dedicated build-only push")
    return True


def timing_request(message):
    if "[w4-time-build]" not in message.casefold():
        return False
    require(message == "[w4-build-only] [w4-time-build]", "expected dedicated timing build")
    return True


def inspect_timing(root, record):
    import pilot_timing_build
    require({p.name for p in root.iterdir()} == {inv.MEMBER, "files.json", "timing"}, "timing build members")
    require((root/inv.MEMBER).read_bytes() == encode(record), "timing inventory mismatch")
    pilot.admit(record, json.loads(controls.PINS.read_bytes()))
    return dict(inventory=record, matched_profile=True, timing=pilot_timing_build.verify(root/"timing"))


def build(out, *, observers=False, paired=False, timing=False):
    """Only the CPU inventory helper executes. Keep DLLs and private schedules off the wire."""
    inv.collect(out)
    record = decode((out/inv.MEMBER).read_bytes())
    ctx = inv.actions_context()
    inv.validate(record, ctx, os.environ["GITHUB_JOB"])
    pins = json.loads(controls.PINS.read_bytes())
    require(record["stack"]["crystal_sha256"] in pins["crystal_imports"], "unknown Crystal installation")
    with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as stream:
        print("w4_inventory="+encode(record).decode().strip(), file=stream)
    if timing:
        import pilot_timing_build
        require(not (paired or observers), "mixed builds")
        pilot.admit(record, pins)
        pilot_timing_build.build(out/"timing")
    elif paired:
        require(observers, 'paired builds require observers')
        pilot.build(out,record,pins)
    elif observers:
        commission_observers.build(out, record, pins)
        public_process.commission(out/"observers", record)
        guards.commission(out/"guard")
    else:
        public_process.commission(out/"observers", record)
        commission_pairs.build(out/"pairs", record)
        # A private runtime directory selects the same helper sources as an H1 build.
        with TemporaryDirectory(prefix="w4-build-runtime-") as temp:
            runtime = Path(temp)
            capture.build(out/"layouts", runtime=runtime)
            require({p.name:controls.sha(p) for p in runtime.iterdir()} == pins["guard_runtime"],
                    "startup DLL drift")
    require(ctx == inv.actions_context(), "changed producer checkout")
    files = {p.relative_to(out).as_posix():controls.sha(p) for p in out.rglob("*") if p.is_file()}
    require(all(Path(name).suffix.lower() in {".json",".exe",".map",".obj",".rsp",".log"}
                for name in files), "unexpected build output")
    receipt = encode(files)
    (out/"files.json").write_bytes(receipt)
    with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as stream:
        print("w4_listing="+digest(receipt), file=stream)
    print("Build-only files", len(files), digest(receipt), flush=True)


def inspect(root, record, *, observers=False):
    families = {"status","paths","observers","guard"} if observers else {"observers","pairs","layouts"}
    require({p.name for p in root.iterdir()} == {inv.MEMBER, "files.json"} | families, "build members")
    require((root/inv.MEMBER).read_bytes() == encode(record), "changed inventory")
    pins = json.loads(controls.PINS.read_bytes())
    stack = record["stack"]
    profile = stack["image_version"]
    # A new hosted image can supply discovery data, never measurement permission.
    matched = pins["profiles"].get(profile, {}).get("stack") == stack
    if observers:
        require(stack["crystal_sha256"] in pins["crystal_imports"], "unknown observer compiler")
        review = commission_observers.inspect_build(root)
        products = {p.relative_to(root).as_posix(): controls.sha(p)
                    for family in families for p in (root/family).rglob("*") if p.is_file()}
        return dict(inventory=record, matched_profile=matched, products=products, **review)
    images = public_process.review_builds(root/"observers")
    print("Exact observer image sets", {k:digest(encode(v)) for k,v in images.items()}, flush=True)
    pairs = commission_pairs.review(root/"pairs", record)
    layouts = layout.verify(root/"layouts", stack=stack, baseline=True)
    libraries = layouts["libraries"]
    imports = pins["crystal_imports"][stack["crystal_sha256"]]
    require(all(libraries[k] == v for k,v in imports.items()) and
            all(proof["build"]["libraries"] == libraries for proof in pairs.values()),
            "inconsistent compiler or import libraries")
    return dict(inventory=record, matched_profile=matched, layouts=layouts,
                helpers=gate_driver.helper_fingerprint(layouts), pairs=pairs, **images)


def compare(reviews):
    first, repeat = (reviews[k] for k in inv.LANES)
    differences = []
    for field in ("stack","allocation"):
        equal = first["inventory"][field] == repeat["inventory"][field]
        if equal != (field == "stack"):
            differences.append(field)
    if "timing" in first or "timing" in repeat:
        if first["timing"] != repeat["timing"]:
            differences.append("timing executable hashes")
        return differences
    if "sides" in first or "sides" in repeat:
        return differences + pilot.differences(first,repeat)
    if "observer_images" in first or "observer_images" in repeat:
        for field in ("status_source","path_fixture","products"):
            if first[field] != repeat[field]:
                differences.append(field)
        left, right = first["observer_images"], repeat["observer_images"]
        return differences + [key for key in sorted(left.keys() | right.keys())
                              if left.get(key)!=right.get(key)]
    if first["layouts"]["libraries"] != repeat["layouts"]["libraries"]:
        differences.append("libraries")
    if first["helpers"] != repeat["helpers"]:
        differences.append("helpers")
    for field in ("public_images","value_images","pairs"):
        left, right = first[field], repeat[field]
        for key in sorted(left.keys() | right.keys()):
            if key not in left or key not in right:
                differences.append(field+"/"+key)
            elif field == "pairs":
                if left[key]["fingerprint"] != right[key]["fingerprint"]:
                    differences.append(field+"/"+key)
            elif left[key] != right[key]:
                differences.append(field+"/"+key)
    return differences


def replay(folder, ctx, outputs, *, observers=False, paired=False, timing=False):
    require(not timing or not (paired or observers), "mixed builds")
    require(not paired or observers,"paired builds require observers")
    require(set(outputs) == set(inv.LANES), "missing Windows producer")
    producers, reviews = {}, {}
    for lane in inv.LANES:
        row = outputs[lane]
        record = decode((row["w4_inventory"]+"\n").encode())
        inv.validate(record, ctx, lane)
        identity = gate_jobs.outcome(ctx, lane, "build", row)
        require(identity["conclusion"] == "success", "failed build job "+lane)
        producers[lane] = dict(**identity, outputs=row)
    for field in ("vm","job_id"):
        require(len({p[field] for p in producers.values()}) == 2, "reused "+field)
    require(len({row["artifact"] for row in outputs.values()}) == 2, "reused artifact")
    for lane,row in outputs.items():
        archive = folder/(lane+".zip")
        if not archive.exists():
            endpoint = "repos/"+inv.REPOSITORY+"/actions/artifacts/"+row["artifact"]+"/zip"
            with archive.open("xb") as target:
                subprocess.run(["gh","api","--hostname","github.com",endpoint],
                               stdout=target, check=True, timeout=180)
        with TemporaryDirectory(prefix="w4-build-review-") as tmp:
            root = Path(tmp)/"checked"
            gate_archive.extract(archive, root, row["digest"].removeprefix("sha256:"), row["w4_listing"])
            record = decode((row["w4_inventory"]+"\n").encode())
            if timing:
                reviews[lane] = inspect_timing(root, record)
            else:
                reviews[lane] = pilot.inspect(root, record) if paired else inspect(root, record, observers=observers)
            print(lane, record["stack"]["image_version"], record["cpu"]["features"],
                  "matched stack", reviews[lane]["matched_profile"], flush=True)
    schema = "w4-observer-build-2" if observers else "w4-build-only-1"
    if paired:
        schema = pilot.SCHEMA
    if timing:
        schema = "w4-timing-commission-1"
    return dict(schema=schema, context=ctx, producers=producers, reviews=reviews,
                differences=compare(reviews), executed=False, qualification_credit=False)


def main():
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("command", choices=("build","replay"))
    p.add_argument("out", type=Path)
    args = p.parse_args()
    # Both jobs verify the same checked-out HEAD against the workflow context.
    message = inv.git("log","-1","--format=%B","HEAD")
    timing = timing_request(message)
    paired = pilot.requested(message)
    observers = observer_campaign(message)
    if args.command == "build":
        build(args.out, observers=observers, paired=paired, timing=timing)
        return
    outputs = {lane:json.loads(os.environ[lane.upper()]) for lane in inv.LANES}
    args.out.mkdir()
    result = replay(args.out, inv.actions_context(), outputs, observers=observers, paired=paired, timing=timing)
    with (args.out/"review.json").open("xb") as stream:
        stream.write(encode(result))
    require(not result["differences"], "build differences "+str(result["differences"]))
    family = ("36 identical observer and guard images" if observers else
              "14 identical observer images, 28 matched pair fingerprints and matching startup helpers")
    if paired:
        family = "Matched both 78-file observer sets and 28 layout projections per VM"
    if timing:
        family = "Matched 15 timing executables per VM"
    print(family + ". Build evidence only. Gate C open.")


if __name__ == "__main__":
    main()
