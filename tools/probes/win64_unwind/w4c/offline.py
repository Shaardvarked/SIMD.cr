"""Extend a reviewed Linux controls aggregate with offline Gate C checks.

Supply the SHA-256 of the aggregate ZIP from an independent artifact record.
Read its four sibling ZIPs by the digests in the aggregate. The originating
W3 receipt replay belongs to that aggregate and its exact producer checkout.
No inputs in these archives are ever run as programs.
"""
import argparse
import gzip
import json
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

sys.path.insert(0, str(Path(__file__).resolve().parent))
import controls
import inventory as inv
from inventory import decode, digest, encode, require
import layout
import pair_sources
import prerequisites
import production
import positions
import validate


def read_review(path, expected):
    require(controls.sha(path) == expected, "unreviewed aggregate ZIP")
    with ZipFile(path) as z:
        require(z.namelist() == ["w4_layouts.json"] and z.infolist()[0].file_size <= 32*1024**2,
                "aggregate contents")
        review = decode(z.read("w4_layouts.json"))
    ctx = review["context"]
    require(ctx["repository"] == inv.REPOSITORY and ctx["source"] == inv.SOURCE
            and ctx["branch"] == inv.BRANCH and type(ctx["attempt"]) is int and ctx["attempt"] > 0
            and review["stage"] == "awaiting native layout review"
            and review["controls_approved"] is False and review["qualification_credit"] is False,
            "wrong discovery review")
    for key in ("observations", "reviews", "producers"):
        require(set(review[key]) == set(inv.LANES), "missing discovery lane")
    require(len({v["allocation"] for v in review["observations"].values()}) == len(inv.LANES),
            "reused allocation")
    controls.check_lanes(review["reviews"])
    return review


def producer_pins(ctx):
    """Historical assignments bind the entire manifest at the reviewed producer."""
    head = ctx["head"]
    require(re.fullmatch("[0-9a-f]{40}", head)
            and inv.git("rev-parse", "--verify", head+"^{tree}") == ctx["tree"]
            and inv.git("rev-parse", "--verify", head+":src") == inv.SOURCE,
            "wrong controls producer tree")
    path = controls.PINS.relative_to(inv.ROOT).as_posix()
    return json.loads(inv.git("cat-file", "blob", head+":"+path))


def authenticated_lane(folder, review, lane, tmp):
    ctx = review["context"]
    row = review["reviews"][lane]
    inventory = folder/f"w4-inventory-{lane}-{ctx['attempt']}.zip"
    record = inv.read_zip(inventory, review["producers"][lane], ctx, lane)
    pins = producer_pins(ctx)
    assignment = controls.admit(record, ctx, lane, pins)
    raw = encode(assignment)
    require(encode(record) == encode(review["observations"][lane])
            and raw == encode(row["assignment"]) and digest(raw) == row["producer"]["assignment"],
            "changed controls assignment")
    archive = folder/f"w4-controls-{lane}-{ctx['attempt']}.zip"
    dest = Path(tmp)/lane
    strict = Path(tmp)/"strict"
    proof = controls.unpack(archive, dest, row["producer"])
    require(proof == row["strict"] and (dest/"assignment.json").read_bytes() == raw,
            "changed strict receipt or assignment")
    validate.unpack(dest/"strict.zip", strict, proof["zip"], proof["listing"])
    links = controls.libraries.strict(pins, assignment["profile"], strict)
    fixtures = controls.fixtures(dest, record, assignment, replay=True,
                                 direct_plan=row["producer"]["direct_plan"])
    require(encode(fixtures) == encode(row["fixtures"]) == (dest/"fixtures.json").read_bytes(),
            "changed standalone evidence")
    layouts = layout.verify(dest/"layouts", stack=record["stack"])
    require(encode(layouts) == encode(row["layouts"]) and layouts["libraries"] == links,
            "changed layout or library")
    return dest/"layouts", layouts, record, assignment


def check_lane(folder, review, lane, h1):
    with TemporaryDirectory(prefix="w4-offline-") as tmp:
        root, layouts, _, _ = authenticated_lane(folder, review, lane, tmp)
        return production.verify(root, layouts, h1)


def prepare(archive, expected, h1, gate_b):
    review = read_review(archive, expected)
    trees = pair_sources.verify()
    plan = prerequisites.reconcile(gate_b, positions.INDEX)
    lanes = {}
    for lane in inv.LANES:
        mapping = check_lane(archive.parent, review, lane, h1)
        host = review["observations"][lane]
        assignments = prerequisites.schedule(plan, trees, host["cpu"], host["allocation"])
        lanes[lane] = dict(stack=digest(encode(host["stack"])), production=mapping,
                           schedule=assignments, missing_fp16=host["cpu"]["missing_fp16"])
    return dict(schema="w4-preparation-1", aggregate=expected, context=review["context"],
                trees=trees, prerequisites=plan, lanes=lanes, counts=prerequisites.counts(plan),
                capacity=prerequisites.capacity(plan, lanes),
                executed=False, qualification_credit=False, complete=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("archive", type=Path, help="reviewed w4-layouts-<attempt>.zip")
    parser.add_argument("--digest", required=True, help="SHA-256 of the reviewed ZIP")
    parser.add_argument("--h1", required=True, type=Path, help="frozen Gate A static directory")
    parser.add_argument("--gate-b", required=True, type=Path, help="frozen Gate B directory")
    parser.add_argument("--output", required=True, type=Path, help="new private .json.gz preparation file")
    args = parser.parse_args()
    result = prepare(args.archive, args.digest, args.h1, args.gate_b)
    packet = encode(result)
    with args.output.open("xb") as f:
        f.write(gzip.compress(packet, compresslevel=6, mtime=0))
    print("Offline only", digest(packet), result["counts"])
    for lane, row in result["lanes"].items():
        schedule = row["schedule"]
        print(lane, row["production"]["roles"], schedule["status"], len(schedule["launches"]),
              "planned launches, missing FP16", row["missing_fp16"])
    for stack, row in result["capacity"].items():
        print(stack, row["eligible"], "prerequisite shortfalls", len(row["held_host_cap"]))
    print("No execution or qualification credit")


if __name__ == "__main__":
    main()
