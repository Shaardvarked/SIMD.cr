"""Commissioned observer products and side-specific startup work offsets for the paired pilot."""

from pathlib import Path

import entry_products
from inventory import decode, digest, encode, require
import pilot_commission
import pilot_sources
import supplement_inputs

FILE = Path(__file__).with_name("pilot_products.json")
REFERENCE = "3c0950c6914228f8733b63529df83b43c5dac3c4107b314839f7d38a668a60f6"


def _commission(side):
    require(side in pilot_sources.SIDES, "unknown observer side")
    raw = FILE.read_bytes()
    require(digest(raw) == REFERENCE, "pilot product reference")
    data = decode(raw)
    require(data["original"] == entry_products.REFERENCE, "different H1 reference")
    return data


def reference(side):
    """Both sides use the same work IDs, instruction checks and numerical sources."""
    data = _commission(side)
    ref = entry_products.reference()
    ref["fixtures"].update({FILE.name: REFERENCE, pilot_sources.FIXTURE.name: pilot_sources.SHA})
    ref.update(side=side, build=data["build"], review=data["review"], commission=data["h1_commission"])
    if side == "pilot":
        pilot = data["pilot"]
        images = pilot["all_images"]
        pilot_commission.check_images(images, ref["all_images"])
        status = {mode: images["status/" + mode] for mode in ref["status_images"]}
        pairs = {
            mode: dict(plain=images["plain/" + mode], marked=images["companion/" + mode],
                       mapping=pilot["mapping"][mode])
            for mode in ref["path_pairs"]
        }
        ref.update({k: v for k, v in pilot.items() if k != "mapping"})
        ref.update(status_images=status, status_set=digest(encode(status)), path_pairs=pairs)
    require(ref["source"] == pilot_sources.SIDES[side], "observer source mismatch")
    return ref


def _check(ref):
    side = ref.get("side")
    require(encode(ref) == encode(reference(side)), "changed observer reference")
    return side


def build(folder, record, pins, side):
    ref = reference(side)
    entry_products.build(folder, record, pins, side=side)
    entry_products.check_products(folder, ref)


def verify(folder, ref, pins):
    side = _check(ref)
    trial = pilot_sources.fixture()["paths"] if side == "pilot" else None
    proof = entry_products.verify(folder, ref, pins, trial=trial)
    require(proof["commission"] == ref["commission"], "different commissioned observer proof")
    return proof


def check_numerical_inputs(mode, left, right):
    """Check the full M1 entry maps from both linked images before comparing the workloads."""
    expected = _commission("H1")["numerical_entries"].get(mode)
    common = dict(left, assignment=right["assignment"], image=right["image"])
    if expected is not None:
        actual = {"H1": left.get("entries"), "pilot": right.get("entries")}
        require(encode(actual) == encode(expected), "uncommissioned numerical entries " + mode)
        common["entries"] = right["entries"]
    require(encode(common) == encode(right), "different value inputs " + mode)


def bounds(side):
    """Apply only reviewed work instruction byte offsets. Assembly ordinals belong to the path fixture."""
    data = _commission(side)
    _, work = supplement_inputs.load()
    if side == "pilot":
        for mode, moves in data["moves"].items():
            for ident, (before, after) in moves.items():
                row = work[mode]["sites"][int(ident)]
                require(row["pc"] == before, "wrong H1 startup offset")
                row["pc"] = after
    return work


def bind_paths(root, ref):
    return entry_products.check_work(root, ref, bounds(_check(ref)))
