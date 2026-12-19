"""Project the frozen H1 COFF and recovery facts for hosted baseline jobs.

Gate B contains the full state vectors even for the detached scalar loops
absent from Gate A discovery. Check the two archives together before export.
Hosted jobs derive every vector from the newly linked consumer, then compare
digests. No private objects, instruction bytes or state vectors are exported.
"""
from copy import deepcopy
from functools import lru_cache
import lzma
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from inventory import decode, digest, encode, require
import layout
import pair_static_fixture as shared
import positions
import prerequisites
import production
import state_walk

PATH = Path(__file__).with_name("baseline-static.json.xz")
SHA256 = "3e2639a680883d5b6f46ba2f8860da9bc0eefed09eee46fb621d800efe9d8106"
PREFIX = "baseline/H1/23/"


def metadata(key, obj):
    base = obj["linked"]["start"]
    return digest(encode([key, obj["unwind"], [pc-base for pc in obj["exits"]],
                          [pc-base for pc in obj["late"]]]))


def generate(h1, gate_b):
    """Offline projection from original authenticated Gate A and B directories."""
    require(h1.is_dir() and gate_b.is_dir(), "original H1 and Gate B directories required")
    index, inventory = positions.index(h1, production.INVENTORY), production._inventory(h1)
    manifest = state_walk._archive(gate_b/"obligations/obligations.json.gz", prerequisites.OBLIGATIONS)
    tables = {}
    for mode, rows in inventory.items():
        key = PREFIX+mode
        item = index[key]
        discovery = item["dependencies"]["ledger"]
        root = h1/"static-23"/mode
        bodies = production._reference(root, rows)
        ledger = positions.load(h1, mode, index, rows)
        path = "linked/23-"+mode+"/predictions.json.gz"
        fixture = state_walk._archive(gate_b/path, manifest["sources"][path])
        require(fixture["checklist"] == item["sha256"] and fixture["mode"] == mode and
                fixture["role"] == "baseline" and fixture["side"] == "H1" and
                fixture["compiler"] == "23", "wrong linked H1 reference")
        # B omits a separate frame-depth column. The maximum reached depth
        # agrees with A for every discovered frame. Recheck this on export.
        refs = {name: dict(obj, start=obj["linked"]["start"],
                           depth=max(state[0] for state in obj["states"]))
                for name,obj in fixture["objects"].items()}
        state_walk.reconcile(refs, ledger, root/"discovery.json.gz", discovery, gate_b)
        facts = {}
        for name, ref in refs.items():
            uid, ob = ledger[name]
            facts[name] = dict(shared.project(bodies[name], ob, ref), metadata=metadata(uid, ref))
        fixed = dict(sha256=item["sha256"], dependencies=dict(ledger=discovery))
        tables[key] = dict(item=fixed, rows=rows, facts=facts)
    return lzma.compress(encode(dict(index=positions.INDEX, inventory=production.INVENTORY,
                                     obligations=prerequisites.OBLIGATIONS, tables=tables)))


@lru_cache(maxsize=1)
def _load(raw):
    require(digest(raw) == SHA256, "wrong H1 static fixture")
    data = decode(lzma.decompress(raw))
    require(data["index"] == positions.INDEX and data["inventory"] == production.INVENTORY and
            data["obligations"] == prerequisites.OBLIGATIONS and
            data["tables"].keys() == {PREFIX+m for m in layout.MODES}, "H1 static inventory")
    return data["tables"]


def _tables(path):
    if path.name == PATH.name:
        return _load(path.read_bytes())

    import pilot_static
    if path.name != pilot_static.PATH.name:
        return _load(path.read_bytes())
    original = _load(PATH.read_bytes())
    return pilot_static.overlay(path, original, PREFIX, SHA256)


def inventory(path):
    if not path.is_file():
        return positions.index(path, production.INVENTORY), production._inventory(path)
    tables = _tables(path)
    return ({k: deepcopy(t["item"]) for k,t in tables.items()},
            {m: deepcopy(tables[PREFIX+m]["rows"]) for m in layout.MODES})


def mode(path, label, item, rows):
    table = _tables(path)[PREFIX+label]
    require(table["item"] == item and table["rows"] == rows and table["facts"].keys() == rows.keys(),
            "changed H1 identity")
    return deepcopy(table["facts"])


def reconcile(predictions, facts, rows):
    """Return checked positions using the live walk's own case indices."""
    require(predictions.keys() == rows.keys() == facts.keys(), "H1 prediction scope")
    obligations = {}
    for name, pred in predictions.items():
        uid = rows[name]["link_key"]
        fact = facts[name]
        require(metadata(uid, pred) == fact["metadata"], "linked H1 metadata "+name)
        obligations[name] = uid, shared.obligation(fact, pred, name)
    for name, pred in predictions.items():
        pred["key"] = obligations[name][0]
    return obligations


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("h1", type=Path)
    parser.add_argument("gate_b", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    raw = generate(args.h1, args.gate_b)
    with args.output.open("xb") as output:
        output.write(raw)
    print(digest(raw), len(raw))
