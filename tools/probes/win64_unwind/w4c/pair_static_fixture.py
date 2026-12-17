"""Project the reviewed Gate A pairs without publishing objects or state archives.

Only MAP lookup names are needed before we can verify each new COFF body's
full normalized identity. Linked states and the observation graph are derived
from the candidate and compared separately with the frozen reference digests.
"""
from copy import deepcopy
from functools import lru_cache
import lzma
from pathlib import Path
import sys
from typing import NamedTuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
from inventory import decode, digest, encode, require
import layout
from pair_sources import PAIRS
import production
import state_walk

PATH = Path(__file__).with_name("paired-static.json.xz")
SHA256 = "870281f879f266e49a7ad2ee3d92d6abd715159a8d4a6019469c310b93538e32"


def body_digest(body):
    refs = [[*ref[:-1], ref.content.hex() if isinstance(ref.content, bytes) else ref.content]
            for ref in body.refs]
    return digest(encode([body.name, body.storage, body.code.hex(), refs, body.unwind.hex()]))


def state_digest(record, base):
    # Only the PC column relocates. Preserve all other columns, including clean
    # cases, indices, traversal order, alias state, spills and unwind failures.
    relative = [[pc-base, *rest] for pc, *rest in record["cases"]]
    return digest(encode([record["depth"], relative, record["states"],
                          record["successors"], record["saves"]]))


def project(body, ledger, reference):
    names = sorted({(r.name, r.external) for r in body.refs if r.external or " " in r.name})
    return dict(body=body_digest(body), names=names, checks=ledger["checks"],
                projection=digest(encode(ledger["cases"])),
                states=state_digest(reference, reference["start"]))


def generate(root):
    """Offline only. Validate the original index and every transitive input."""
    import prerequisite_static as static
    require(root.is_dir(), "original Gate A directory required")
    tables = {}
    for experiment, sides in PAIRS.items():
        index, groups = static.inventory(root, experiment)
        for side in sides:
            prefix = experiment+"/"+side
            for label in layout.MODES:
                key = prefix+"/23/"+label
                rows, item = groups[side, label], index[key]
                refs = static._references(root, prefix, label, item, rows)
                bodies = production._reference(root/prefix/"static-23"/label, rows)
                require(bodies.keys() == rows.keys(), "incomplete pair references")
                facts = {name: project(body, *refs[name]) for name, body in bodies.items()}
                tables[key] = dict(item={"sha256":item["sha256"]}, rows=rows, facts=facts)
    return lzma.compress(encode(dict(index=static.INDEX, tables=tables)))


@lru_cache(maxsize=1)
def _load(raw, index):
    require(digest(raw) == SHA256, "wrong paired static fixture")
    data = decode(lzma.decompress(raw))
    expected = {f"{e}/{s}/23/{m}" for e in PAIRS for s in PAIRS[e] for m in layout.MODES}
    require(data["index"] == index and data["tables"].keys() == expected,
            "wrong paired static inventory")
    return data["tables"]


def inventory(path, index, experiment):
    tables = _load(path.read_bytes(), index)
    entries, groups = {}, {}
    for side in PAIRS[experiment]:
        for label in layout.MODES:
            key = f"{experiment}/{side}/23/{label}"
            entries[key] = tables[key]["item"].copy()
            groups[side, label] = deepcopy(tables[key]["rows"])
    return entries, groups


def mode(path, index, prefix, label, item, rows):
    table = _load(path.read_bytes(), index)[prefix+"/23/"+label]
    require(item == table["item"] and rows == table["rows"] and rows.keys() == table["facts"].keys(),
            "changed pair identity")
    return table["facts"]


class Lookup(NamedTuple):
    name: str
    external: bool


class Dependencies(NamedTuple):
    refs: tuple[Lookup, ...]


def dependencies(facts):
    """Only the spelling and external flag are consumed by _map and _objects."""
    return {name: Dependencies(tuple(Lookup(*row) for row in fact["names"]))
            for name, fact in facts.items()}


def authenticate(facts, symbols, exports):
    require(facts.keys() == symbols.keys(), "missing pair body")
    bodies = {}
    for name, symbol in symbols.items():
        body = production._body(symbol, exports)
        require(body_digest(body) == facts[name]["body"], "COFF differs from pair "+name)
        bodies[name] = body
    return bodies


def obligation(fact, prediction, name):
    cases = state_walk.projection(prediction)
    require(digest(encode(cases)) == fact["projection"] and
            state_digest(prediction, prediction["linked"]["start"]) == fact["states"],
            "pair prediction differs "+name)
    return dict(checks=fact["checks"], cases=cases)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    raw = generate(args.root)
    with args.output.open("xb") as output:
        output.write(raw)
    print(digest(raw), len(raw))
