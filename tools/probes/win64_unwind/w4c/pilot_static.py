"""The four edited kernels' COFF and recovery projection for the matched pilot.

The Gate A keys remain join keys. Exact H1 state, field, branch, instruction and
metadata checks still apply to every other object, including the non-FMA sibling
and the detached scalar bodies. No observations enter the projections.
"""
from functools import lru_cache
import lzma
from pathlib import Path

from inventory import decode, digest, encode, require
import layout
from path_plan import PILOTS
import pilot_sources

PATH = Path(__file__).with_name("pilot-static.json.xz")
SHA256 = "3a307912f5db5c831a227cbcaeb0b5504a55d3098722c0ab4fec2f8e836e9c28"
INPUTS = "b2caae5a65be68d648c43e42b7035519b5f9c262055c52e28de42ab6c9330ffb"
EDITED = {name for name in layout.TARGETS if name.split("<", 1)[0].split("::")[-1] in PILOTS}


@lru_cache(maxsize=1)
def _changes(raw):
    require(digest(raw) == SHA256, "wrong pilot static fixture")
    data = decode(lzma.decompress(raw))
    require(data["trees"] == pilot_sources.SIDES and
            data["inputs"] == INPUTS and data["tables"].keys() == layout.MODES.keys() and
            len(EDITED) == 4 and all(table["changes"].keys() == EDITED for table in data["tables"].values()),
            "pilot static identities")
    return data


def overlay(path, base, prefix, expected):
    changes = _changes(path.read_bytes())
    require(changes["h1"] == expected, "wrong pilot baseline")
    tables = {}
    for mode, change in changes["tables"].items():
        key = prefix + mode
        origin = base[key]
        # Do not mutate the cached H1 tables or change MAP and obligation identities.
        updates = {name:row["fact"] for name,row in change["changes"].items()}
        facts = origin["facts"] | updates
        require(facts.keys() == origin["rows"].keys(), "pilot body inventory")
        meta = dict(source=pilot_sources.PILOT, fixture=SHA256, inputs=INPUTS, h1=origin["item"]["sha256"])
        item = dict(sha256=digest(encode([meta, mode, change])),
                    dependencies=dict(ledger=change["ledger"]), pilot=meta)
        tables[key] = dict(item=item, rows=origin["rows"], facts=facts)
    return tables


def scopes():
    """Use the entry IDs with the new code and case vectors for edited objects."""
    import entry_scope
    scope = entry_scope.scopes()
    for mode, change in _changes(PATH.read_bytes())["tables"].items():
        touched = set()
        for row in scope[mode].values():
            name, path, kind, group = row["key"][4:]
            if name not in EDITED:
                continue
            update = change["changes"][name]
            if (path,kind,group) == ("object","static","code"):
                row["expected"] = update["fact"]["body"]
            elif (path,kind,group) == ("recovery","synthetic","cases"):
                row.update(expected=update["fact"]["states"], count=update["count"])
            else:
                continue
            touched.add((name,kind))
        require(touched == {(n,k) for n in EDITED for k in ("static","synthetic")},
                "missing pilot recovery or COFF group")
    return scope
