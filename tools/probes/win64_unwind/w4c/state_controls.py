"""Rehearse the R7 H0 clean-state controls on the private commissioning fixture.

Usage: python -IB state_controls.py H0_STATIC_23_S1 GATE_B_ROOT
All PE files are inputs to the reader. Never launch this LLD fixture.
"""
from copy import deepcopy
import gzip
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parent))
import state_walk
from inventory import digest, encode, require
from w1a_binary import Image, PublicMap
from w1b_graph import Graph, catalog


PINS = {
    "probe.obj": "086772680b48c312f8d843ac6cfddb47a2cf90bd6bc6d0d235b98a85d483d92f",
    "pilot.fixture": "84766ffbef72e6bdfa2e3044b5539232833e5889e61e7b78f3fb111c16e092d8",
    "pilot.map": "cb347ed3f6eca33ed722128ea3ffe0e3fb4910e8dd64edcce95cbd61ef508922",
    "discovery.json.gz": "6bc4fc60316e8bd1369b17ae7a9d1785d013064a92eb44c9c126fe3822f79b1d",
}


def _derive(folder, root):
    obj = folder/"probe.obj"
    image_path = root/"linked/h0/pilot.fixture"
    map_path = image_path.with_suffix(".map")
    for path in (obj, image_path, map_path):
        require(digest(path.read_bytes()) == PINS[path.name], "H0 fixture drift "+path.name)
    image = Image(image_path)
    public = PublicMap(map_path, image, include_static=True)
    index, _ = catalog([obj])
    name, = [n for n in index if "::fp16_from_f32_avx512<" in n]
    sym = index[name]
    g = Graph(sym)
    sites = []
    for pc in g.calls.keys() | g.tails.keys():
        field, dest = g.relocations[pc]
        sites.append(dict(field=field-g.start, rva=public.public_row(dest.name)[0], kind="external_code"))
    row = dict(start=public.address(sym), length=g.end-g.start, sites=sites)
    return name, state_walk.derive(image, {name:sym}, {name:row}, {})[name]


def _drop(row, index):
    row["cases"].pop(index)
    row["successors"].pop(index)
    row["successors"] = [[j - (j > index) for j in edges if j != index] for edges in row["successors"]]


def check(folder, gate_b):
    name, prediction = _derive(folder, gate_b)
    archive = state_walk._archive(folder/"discovery.json.gz", PINS["discovery.json.gz"])
    body = archive["bodies"][name]
    target = body["start"]+1632
    selected = [i for i,r in enumerate(body["cases"]) if r[0] == target and not r[-1]]
    require(len(selected) == 3 and len({body["cases"][i][2] for i in selected}) == 3
            and all(pc != prediction["linked"]["start"]+1633 for pc,_ in prediction["code"]),
            "unexpected H0 control positions")

    with TemporaryDirectory(prefix="w4-h0-states-") as tmp:
        path = Path(tmp)/"case.json.gz"

        def verify(row):
            raw = gzip.compress(encode(row), mtime=0)
            path.write_bytes(raw)
            state_walk.compare(prediction, state_walk._archive(path, digest(raw)), body["start"], name)

        verify(body)
        print("H0 LLVM 23 S1", name, "cases", len(prediction["cases"]), "clean states at +1632",
              [body["cases"][i][2] for i in selected])
        for change in ("shift-clean", "drop-clean", "drop-cold", "wrong-register", "cut-edge"):
            altered = deepcopy(body)
            rows = altered["cases"]
            if change == "shift-clean":
                for i in selected:
                    rows[i][0] += 1
            elif change == "drop-clean":
                _drop(altered, selected[0])
            elif change == "drop-cold":
                _drop(altered, next(i for i,r in enumerate(rows) if r[1] == "noreturn"))
            elif change == "wrong-register":
                fields = next(r[-1] for r in rows if r[-1])
                fields[-1] = next(f for f in ("r12", "r13", "xmm6") if f not in fields)
            else:
                next(e for e in altered["successors"] if len(e) > 1).pop()
            try:
                verify(altered)
            except ValueError as error:
                key = "successors" if change == "cut-edge" else "cases"
                require(str(error) == "recovery "+key+" mismatch "+name, "unexpected H0 rejection")
                print("rejected", change, str(error))
            else:
                raise ValueError("H0 accepted "+change)
        verify(body)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    check(Path(sys.argv[1]), Path(sys.argv[2]))
