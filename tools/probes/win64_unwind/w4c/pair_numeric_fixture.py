"""Export only the paired numerical inputs and commitments to the reviewed schedule."""
import json
import lzma
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(1, str(Path(__file__).resolve().parent.parent))
from inventory import decode, digest, encode, require

PATH = Path(__file__).with_name("paired-numeric.json.xz")
EXPECTED = "b9942f0c3495baaf5666f63cb89b0180a32941a826df56f5a57840310880463b"


def read(path):
    raw = path.read_bytes()
    require(digest(raw) == EXPECTED, "changed paired numeric fixture")
    return decode(lzma.decompress(raw))


def export(root):
    import positions
    import prerequisites as p
    import prerequisite_stream as wire

    plan = p.reconcile(root, positions.INDEX)
    table, thresholds = wire.oracle(root, plan["sources"])
    routes = p.selectors(root, plan["sources"])
    value = dict(index=positions.INDEX, plan=digest(encode(plan)), sources=plan["sources"],
                 routes=routes, thresholds=thresholds, oracle=table)
    return lzma.compress(encode(value))


if __name__ == "__main__":
    source, destination = map(Path, sys.argv[1:])
    data = export(source)
    with destination.open("xb") as stream:
        stream.write(data)
    print(digest(data))
