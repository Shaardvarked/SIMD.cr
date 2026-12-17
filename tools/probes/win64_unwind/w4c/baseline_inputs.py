"""Export the H1 subset of Gate B for the hosted baseline and independent replay.

The private readers authenticate each original input before projection. The
hosted reader checks the complete reviewed projection before decompressing it.
No linked image, instruction bytes, archive path or source workspace is needed.
"""
from copy import deepcopy
from functools import lru_cache
import lzma
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from inventory import decode, digest, encode, require
from prerequisites import OBLIGATIONS
from positions import INDEX
from capture import MODES

PATH = Path(__file__).with_name("baseline-inputs.json.xz")
SHA256 = "02ed9ec85add891b31bae2aef81fb4e270847860e26aa4a124b43f79a5957ff9"


def _direct(data):
    # Keep the ordinal order and case fields. The old linked addresses, code
    # and work tables have no authority over the independently bound PE.
    fields = ("symbol", "name", "op", "driver_widths", "args", "required", "cases")
    return dict(identity=data["identity"], native=data["native"], seeds=data["seeds"],
                case_fields=data["case_fields"],
                targets={k:{f:v[f] for f in fields} for k,v in data["targets"].items()})


def export(root):
    """Run only in the private workspace with the complete original inputs."""
    import baseline_abi
    import baseline_plan
    import numerical_plan
    import public_process

    require(root.is_dir(), "original Gate B directory required")
    scopes = baseline_plan.manifest(root)
    manifest, table = public_process._frozen(root)
    cases = public_process.declaration(root, manifest)
    catalog = numerical_plan.load(root)
    require(table == catalog["table"], "inconsistent Gate B routes")
    # JSON object keys sort canonically, but stream insertion order is the
    # wire order. Carry it explicitly, including on a replay on another OS.
    catalog["streams"] = list(catalog["streams"].values())
    catalog["binaries"] = {k:v.hex() for k,v in catalog["binaries"].items()}
    selected = dict(index=manifest["index"], key=manifest["key"],
                    scopes={"baseline/23/"+m:scopes[m] for m in MODES})
    direct = {m:_direct(baseline_abi.inputs(root,m)) for m in MODES}
    return lzma.compress(encode(dict(obligations=OBLIGATIONS, manifest=selected,
                                     direct=direct, public=cases, numerical=catalog)))


@lru_cache(maxsize=1)
def _load(raw):
    # Key the cache by actual bytes, never by a path which could be replaced.
    require(digest(raw) == SHA256, "changed baseline inputs")
    data = decode(lzma.decompress(raw))
    manifest = data["manifest"]
    catalog = data["numerical"]
    require(data["obligations"] == OBLIGATIONS and manifest["index"] == INDEX and
            manifest["scopes"].keys() == {"baseline/23/"+m for m in MODES} and
            data["direct"].keys() == catalog["refs"].keys() == MODES.keys(),
            "wrong baseline inventory")
    streams = catalog["streams"]
    catalog["streams"] = {r["id"]:r for r in streams}
    require(len(catalog["streams"]) == len(streams) == catalog["checks"]["groups"],
            "baseline stream identity")
    catalog["binaries"] = {k:bytes.fromhex(v) for k,v in catalog["binaries"].items()}
    catalog["refs"] = {m:{n:(key,list(map(tuple,edges))) for n,(key,edges) in rows.items()}
                       for m,rows in catalog["refs"].items()}
    return data


def manifest(path):
    return deepcopy(_load(path.read_bytes())["manifest"])


def direct(path, mode):
    return deepcopy(_load(path.read_bytes())["direct"][mode])


def public(path):
    data = _load(path.read_bytes())
    return deepcopy((data["manifest"], data["numerical"]["table"], data["public"]))


def numerical(path):
    return deepcopy(_load(path.read_bytes())["numerical"])


if __name__ == "__main__":
    source, destination = map(Path, sys.argv[1:])
    data = export(source)
    with destination.open("xb") as stream:
        stream.write(data)
    print(digest(data), len(data))
