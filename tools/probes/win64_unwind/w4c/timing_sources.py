"""Three timing inputs. The third is the original commissioned M1 pilot frozen in Git."""

from functools import lru_cache
import lzma
import re

import capture
from inventory import SOURCE, decode, digest, require
import pair_sources
import path_sites
import pilot_sources


COMMIT = "94eb32610116520cfac1f71e1057212fca404b9a"
FIXTURE = "800039eb5a7efbe85c64dc8dfae42c2c0815f25f6684d95509482be6749db573"
PRODUCTS = "e7cfe1ca72728c878caadcde2fc685031047d145e40db502c6f46d8d666e135d"
ORIGINAL = "6321ca62d602427a98c44f80dfee82acbf4da83f"
TREES = {**pilot_sources.SIDES, "original": ORIGINAL}


def modes(side):
    require(side in TREES, "unknown timing side")
    return ("M1",) if side == "original" else tuple(capture.MODES)


def _blob(git, name, expected):
    raw = git("cat-file", "blob", f"{COMMIT}:tools/probes/win64_unwind/w4c/{name}")
    require(digest(raw) == expected, "historical timing input " + name)
    return raw


@lru_cache(maxsize=1)
def history():
    # Use existing, reviewed blobs from the full checkout. The disposable bare
    # repository has no remotes and reads objects without replacement refs.
    with pair_sources.repository() as (git, _):
        old = decode(lzma.decompress(_blob(git, "pilot-commission.json.xz", FIXTURE)))
        images = decode(_blob(git, "timing_products.json", PRODUCTS))["images"]
    require(
        old["trees"] == {"H1": SOURCE, "pilot": ORIGINAL}
        and old["execution_authorized"] is old["qualification_credit"] is False
        and old["paths"]["sources"] == {k: digest(v) for k, v in path_sites.sources().items()},
        "original pilot scope",
    )
    return old, images


def original(parent=None):
    patch = history()[0]["patch"].encode()
    with pair_sources.repository() as (git, head):
        base = git("rev-parse", "--verify", head + ":src").decode().strip()
        require(base == SOURCE, "unexpected timing H1 source")
        git("read-tree", base)
        git("apply", "--cached", "-p2", "--whitespace=error", "-", data=patch)
        tree = git("write-tree").decode().strip()
        require(tree == ORIGINAL, "original timing source mismatch")
        if parent is not None:
            source = parent / "p-g/G/src"
            source.mkdir(parents=True)
            pair_sources._export(git, tree, [source])
    return tree


def matrix(images):
    require(
        images.keys() == TREES.keys()
        and all(row.keys() == set(modes(side)) for side, row in images.items()),
        "timing image matrix",
    )
    hashes = [v for row in images.values() for v in row.values()]
    require(
        all(type(v) is str and re.fullmatch("[0-9a-f]{64}", v) for v in hashes),
        "timing image digest",
    )
    require(len(set(hashes)) == len(hashes), "shared timing images")


def verify(images):
    matrix(images)
    _, prior = history()
    require(
        images["H1"] == prior["H1"] and images["original"] == {"M1": prior["pilot"]["M1"]},
        "historical timing observer drift",
    )
