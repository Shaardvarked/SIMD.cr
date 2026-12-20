"""Export the two pinned source trees without changing the checkout or its index."""

import lzma
from pathlib import Path

from inventory import SOURCE, decode, digest, require
import pair_sources
import path_sites

PILOT = "03cc3e2f096951c3c72514806f5827edf91faaba"
SIDES = {"H1": SOURCE, "pilot": PILOT}
REVIEW = "5131efc2398ae951b70fa56353e81b322f59f78fe5820a658c2c2f9f29d9b477"
FIXTURE = Path(__file__).with_name("pilot-commission.json.xz")
SHA = "ee1fe73b4e38f3a964da502b104b23c0e6372b6e355d251e5320758424bea358"


def fixture():
    raw = FIXTURE.read_bytes()
    require(digest(raw) == SHA, "unreviewed commissioning inputs")
    value = decode(lzma.decompress(raw))
    require(
        value["trees"] == SIDES
        and value["review_pairs"] == REVIEW
        and value["execution_authorized"] is value["qualification_credit"] is False,
        "pilot review scope",
    )
    paths = value["paths"]
    require(
        paths["sources"] == {k: digest(v) for k, v in path_sites.sources().items()}
        and paths["modes"].keys() == path_sites.MODES.keys(),
        "pilot path inputs",
    )
    return value


def _trees(git, head, patch):
    base = git("rev-parse", "--verify", head + ":src").decode().strip()
    require(base == SOURCE, "unexpected H1 source")
    git("read-tree", base)
    git("apply", "--cached", "-p2", "--whitespace=error", "-", data=patch)
    result = {"H1": base, "pilot": git("write-tree").decode().strip()}
    require(result == SIDES, "pilot source mismatch")
    return result


def verify():
    with pair_sources.repository() as (git, head):
        return _trees(git, head, fixture()["patch"].encode())


def export(parent, *, side):
    """Keep the historical relative build path on both sides. Each root must be new."""
    require(side in SIDES, "unknown pilot side")
    with pair_sources.repository() as (git, head):
        trees = _trees(git, head, fixture()["patch"].encode())
        source = parent / "p-g/G/src"
        source.mkdir(parents=True, exist_ok=False)
        pair_sources._export(git, trees[side], [source])
    return trees[side]
