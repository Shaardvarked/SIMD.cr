"""Export the two pinned source trees without changing the checkout or its index."""

import lzma
from pathlib import Path

from inventory import SOURCE, decode, digest, require
import pair_sources
import path_sites

PILOT = "6321ca62d602427a98c44f80dfee82acbf4da83f"
SIDES = {"H1": SOURCE, "pilot": PILOT}
REVIEW = "adcf4823a0c436610ab7d0bf99fb2a22e84085f2d907242667373bef84adbf67"
FIXTURE = Path(__file__).with_name("pilot-commission.json.xz")
SHA = "800039eb5a7efbe85c64dc8dfae42c2c0815f25f6684d95509482be6749db573"


class SourcePair:
    """Pin a build separately while the previous measurement inputs remain immutable."""

    def __init__(self, pilot, review, fixture, sha):
        self.PILOT = pilot
        self.SIDES = {"H1": SOURCE, "pilot": pilot}
        self.REVIEW = review
        self.FIXTURE = fixture
        self.SHA = sha

    def fixture(self):
        raw = self.FIXTURE.read_bytes()
        require(digest(raw) == self.SHA, "unreviewed commissioning inputs")
        value = decode(lzma.decompress(raw))
        require(
            value["trees"] == self.SIDES
            and value["review_pairs"] == self.REVIEW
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

    def _trees(self, git, head, patch):
        base = git("rev-parse", "--verify", head + ":src").decode().strip()
        require(base == SOURCE, "unexpected H1 source")
        git("read-tree", base)
        git("apply", "--cached", "-p2", "--whitespace=error", "-", data=patch)
        result = {"H1": base, "pilot": git("write-tree").decode().strip()}
        require(result == self.SIDES, "pilot source mismatch")
        return result

    def verify(self):
        with pair_sources.repository() as (git, head):
            return self._trees(git, head, self.fixture()["patch"].encode())

    def export(self, parent, *, side):
        """Keep the historical relative build path on both sides. Each root must be new."""
        require(side in self.SIDES, "unknown pilot side")
        with pair_sources.repository() as (git, head):
            trees = self._trees(git, head, self.fixture()["patch"].encode())
            source = parent / "p-g/G/src"
            source.mkdir(parents=True, exist_ok=False)
            pair_sources._export(git, trees[side], [source])
        return trees[side]


# Execution readers still bind the previously commissioned products.
current = SourcePair(PILOT, REVIEW, FIXTURE, SHA)
fixture = current.fixture
verify = current.verify
export = current.export

commissioning = SourcePair(
    "03cc3e2f096951c3c72514806f5827edf91faaba",
    "5131efc2398ae951b70fa56353e81b322f59f78fe5820a658c2c2f9f29d9b477",
    Path(__file__).with_name("pilot-candidate.json.xz"),
    "ee1fe73b4e38f3a964da502b104b23c0e6372b6e355d251e5320758424bea358",
)
