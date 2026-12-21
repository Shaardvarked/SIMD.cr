"""Offline Gate D cost schedule and wire format. There is no executable launcher.

A future supervisor must approve and independently verify both sets of cost
images, their code correspondence, the VM and stack, and the preflight seal.
No product from the correctness campaign authorizes running this observer.
"""

from dataclasses import dataclass
from functools import lru_cache
import json
from pathlib import Path
import re
from struct import pack

import baseline_inputs
import capture
from controls import PINS
from inventory import digest, encode, require
from live_image import features
import numerical_plan
from numerical_vectors import vectors
from pair_campaign import PROFILE
from path_observer import _narrow_grid, _sample
from path_plan import PILOTS, SIBLING
import pilot_sources
import timing_sources
import path_sites
from public_observer import select


PAIRS = 20
BASE = (4, 8, 16, 32, 64, 1024)
WIDE = (9, 17, 23, 24, 25, 31, 33, 527)
DOT = (7, 9, 63, 65, 72, 73, 80, 81, 88, 89, 129)
SIDES = tuple(pilot_sources.SIDES)
OBSERVER = Path(__file__).with_suffix(".cr")
KERNELS = (*PILOTS, SIBLING, "fp16_from_f32_avx2_f16c", "fp16_to_f32_avx2_f16c")


@lru_cache(maxsize=3)
def _reviewed(side):
    require(side in timing_sources.TREES, "unknown timing side")
    if side == "H1":
        plans = path_sites.manifest()
    else:
        inputs = timing_sources.history()[0] if side == "original" else pilot_sources.fixture()
        plans = inputs["paths"]["modes"]
    return {m: {k: plans[m]["kernels"][k] for k in KERNELS} for m in plans}


def check_module(obj, side, mode):
    """Check timing COFF code and referenced targets before any PE commissioning."""
    path_sites.check_module(obj, {"kernels": _reviewed(side)[mode]})


@dataclass(frozen=True)
class Case:
    name: str
    code: int
    mask: str
    n: int
    active: int
    ran: str
    data: bytes
    expected: bytes

    @property
    def key(self):
        return f"{self.name}/{self.mask}/{self.n}/{self.code}"

    @property
    def count(self):
        # Keep both sides' work identical and avoid a time-dependent stopping rule.
        return max(4096, min(65536, 2**20 // self.n))

    def manifest(self):
        return [
            self.key,
            self.active,
            self.ran,
            self.count,
            self.count // 8,
            digest(self.data),
            digest(self.expected),
        ]


@lru_cache(maxsize=1)
def _catalog():
    return numerical_plan.load(baseline_inputs.PATH)


def _cases(cpu):
    cat = _catalog()
    _, active = features(cpu)
    require({"f16c", "fma", "avx2", "avx512"} <= set(cpu["features"]), "timing CPU")
    # Auto reaches XMM-only widening at 4..7, then only with AVX2
    # disabled. Direct calls separately exercise the unmasked kernel.
    for n in sorted(set(BASE) | {5, 6, 7, 9}):
        mask = "avx2" if n >= 8 else None
        _, word = features(cpu, mask)
        ran = select(cat["table"], "FP16.to_f32", "Auto", n, word)
        require(ran == "f16c_128", "Auto F16C route")
        yield Case(PILOTS[0], 0, mask or "-", n, word, ran, *_sample("FP16.to_f32", n))
    for n in (4, 5, 8, 9):
        yield Case(PILOTS[0], 4, "-", n, active, "direct_f16c_128", *_sample("FP16.to_f32", n))

    for code, op in ((1, "FP16.to_f32"), (2, "FP16.from_f32")):
        for mask in (None, "f16c"):
            _, word = features(cpu, mask)
            for n in sorted(BASE + WIDE):
                ran = select(cat["table"], op, "AVX512", n, word)
                require(ran == "avx512", "AVX-512 timing route")
                sample = _narrow_grid(n) if code == 2 and n % 16 >= 8 else _sample(op, n)
                yield Case(PILOTS[code], code, mask or "-", n, word, ran, *sample)

    for name, mask in ((PILOTS[3], None), (SIBLING, "fma")):
        _, word = features(cpu, mask)
        for n in sorted(BASE + DOT):
            ran = select(cat["table"], "FP16.dot_f32", "AVX2", n, word)
            require("fp16_dot_f32_" + ran == name, "AVX2 timing route")
            if n == 64:
                stream = cat["streams"][name + "/reduction/four-accumulators/64"]
                ((size, data, expected),) = vectors(cat, stream)
                require(size == n and stream["mask"] == mask, "timing discriminator")
            else:
                data, expected = _sample("FP16.dot_f32", n)
            yield Case(name, 3, mask or "-", n, word, ran, data, expected)


def sha(value):
    return type(value) is str and re.fullmatch("[0-9a-f]{64}", value) is not None


def slot(side, mode, mask):
    return f"{side}/{mode}/{mask}"


@dataclass(frozen=True)
class Request:
    mode: str
    case: Case
    side: str
    pair: int
    challenge: str
    leg: str = ""

    @property
    def child(self):
        return slot(self.leg + self.side, self.mode, self.case.mask)

    def packet(self):
        c = self.case
        return pack("<B32sII", c.code, bytes.fromhex(self.challenge), c.n, c.count) + c.data


@dataclass(frozen=True)
class Schedule:
    preflight: bytes
    cases: tuple[Case, ...]

    def requests(self):
        """Send strictly one at a time. One persistent child per side, mode and mask."""
        seal = digest(self.preflight)
        for mode in capture.MODES:
            for c in self.cases:
                for p in range(PAIRS):
                    for side in SIDES[::-1] if p % 2 else SIDES:
                        token = digest(encode([seal, mode, c.key, p, side]))
                        yield Request(mode, c, side, p, token)

    def groups(self):
        """Map concurrent process slots to the actual binary, in creation order."""
        return {
            (m, mask, ""): {slot(s, m, mask): s for s in SIDES}
            for m in capture.MODES
            for mask in sorted({c.mask for c in self.cases})
        }

    def launches(self):
        seal = digest(self.preflight)
        return {
            slot(s, m, mask): digest(encode([seal, s, m, mask]))
            for s in SIDES
            for m in capture.MODES
            for mask in sorted({c.mask for c in self.cases})
        }


def commissioned_stack():
    return json.loads(PINS.read_bytes())["profiles"][PROFILE]["stack"]


def schedule(*, cpu, stack, images, allocation, nonce):
    """Use external commissioned image hashes and a fresh registered VM/session."""
    require(
        encode(stack) == encode(commissioned_stack())
        and type(allocation) is str
        and re.fullmatch("[0-9a-f]{32}", allocation)
        and sha(nonce),
        "timing identity",
    )
    require(
        images.keys() == pilot_sources.SIDES.keys()
        and all(
            row.keys() == capture.MODES.keys() and all(map(sha, row.values())) for row in images.values()
        )
        and all(images["H1"][m] != images["pilot"][m] for m in capture.MODES),
        "timing image matrix",
    )
    cases = tuple(sorted(_cases(cpu), key=lambda c: (c.mask, c.key)))
    require(len(set(c.key for c in cases)) == len(cases), "duplicate timing case")
    plan = dict(
        schema="W4TIME1",
        stack=stack,
        cpu=cpu,
        allocation=allocation,
        nonce=nonce,
        modes=capture.MODES,
        trees=pilot_sources.SIDES,
        images=images,
        observer=digest(OBSERVER.read_bytes().replace(b"\r\n", b"\n")),
        driver=digest(Path(__file__).read_bytes().replace(b"\r\n", b"\n")),
        kernels={s: digest(encode(_reviewed(s))) for s in SIDES},
        pairs=PAIRS,
        order="H1/pilot then pilot/H1",
        cases=[c.manifest() for c in cases],
        execution_authorized=False,
        qualification_credit=False,
    )
    return Schedule(encode(plan), cases)
