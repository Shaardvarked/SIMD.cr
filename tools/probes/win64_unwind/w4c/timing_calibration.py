"""Counterbalanced M1 schedules on the same three commissioned W4TIME1 images."""

from dataclasses import dataclass
from itertools import groupby
from pathlib import Path

from inventory import decode, digest, encode, require
import pilot_timing as timing
import timing_sources as sources


# Exactly the repeated and last-session flags from the original cost review.
HELD = (
    "M1/fp16_to_f32_avx512/f16c/16/1",
    "M3/fp16_from_f32_avx512/-/527/2",
    "S1/fp16_from_f32_avx512/-/527/2",
    "S1/fp16_from_f32_avx512/f16c/527/2",
    "S1/fp16_to_f32_avx512/-/527/1",
    "S1/fp16_to_f32_avx512/f16c/527/1",
    "S2/fp16_from_f32_avx512/-/527/2",
    "S2/fp16_to_f32_avx512/-/527/1",
)
PENDING = (
    "S2/fp16_from_f32_avx512/f16c/64/2",
    "S2/fp16_to_f32_avx512/-/16/1",
    "S3/fp16_dot_f32_avx2_f16c_fma/-/7/3",
    "S4/fp16_from_f32_avx512/-/64/2",
    "S4/fp16_from_f32_avx512/f16c/64/2",
)
TARGETS = tuple(
    f"M1/fp16_to_f32_avx512/{mask}/{n}/1"
    for mask in ("-", "f16c")
    for n in (16, 17, 24, 32, 64)
) + ("M1/fp16_dot_f32_avx2_f16c/fma/16/3",)
PRIMARY = "M1/fp16_to_f32_avx512/f16c/64/1"
# D139 ran these seven cases first. O was then called "pilot".
CLASSIC = (
    "M1/fp16_to_f32_avx512/-/16/1",
    "M1/fp16_to_f32_avx512/-/32/1",
    "M1/fp16_to_f32_avx512/f16c/16/1",
    "M1/fp16_to_f32_avx512/f16c/17/1",
    "M1/fp16_to_f32_avx512/f16c/32/1",
    PRIMARY,
    "M1/fp16_dot_f32_avx2_f16c/fma/16/3",
)
CLASSIC_ARMS = ("HO", "HH", "OO", "OH")
ORDERS = (("A1", "B1", "B2", "A2"), ("B1", "A1", "A2", "B2"))
# H1, original placement, new arg-src placement. For every contrast repeat
# with both seat assignments. Keep each identical-image control separate.
IMAGES = {"H": "H1", "O": "original", "P": "pilot"}
CONTRASTS = ("HP", "HO", "OP")
ARMS = CONTRASTS + ("HH", "OO", "PP") + tuple(k[::-1] for k in reversed(CONTRASTS))
ZEN4 = {"vendor": "AuthenticAMD", "signature": 0xA10F11}
MINIMUM = 2
STAGES = {"free": (("free",),), "fixed": (("fixed",), ("prime", "steady"))}


def treatments():
    return {"A": (CLASSIC, CLASSIC_ARMS), "B": (TARGETS, ARMS)}


def protocol():
    return dict(
        treatments={
            key: dict(targets=list(targets), arms=list(arms))
            for key, (targets, arms) in treatments().items()
        },
        orders_by_allocation_parity=[list(order) for order in ORDERS],
        endpoint=dict(key=PRIMARY, contrast="HO", repeats=2),
        placements=decode(encode(STAGES)),
        seats="LR then RL, repeat",
        pin="highest allowed logical processor on fixed runs",
        score="geometric median of adjacent opposite-order blocks, exact thresholds",
        primary="steady",
        labels=IMAGES,
        contrasts=list(CONTRASTS),
        directional_cpu=ZEN4,
        minimum_directional_sessions=MINIMUM,
        credit=False,
    )


@dataclass(frozen=True)
class Trial(timing.Request):
    stage: str = ""

    @property
    def period(self):
        return self.leg.split("-")[2]

    @property
    def arm(self):
        return self.leg.split("-")[1]


@dataclass(frozen=True)
class Plan:
    preflight: bytes
    cases: tuple[tuple[str, timing.Case], ...]
    order: tuple[str, ...]

    def periods(self):
        catalog = {m + "/" + c.key: (m, c) for m, c in self.cases}
        schedules = treatments()
        for name in self.order:
            targets, arms = schedules[name[0]]
            yield name, tuple(catalog[k] for k in targets), arms

    def _runs(self):
        for period, selected, arms in self.periods():
            for (mode, mask), rows in groupby(selected, lambda row: (row[0], row[1].mask)):
                cases = [case for _, case in rows]
                for placement, stages in STAGES.items():
                    for arm in arms:
                        yield mode, mask, f"{placement}-{arm}-{period}-", cases, stages

    def groups(self):
        return {
            (mode, mask, leg): {
                timing.slot(leg + seat, mode, mask): IMAGES[label]
                for seat, label in zip("LR", leg.split("-")[1], strict=True)
            }
            for mode, mask, leg, _, _ in self._runs()
        }

    def launches(self):
        seal = digest(self.preflight)
        return {k: digest(encode([seal, k])) for seats in self.groups().values() for k in seats}

    def requests(self):
        seal = digest(self.preflight)
        for mode, _, leg, cases, stages in self._runs():
            for c in cases:
                for sweep in stages:
                    for pair in range(timing.PAIRS):
                        for seat in "RL" if pair % 2 else "LR":
                            for stage in sweep:
                                token = digest(encode([seal, mode, c.key, leg, pair, seat, stage]))
                                yield Trial(mode, c, seat, pair, token, leg, stage)


def schedule(**ctx):
    # Reuse the exact identity, route, vector and work-count checks of the original schedule.
    images = ctx["images"]
    sources.matrix(images)
    pair = {side: images[side] for side in timing.SIDES}
    base = timing.schedule(**dict(ctx, images=pair))
    plan = decode(base.preflight)
    rows = tuple(
        (m, c)
        for m in sorted(timing.capture.MODES)
        for c in base.cases
        if m + "/" + c.key in TARGETS
    )
    require(len(rows) == len(set(TARGETS)) == len(TARGETS), "calibration workload coverage")
    require(set(CLASSIC) <= set(TARGETS) and len(set(CLASSIC)) == len(CLASSIC), "classic coverage")
    require(PRIMARY in CLASSIC, "missing primary case")
    # Derive the crossover order from the published inventory, before any
    # measurement. The publication challenge can only change the nonce.
    order = ORDERS[int(ctx["allocation"][-1], 16) % 2]
    plan["kernels"]["original"] = digest(encode(timing._reviewed("original")))
    plan.update(
        protocol(),
        schema="W4CAL3",
        order=list(order),
        trees=sources.TREES,
        images=images,
        calibration=digest(Path(__file__).read_bytes().replace(b"\r\n", b"\n")),
        cases=[[m, *c.manifest()] for m, c in rows],
    )
    return Plan(encode(plan), rows, order)
