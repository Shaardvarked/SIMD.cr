"""Prospective self-comparisons and seat crossover using the commissioned W4TIME1 images."""

from dataclasses import dataclass
from itertools import groupby
from pathlib import Path

from inventory import decode, digest, encode, require
import pilot_timing as timing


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
CONTROLS = (
    "M1/fp16_to_f32_avx512/-/16/1",
    "M1/fp16_to_f32_avx512/f16c/17/1",
    "M1/fp16_to_f32_avx512/-/32/1",
    "M1/fp16_to_f32_avx512/f16c/32/1",
    "M1/fp16_to_f32_avx512/f16c/64/1",
    "S3/fp16_dot_f32_avx2_f16c/fma/7/3",
    "M1/fp16_dot_f32_avx2_f16c/fma/16/3",
    "S1/fp16_dot_f32_avx2_f16c/fma/64/3",
    "S2/fp16_dot_f32_avx2_f16c/fma/1024/3",
)
TARGETS = HELD + PENDING + CONTROLS
ARMS = ("HP", "HH", "PP", "PH")
IMAGES = {"H": "H1", "P": "pilot"}
STAGES = {"free": (("free",),), "fixed": (("fixed",), ("prime", "steady"))}


def protocol():
    return dict(
        targets=list(TARGETS),
        placements=decode(encode(STAGES)),
        arms=list(ARMS),
        seats="LR then RL, repeat",
        pin="highest allowed logical processor on fixed runs",
        score="geometric median of adjacent opposite-order blocks, exact thresholds",
        primary="steady",
        minimum_sessions=3,
        credit=False,
    )


@dataclass(frozen=True)
class Trial(timing.Request):
    stage: str = ""


@dataclass(frozen=True)
class Plan:
    preflight: bytes
    cases: tuple[tuple[str, timing.Case], ...]

    def _runs(self):
        for (mode, mask), rows in groupby(self.cases, lambda row: (row[0], row[1].mask)):
            cases = [case for _, case in rows]
            for placement, stages in STAGES.items():
                for arm in ARMS:
                    yield mode, mask, placement + "-" + arm + "-", cases, stages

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
    base = timing.schedule(**ctx)
    plan = decode(base.preflight)
    rows = tuple(
        (m, c)
        for m in sorted(timing.capture.MODES)
        for c in base.cases
        if m + "/" + c.key in TARGETS
    )
    require(len(rows) == len(set(TARGETS)) == len(TARGETS), "calibration workload coverage")
    plan.pop("order")
    plan.update(
        protocol(),
        schema="W4CAL1",
        calibration=digest(Path(__file__).read_bytes().replace(b"\r\n", b"\n")),
        cases=[[m, *c.manifest()] for m, c in rows],
    )
    return Plan(encode(plan), rows)
