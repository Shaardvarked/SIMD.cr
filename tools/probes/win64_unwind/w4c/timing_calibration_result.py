"""Independent session grading for the cost calibration. No prior holds can be cleared."""

from collections import defaultdict
from fractions import Fraction
from io import BytesIO
from statistics import median
from math import sqrt

from inventory import decode, digest, require
from live_image import features
import pilot_timing as timing
import pilot_timing_result as wire
import timing_calibration as cal

seal = wire.seal


def score(n, arm, left, right):
    """Always compare pilot/H1 in crossovers, right/left for identical binaries."""
    require(len(left) == len(right) == timing.PAIRS and len(left) % 4 == 0, "incomplete blocks")
    limit = Fraction(110 if n < 64 else 105, 100)
    ratios = [Fraction(r, l) for l, r in zip(left, right, strict=True)]
    slower = sum((r < 1 if i % 2 else r > 1) for i, r in enumerate(ratios))
    if arm == "PH":
        ratios = [1 / r for r in ratios]
    products = sorted(a * b for a, b in zip(ratios[::2], ratios[1::2], strict=True))
    mid = len(products) // 2
    # Each block has two ratios. A log-scale midpoint across the middle two
    # blocks gives a fourth root. Compare fourth powers without any rounding.
    fourth = products[mid - 1] * products[mid]
    return dict(
        raw=float(median(ratios)),
        raw_flag=median(ratios) > limit,
        raw_reverse=median([1 / r for r in ratios]) > limit,
        balanced=sqrt(sqrt(float(fourth))),
        flagged=fourth > limit**4,
        reverse=1 / fourth > limit**4,
        second_slower=slower,
        ratios=wire._stats(ratios),
        left_ticks=left,
        right_ticks=right,
    )


def classify(arms):
    controls = [arms[k] for k in ("HH", "PP")]
    if any(x["flagged"] or x["reverse"] for x in controls):
        return "noisy_control"
    if arms["HP"]["flagged"] and arms["PH"]["flagged"]:
        return "both_slower"
    if arms["HP"]["reverse"] and arms["PH"]["reverse"]:
        return "both_faster"
    if any(arms[k]["flagged"] or arms[k]["reverse"] for k in ("HP", "PH")):
        return "seat_sensitive"
    return "within_band"


def replay(context, files, expected):
    require(seal(files) == expected, "calibration archive")
    plan = cal.schedule(**context)
    require(plan.preflight == files["preflight.json"], "calibration preflight")
    children = decode(files["children.json"])
    wire._processes(plan, children, context["images"])
    hardware, _ = features(context["cpu"])
    stream = BytesIO(files["samples.tsv"])
    hz, end, count = None, 0, 0
    ticks = defaultdict(list)
    for r in plan.requests():
        freq, first, last = wire._sample(r, stream.readline(16384), children[r.child], hardware)
        require(first >= end and hz in (None, freq), "nonsequential timing clock")
        hz, end = freq, last
        arm = r.leg.split("-")[1]
        samples = ticks[r.mode + "/" + r.case.key, r.stage, arm, r.side]
        require(len(samples) == r.pair, "timing order")
        samples.append(last - first)
        count += 1
    require(not stream.read(1), "trailing timing samples")
    cases, flags, alerts = {}, [], []
    for mode, case in plan.cases:
        key = mode + "/" + case.key
        series = {
            stage: {
                arm: score(case.n, arm, *(ticks.pop((key, stage, arm, seat)) for seat in "LR"))
                for arm in cal.ARMS
            }
            for stage in ("free", "fixed", "prime", "steady")
        }
        verdict = {stage: classify(arms) for stage, arms in series.items()}
        if any(series["steady"][arm]["flagged"] for arm in ("HP", "PH")):
            flags.append(key)
        if verdict["steady"] != "within_band":
            alerts.append(key)
        cases[key] = dict(n=case.n, count=case.count, series=series, verdict=verdict)
    require(not ticks and set(cases) == set(cal.TARGETS), "calibration coverage")
    return dict(
        allocation=context["allocation"],
        stack=context["stack"],
        seal=expected,
        preflight=digest(plan.preflight),
        observations=count,
        qpc_hz=hz,
        cases=cases,
        flagged=flags,
        alerts=alerts,
        qualification_credit=False,
    )


def compare(sessions):
    require(len(sessions) >= 2, "two independent timing allocations required")
    first = sessions[0][0]
    seen = set()
    reports = []
    for context, files, expected in sessions:
        ids = {context["allocation"], context["nonce"]}
        require(
            context["images"] == first["images"] and seen.isdisjoint(ids),
            "changed or reused session",
        )
        seen.update(ids)
        reports.append(replay(context, files, expected))
    repeated, pending, noisy = [], [], []
    for key in cal.TARGETS:
        states = [r["cases"][key]["verdict"]["steady"] for r in reports]
        if states.count("both_slower") >= 2:
            repeated.append(key)
        elif any(key in r["flagged"] for r in reports):
            pending.append(key)
        if "noisy_control" in states or "seat_sensitive" in states:
            noisy.append(key)
    return dict(
        status="calibration_only",
        previous_holds=cal.HELD,
        previous_pending=cal.PENDING,
        repeated=repeated,
        repeat_required=pending,
        uncertain=noisy,
        sessions=reports,
        qualification_credit=False,
        cross_only_llvm15_cost="unmeasured",
    )
