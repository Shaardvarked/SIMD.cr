"""Independent session grading for the cost calibration. No prior holds can be cleared."""

from collections import Counter, defaultdict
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
    """Orient both seats as candidate/H1, original/H1 or candidate/original."""
    require(len(left) == len(right) == timing.PAIRS and len(left) % 4 == 0, "incomplete blocks")
    limit = Fraction(110 if n < 64 else 105, 100)
    ratios = [Fraction(b, a) for a, b in zip(left, right, strict=True)]
    slower = sum((r < 1 if i % 2 else r > 1) for i, r in enumerate(ratios))
    if arm[::-1] in cal.CONTRASTS:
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


def classify(arms, contrast):
    seats = contrast, contrast[::-1]
    controls = [arms[label * 2] for label in contrast]
    if any(x["flagged"] or x["reverse"] for x in controls):
        return "noisy_control"
    if all(arms[k]["flagged"] for k in seats):
        return "both_slower"
    if all(arms[k]["reverse"] for k in seats):
        return "both_faster"
    if any(arms[k]["flagged"] or arms[k]["reverse"] for k in seats):
        return "seat_sensitive"
    return "within_band"


def _period(name, selected, arms, ticks):
    cases, flags, alerts = {}, [], []
    contrasts = [k for k in cal.CONTRASTS if k in arms]
    for mode, case in selected:
        key = mode + "/" + case.key
        series = {
            stage: {
                arm: score(case.n, arm, *(ticks.pop((name, key, stage, arm, seat)) for seat in "LR"))
                for arm in arms
            }
            for stage in ("free", "fixed", "prime", "steady")
        }
        verdict = {
            stage: {k: classify(measured, k) for k in contrasts}
            for stage, measured in series.items()
        }
        for k, state in verdict["steady"].items():
            if any(series["steady"][arm]["flagged"] for arm in (k, k[::-1])):
                flags.append([name, k, key])
            if state != "within_band":
                alerts.append([name, k, key])
        cases[key] = dict(n=case.n, count=case.count, series=series, verdict=verdict)
    return cases, flags, alerts


def _agreement(periods, treatment):
    """Both repeats must be clean and agree for a within-host conclusion."""
    values = [periods[treatment + n][cal.PRIMARY]["verdict"]["steady"]["HO"] for n in "12"]
    for uncertain in ("noisy_control", "seat_sensitive"):
        if uncertain in values:
            return uncertain
    return values[0] if values[0] == values[1] else "inconsistent"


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
        samples = ticks[r.period, r.mode + "/" + r.case.key, r.stage, r.arm, r.side]
        require(len(samples) == r.pair, "timing order")
        samples.append(last - first)
        count += 1
    require(not stream.read(1), "trailing timing samples")
    periods, flags, alerts = {}, [], []
    for name, selected, arms in plan.periods():
        periods[name], flagged, triggered = _period(name, selected, arms, ticks)
        flags.extend(flagged)
        alerts.extend(triggered)
    require(not ticks and tuple(periods) == plan.order, "calibration coverage")
    return dict(
        allocation=context["allocation"],
        cpu={k: context["cpu"][k] for k in cal.ZEN4},
        stack=context["stack"],
        seal=expected,
        preflight=digest(plan.preflight),
        observations=count,
        qpc_hz=hz,
        order=list(plan.order),
        periods=periods,
        primary={t: _agreement(periods, t) for t in "AB"},
        flagged=flags,
        alerts=alerts,
        qualification_credit=False,
    )


def _direction(reports, period, targets, contrast):
    repeated, faster, pending, noisy = [], [], [], []
    for key in targets:
        rows = [r["periods"][period][key] for r in reports]
        states = [row["verdict"]["steady"][contrast] for row in rows]
        if "noisy_control" in states or "seat_sensitive" in states:
            noisy.append(key)
        if states.count("both_slower") >= cal.MINIMUM:
            repeated.append(key)
        elif any(
            row["series"]["steady"][arm]["flagged"]
            for row in rows for arm in (contrast, contrast[::-1])
        ):
            pending.append(key)
        if states.count("both_faster") >= cal.MINIMUM:
            faster.append(key)
    return dict(repeated=repeated, faster=faster, repeat_required=pending, uncertain=noisy)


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
    # Keep every complete allocation. Other CPU signatures cannot corroborate
    # or contradict the original Zen 4 measurement.
    target = [r for r in reports if r["cpu"] == cal.ZEN4]
    decisions = {}
    schedules = cal.treatments()
    for period in cal.ORDERS[0]:
        targets, arms = schedules[period[0]]
        decisions[period] = {
            k: _direction(target, period, targets, k) for k in cal.CONTRASTS if k in arms
        }
    patterns = Counter(r["primary"]["A"] + "/" + r["primary"]["B"] for r in target)
    return dict(
        status="calibration_only",
        previous_holds=cal.HELD,
        previous_pending=cal.PENDING,
        prior_calibration_hold=cal.PRIMARY,
        zen4_sessions=len(target),
        zen4_ready=len(target) >= cal.MINIMUM,
        primary_patterns=dict(patterns),
        period_comparisons=decisions,
        sessions=reports,
        qualification_credit=False,
        cross_only_llvm15_cost="unmeasured",
    )
