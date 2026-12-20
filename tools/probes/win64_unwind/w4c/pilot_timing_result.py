"""Reconstruct sealed sample transcripts. This reader does not admit a Windows job."""

from fractions import Fraction
from io import BytesIO
from statistics import median, quantiles

from inventory import decode, digest, encode, require
from live_image import features
import pilot_timing as timing
import timing_affinity


def seal(files):
    """Bind the entire ordered byte stream, including all slower samples."""
    require(files.keys() == {"preflight.json", "children.json", "samples.tsv"}, "timing files")
    return digest(encode({name: digest(raw) for name, raw in files.items()}))


def _processes(plan, children, images):
    launches = plan.launches()
    require(children.keys() == launches.keys(), "timing launch coverage")
    original = None
    for (mode, _, leg), seats in plan.groups().items():
        for key, side in seats.items():
            child = children[key]
            pid = child["pid"]
            expected = dict(launch=launches[key], image=images[side][mode], pid=pid, status=0, stderr="")
            if leg:
                if original is None:
                    original = child["affinity"]["original"]
                active = timing_affinity.selected(original, leg.startswith("fixed-"))
                expected["affinity"] = dict(original=original, before=active, after=active)
            require(
                type(pid) is int and 0 < pid < 2**32 and encode(child) == encode(expected),
                "timing child",
            )
        require(len({children[k]["pid"] for k in seats}) == 2, "same timing process")


def _sample(request, raw, child, hardware):
    fields = raw.removesuffix(b"\n").split(b"\t")
    require(len(fields) == 17, "timing extent")
    counters = fields[12:15]
    require(all(0 < len(v) <= 19 and v.isdigit() for v in counters), "timing counter encoding")
    hz, first, last = map(int, counters)
    require(0 < hz < 2**63 and 0 < first < last < 2**63, "timing counters")
    c = request.case
    expected = [
        "W4TIME1",
        child["launch"],
        child["pid"],
        request.challenge,
        hardware,
        c.active,
        c.mask,
        c.code,
        c.n,
        c.ran,
        c.count // 8,
        c.count,
        hz,
        first,
        last,
        c.data.hex(),
        c.expected.hex(),
    ]
    require(raw == ("\t".join(map(str, expected)) + "\n").encode(), "timing observation")
    return hz, first, last


def _stats(values):
    q1, _, q3 = quantiles(values, n=4, method="inclusive")
    return dict(median=float(median(values)), q1=float(q1), q3=float(q3), iqr=float(q3 - q1))


def _summarize(c, samples, hz):
    left, right = (samples[s] for s in timing.SIDES)
    require(len(left) == len(right) == timing.PAIRS, "timing pairs")
    scale = Fraction(10**9, hz * c.count)
    ratios = [Fraction(b, a) for a, b in zip(left, right, strict=True)]
    threshold = Fraction(110 if c.n < 64 else 105, 100)
    return dict(
        n=c.n,
        pairs=len(ratios),
        ns_per_call={s: _stats([x * scale for x in ticks]) for s, ticks in samples.items()},
        paired_ratio=_stats(ratios),
        pilot_over_h1=list(map(float, ratios)),
        qpc_hz=hz,
        min_batch_ticks=min(left + right),
        limit=float(threshold),
        flagged=median(ratios) > threshold,
    )


def replay(context, files, expected):
    """External host/product context and independent archive seal are mandatory."""
    require(seal(files) == expected, "timing archive")
    plan = timing.schedule(**context)
    require(plan.preflight == files["preflight.json"], "timing preflight")
    children = decode(files["children.json"])
    _processes(plan, children, context["images"])
    hardware, _ = features(context["cpu"])
    raw = BytesIO(files["samples.tsv"])
    hz, end, count = None, 0, 0
    rows = {}
    current = None
    for req in plan.requests():
        key = req.mode + "/" + req.case.key
        if current != key:
            require(key not in rows, "noncontiguous timing case")
            ticks = {s: [] for s in timing.SIDES}
            current = key
        freq, first, last = _sample(req, raw.readline(16384), children[req.child], hardware)
        require(first >= end and hz in (None, freq), "nonsequential timing clock")
        hz, end = freq, last
        require(len(ticks[req.side]) == req.pair, "timing order")
        ticks[req.side].append(last - first)
        count += 1
        if count % (2 * timing.PAIRS) == 0:
            rows[key] = _summarize(req.case, ticks, hz)
    require(
        not raw.read(1) and len(rows) == len(plan.cases) * len(timing.capture.MODES), "timing coverage"
    )
    return dict(
        allocation=context["allocation"],
        stack=context["stack"],
        seal=expected,
        preflight=digest(plan.preflight),
        observations=count,
        cases=rows,
        flagged=[k for k, r in rows.items() if r["flagged"]],
        qualification_credit=False,
    )


def compare(sessions):
    """Use two independent VM sessions. Never pool unrelated timings or split pairs.

    Single-session flags require follow-up. A flag can only be confirmed in
    another session with fresh launch IDs on a different allocation.
    """
    require(len(sessions) >= 2, "two independent timing allocations required")
    first = sessions[0][0]
    used = set()
    reports = []
    for context, files, expected in sessions:
        require(first["images"] == context["images"], "changed timing products")
        ids = {context["allocation"], context["nonce"]}
        require(used.isdisjoint(ids), "reused timing session")
        used.update(ids)
        reports.append(replay(context, files, expected))
    flags = [set(row["flagged"]) for row in reports]
    repeated, pending, investigated = [], [], []
    for key in sorted(set.union(*flags)):
        hits = [i for i, group in enumerate(flags) if key in group]
        if len(hits) > 1:
            repeated.append(key)
        elif hits[0] == len(flags) - 1:
            pending.append(key)
        else:
            investigated.append(key)
    status = "hold" if repeated else "repeat" if pending else "review"
    return dict(
        status=status,
        repeated=repeated,
        repeat_required=pending,
        unconfirmed=investigated,
        sessions=reports,
        qualification_credit=False,
        cross_only_llvm15_cost="unmeasured",
    )
