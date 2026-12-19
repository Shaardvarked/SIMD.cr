"""Compare each verified VM pair before comparing corresponding sides across VMs."""

from collections import Counter

import controls
import entry_baseline
import entry_compare
import entry_scope
import entry_status
from gate_policy import seal
from inventory import LANES, decode, digest, encode, require
import pilot_admission as admission
from pilot_admission import SIDES
import pilot_plan
import pilot_products
import pilot_static
import live_bind
from supplement_admission import pair


def recovery(left, right):
    edits = Counter()
    for mode in controls.MODES:
        a, b = left["pilots"][mode], right["pilots"][mode]
        require(a.keys() == b.keys() == admission.WRONG.keys(), "edited recovery inventory")
        for target, row in a.items():
            edits[target] += row["wrong_states"]
            require(
                not b[target]["late"]
                and b[target]["wrong_states"] == 0
                and len(b[target]["exits"]) == len(row["exits"]),
                "edited recovery or exits " + target,
            )
        unchanged = {k: v for k, v in left["affected"][mode].items() if k not in pilot_static.EDITED}
        require(unchanged == right["affected"][mode], "changed residual exits " + mode)
    require(edits == admission.WRONG, "unexpected H1 recovery witnesses")
    counts = {}
    for side, report in (("H1", left), ("pilot", right)):
        total = sum((Counter(row) for row in report["counts"].values()), Counter())
        projected = (
            total["bodies"],
            total["simulated"],
            total["perturbations"],
            total["os_requests"],
            total["late"],
            total["wrong_states"],
        )
        expected = (
            (1128, 588, 799, 208229, 321, 2717) if side == "H1" else (1128, 588, 799, 208256, 294, 2586)
        )
        require(projected == expected, "unexpected linked recovery total " + side)
        counts[side] = dict(total)
    return dict(reproduced=dict(edits), counts=counts)


def values(left, right, scopes, plans):
    """Compare normalized observation digests, including both seeds on each unedited case."""
    for field in (
        "cpu",
        "numerical",
        "statuses",
        "vdp",
        "intervals",
        "matrix",
        "public_extra",
        "sinks",
        "held",
        "status_checks",
        "standalone",
    ):
        require(encode(left[field]) == encode(right[field]), "different within-VM " + field)
    require(left["launches"]["seal"] != right["launches"]["seal"], "shared launch stream")
    a, b = left["values"], right["values"]
    require(a.keys() == b.keys(), "different paired observation IDs")
    shared, changed, live = set(), set(), set()
    tables = {k: digest(data) for k, data in live_bind.constants().items()}
    initialized = {key: seal([key == "trace", [tables, tables]]) for key in ("plain", "trace")}
    for mode, scope in scopes.items():
        for uid, row in scope.items():
            if uid not in a:
                continue
            name, path, kind, _ = row["key"][4:]
            if name in pilot_static.EDITED and path in ("object", "recovery"):
                # Each changed vector was checked against its own object and state graph.
                changed.add(uid)
            elif path == "live" and kind == "static":
                # The live digest includes mode positions, which shift with the code.
                # The startup rows bind the same two table samples without the positions.
                for side, observations in (("H1", a), ("pilot", b)):
                    positions = plans[side]["baseline"]["images"]["modes"][mode]["positions"]
                    fields = [row["coordinates"], positions, initialized]
                    require(
                        observations[uid] == seal([row["expected"], fields]),
                        "unmatched live tables " + mode,
                    )
                live.add(uid)
            else:
                require(
                    a[uid] == b[uid],
                    "paired observation disagreement " + mode + "/" + uid,
                )
                shared.add(uid)
    require(
        len(changed) == 56 and len(live) == 7 and a.keys() == shared | changed | live,
        "incomplete paired structural projection",
    )
    return dict(shared=len(shared), structural=len(changed), position_bound=len(live))


def _within_mode(mode, left, right):
    p, q = left["paths"], right["paths"]
    for field in ("assigned", "grid", "held"):
        require(p[field] == q[field], "unmatched trial sets " + mode)
    require(
        p["results"].keys() == q["results"].keys()
        and not p["held"]
        and len(p["results"]) == len(p["assigned"]) + 140,
        "missing paired trial " + mode,
    )
    for uid, a in p["results"].items():
        b = q["results"][uid]
        require(
            all(a[k] == b[k] for k in ("order", "counts", "route", "output")),
            "different paths " + uid,
        )
    x, y = left["status"], right["status"]
    require(
        encode(x["frozen"]) == encode(y["frozen"]) and x["grid"]["values"] == y["grid"]["values"],
        "different pre-trace status or result " + mode,
    )
    return len(p["results"])


def within(outcomes, plans):
    """Run this before accepting a lane, even if no peer has sufficient hardware."""
    require(outcomes.keys() == SIDES.keys(), "missing complete VM pair")
    for side, row in outcomes.items():
        require(
            row["source"] == SIDES[side]
            and row["modes"].keys() == set(controls.MODES)
            and row["baseline"]["qualification_credit"] is False,
            "wrong paired role",
        )
    left, right = outcomes["H1"], outcomes["pilot"]
    require(
        left["challenge"] != right["challenge"] and left["parity"] == right["parity"],
        "unmatched challenges or parity",
    )
    a, b = left["baseline"], right["baseline"]
    vectors = values(a, b, entry_scope.scopes(), plans)
    recovered = recovery(a["recovery"], b["recovery"])
    trials = sum(_within_mode(m, left["modes"][m], right["modes"][m]) for m in controls.MODES)
    require(trials == 1240, "paired path coverage")
    return dict(vectors=vectors, recovery=recovered, paths=trials, qualification_credit=False)


def _lane(registered, lane, replay, job):
    plan, summary, observed = replay
    sealed = decode(plan.preflight)
    record = sealed["inventory"]
    require(
        job.keys()
        == {
            "job",
            "job_id",
            "runner_id",
            "context",
            "artifact_id",
            "result_id",
            "conclusion",
        }
        and type(job["result_id"]) is int
        and job["result_id"] > 0
        and job["job"] == lane,
        "wrong external pilot job",
    )
    original, _ = admission.admit(registered, job["context"], lane, record)
    require(
        sealed["schema"] == admission.PREFLIGHT
        and summary["schema"] == admission.RESULT
        and sealed["trees"] == SIDES
        and sealed["registration"] == seal(registered)
        and sealed["assignment"] == seal(original)
        and summary["preflight"] == digest(plan.preflight)
        and summary["nonce"] == sealed["nonce"]
        and summary["artifact_id"] == job["artifact_id"]
        and summary["status"] == "pending_review"
        and observed.keys() == SIDES.keys()
        and summary["qualification_credit"] is sealed["qualification_credit"] is False,
        "wrong paired replay",
    )
    for side in SIDES:
        result = summary["sides"][side]
        schedule = plan.schedules[side]
        require(
            encode(sealed["sides"][side]) == schedule.preflight
            and result["challenge"] == pilot_plan.challenge(summary["challenge"], side, schedule)
            and observed[side].keys() == set(controls.MODES)
            and record["cpu"] == result["baseline"]["cpu"],
            "wrong replay side",
        )
        status = {m: v["status"] for m, v in result["modes"].items()}
        parity = entry_status.parity(
            sealed["sides"][side]["status"], status, result["baseline"]["numerical"]
        )
        require(encode(parity) == encode(result["parity"]), "wrong numerical parity")
    receipt = dict(
        job,
        allocation=record["allocation"],
        challenge=summary["challenge"],
        nonce=sealed["nonce"],
        preflight=summary["preflight"],
        summary=seal(summary),
    )
    matched = within(summary["sides"], sealed["sides"])
    require(encode(matched) == encode(summary["matched"]), "paired comparison changed")
    return receipt, sealed["sides"], matched


def _across(side, plans, replays):
    rows = {k: s["sides"][side] for k, (_, s, _) in replays.items()}
    scopes = pilot_plan.scopes(side)
    baseline = entry_baseline.compare({k: v["baseline"] for k, v in rows.items()}, scopes=scopes)
    bounds = pilot_products.bounds(side)
    modes = {}
    for mode, scope in scopes.items():
        outcomes = {k: r["modes"][mode] for k, r in rows.items()}

        def inputs(kind):
            return {k: p[side][kind][mode] for k, p in plans.items()}

        paths = entry_compare._paths(
            bounds[mode],
            scope,
            inputs("paths"),
            {k: v["paths"] for k, v in outcomes.items()},
        )
        status = entry_status.compare(
            inputs("status"),
            {k: v["status"] for k, v in outcomes.items()},
            {k: o[side][mode] for k, (_, _, o) in replays.items()},
        )
        modes[mode] = dict(paths=paths, status=status)
    return dict(baseline=baseline, modes=modes)


def compare(registered, replays, jobs):
    require(
        replays.keys() == jobs.keys() == set(LANES),
        "two entire matched VM pairs required",
    )
    receipts, plans, checks = {}, {}, {}
    for lane in LANES:
        receipts[lane], plans[lane], checks[lane] = _lane(registered, lane, replays[lane], jobs[lane])
    pair(registered, receipts)
    require(
        len({v[k] for v in jobs.values() for k in ("artifact_id", "result_id")}) == 4,
        "reused paired upload",
    )
    return dict(
        schema="w4-pilot-comparison-1",
        trees=SIDES,
        receipts=receipts,
        within=checks,
        across={side: _across(side, plans, replays) for side in SIDES},
        target_ids_per_side=entry_scope.TARGET,
        support_ids_per_side=entry_scope.SUPPORT,
        timing="outstanding",
        status="pending_review",
        qualification_credit=False,
    )
