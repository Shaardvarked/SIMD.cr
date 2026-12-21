"""Calibration controls use simulated counters and the actual sealed W4TIME1 format."""

from io import BytesIO
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from inventory import decode, digest, encode
from live_image import features
import test_pilot_timing as fixture
import timing_affinity as affinity
import timing_calibration as cal
import timing_calibration_result as result


def context(vm, signature=0xA10F11):
    ctx = fixture.context(vm)
    ctx["cpu"]["signature"] = signature
    ctx["images"]["original"] = {"M1": digest(b"original")}
    return ctx


def synthetic(ctx, *, penalty=0, old=0, defect=""):
    plan = cal.schedule(**ctx)
    tokens = plan.launches()
    children = {}
    for (mode, _, leg), seats in plan.groups().items():
        active = 8 if leg.startswith("fixed-") else 15
        for key, side in seats.items():
            children[key] = dict(
                launch=tokens[key],
                image=ctx["images"][side][mode],
                pid=len(children) + 1,
                status=0,
                stderr="",
                affinity=dict(original=15, before=active, after=active),
            )
    buf = BytesIO()
    first, hw = 100, features(ctx["cpu"])[0]
    for r in plan.requests():
        child, c = children[r.child], r.case
        arm = r.leg.split("-")[1]
        cost = old
        if defect == "classic" and r.period.startswith("B"):
            cost = 0
        if defect == "first_only" and r.period.endswith("2"):
            cost = 0
        if defect == "one_order" and arm == "OH":
            cost = 0
        extra = {"H": 0, "P": penalty, "O": cost}[arm["LR".index(r.side)]]
        second = r.side == ("L" if r.pair % 2 else "R")
        # A 2x second-batch delay that disappears after the matched conditioning request.
        duration = (100 + extra) * (2 if second and r.stage != "steady" else 1)
        if defect == "seat" and arm == "PH" and r.side == "R":
            duration *= 2
        control = {"control": "HH", "original": "OO"}.get(defect)
        if control == arm and r.side == "L":
            duration *= 2
        fields = [
            "W4TIME1",
            child["launch"],
            child["pid"],
            r.challenge,
            hw,
            c.active,
            c.mask,
            c.code,
            c.n,
            c.ran,
            c.count // 8,
            c.count,
            10000000,
            first,
            first + duration,
            c.data.hex(),
            c.expected.hex(),
        ]
        buf.write(("\t".join(map(str, fields)) + "\n").encode())
        first += duration + 1
    files = {
        "preflight.json": plan.preflight,
        "children.json": encode(children),
        "samples.tsv": buf.getvalue(),
    }
    return ctx, files, result.seal(files)


class Scope(unittest.TestCase):
    def test_exact_trials_and_fresh_products(self):
        ctx = context(1)
        plan = cal.schedule(**ctx)
        self.assertEqual(len(plan.cases), 11)
        self.assertEqual(len(plan.launches()), 312)
        self.assertEqual(len({r.challenge for r in plan.requests()}), 40640)
        self.assertEqual(set(cal.ARMS), {x + y for x in "HOP" for y in "HOP"})
        self.assertEqual({m for m, _ in plan.cases}, {"M1"})
        self.assertEqual(
            {(c.mask, c.n) for _, c in plan.cases if c.code == 1},
            {(mask, n) for n in (16, 17, 24, 32, 64) for mask in ("-", "f16c")},
        )
        self.assertEqual([c.name for _, c in plan.cases if c.code == 3], ["fp16_dot_f32_avx2_f16c"])
        ctx["images"]["original"] = {"M1": ctx["images"]["pilot"]["M1"]}
        with self.assertRaisesRegex(ValueError, "shared"):
            cal.schedule(**ctx)
        del ctx["images"]["original"]
        with self.assertRaisesRegex(ValueError, "matrix"):
            cal.schedule(**ctx)


class CalibrationTests(unittest.TestCase):
    def setUp(self):
        self.ctx = context(1)
        self.enterContext(patch.object(cal, "TARGETS", (cal.TARGETS[2], cal.TARGETS[7], cal.PRIMARY)))
        self.enterContext(patch.object(cal, "CLASSIC", (cal.PRIMARY,)))

    def test_reciprocal_and_injected_thresholds(self):
        for n, boundary in ((63, 110), (64, 105)):
            for increase in (100, boundary - 1, boundary, boundary + 1, 150):
                a = [100, 200] * 10
                b = [increase * 2, increase] * 10
                row = result.score(n, "HP", a, b)
                self.assertEqual(row["flagged"], increase > boundary)
                self.assertAlmostEqual(row["balanced"], increase / 100)
                self.assertTrue(row["raw_flag"])
                self.assertEqual(result.score(n, "PH", a, b)["reverse"], row["flagged"])
                self.assertAlmostEqual(result.score(n, "PH", a, b)["balanced"], 100 / increase)
        with self.assertRaisesRegex(ValueError, "blocks"):
            result.score(64, "HP", a[:-1], b[:-1])

    def test_self_pair_order_and_crossover(self):
        cases = result.replay(*synthetic(self.ctx))["periods"]["B1"]
        for case in cases.values():
            for arm in cal.ARMS:
                free = case["series"]["free"][arm]
                self.assertEqual(free["second_slower"], 20)
                self.assertEqual(free["raw"], 1.25)
                self.assertTrue(free["raw_reverse"])
                self.assertEqual(free["balanced"], 1)
                self.assertEqual(case["series"]["steady"][arm]["raw"], 1)
        for penalty, defect, want in (
            (11, "", "both_slower"),
            (0, "control", "noisy_control"),
            (0, "seat", "seat_sensitive"),
        ):
            cases = result.replay(*synthetic(self.ctx, penalty=penalty, defect=defect))["periods"]["B1"]
            self.assertEqual({c["verdict"]["steady"]["HP"] for c in cases.values()}, {want})

    def test_contrasts_require_two_distinct_zen4_sessions(self):
        one = synthetic(self.ctx, old=20)
        mixed = [one, synthetic(context(2, 0xB00F21), old=20)]
        cost = result.compare(mixed)
        self.assertFalse(cost["zen4_ready"])
        self.assertEqual(cost["period_comparisons"]["B1"]["HO"]["repeated"], [])
        self.assertEqual(cost["period_comparisons"]["B1"]["OP"]["faster"], [])
        cost = result.compare(mixed + [synthetic(context(3), old=20)])
        self.assertTrue(cost["zen4_ready"])
        self.assertEqual(cost["zen4_sessions"], 2)
        self.assertEqual(len(cost["sessions"]), 3)
        self.assertFalse(cost["qualification_credit"])
        for name in ("B1", "B2"):
            comparisons = cost["period_comparisons"][name]
            self.assertEqual(comparisons["HP"]["repeated"], [])
            self.assertEqual(comparisons["HO"]["repeated"], list(cal.TARGETS))
            self.assertEqual(comparisons["OP"]["faster"], list(cal.TARGETS))
        noisy = result.replay(*synthetic(self.ctx, old=20, defect="original"))
        for row in noisy["periods"]["B1"].values():
            self.assertEqual(row["verdict"]["steady"], {
                "HP": "within_band", "HO": "noisy_control", "OP": "noisy_control",
            })

    def test_refreshed_archive_cannot_substitute_placement_or_observation(self):
        ctx, files, _ = synthetic(self.ctx)

        def reject(**changes):
            mutated = files | changes
            with self.assertRaises(ValueError):
                result.replay(ctx, mutated, result.seal(mutated))

        lines = files["samples.tsv"].splitlines(keepends=True)
        # Remove a conditioning request, reorder two packets, append or duplicate.
        for rows in (lines[:200] + lines[201:], lines[::-1], lines + lines[:1], lines[:1] + lines):
            reject(**{"samples.tsv": b"".join(rows)})
        for field in ("original", "before", "after", "pid", "image", "launch"):
            children = decode(files["children.json"])
            key = next(k for k in children if k.startswith("fixed-HH-B1-R"))
            row = children[key]
            peer = children[key.replace("-R/", "-L/")]
            if field in row["affinity"]:
                row["affinity"][field] = 1
            elif field == "image":
                row[field] = ctx["images"]["pilot"][key.split("/")[1]]
            else:
                row[field] = peer[field]
            reject(**{"children.json": encode(children)})
        with self.assertRaisesRegex(ValueError, "reused"):
            result.compare([(ctx, files, result.seal(files))] * 2)

    def test_affinity_readback(self):
        with patch.object(affinity, "mask", side_effect=[0b10110, 16, 16]) as query:
            record = affinity.begin(11, True)
            affinity.finish(11, record)
            self.assertEqual(query.call_args_list[1].args, (11, 16))
        for values in ([15, 15], [15, 8, 15]):
            with patch.object(affinity, "mask", side_effect=values), self.assertRaises(ValueError):
                affinity.finish(11, affinity.begin(11, True))
