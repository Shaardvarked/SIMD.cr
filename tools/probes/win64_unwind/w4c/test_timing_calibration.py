"""Calibration controls use simulated counters and the actual sealed W4TIME1 format."""

from io import BytesIO
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from inventory import decode, encode
from live_image import features
import test_pilot_timing as fixture
import timing_affinity as affinity
import timing_calibration as cal
import timing_calibration_result as result


def synthetic(ctx, *, penalty=0, defect=""):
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
        pilot = arm["LR".index(r.side)] == "P"
        second = r.side == ("L" if r.pair % 2 else "R")
        # A 2x second-batch delay that disappears after the matched conditioning request.
        duration = (100 + penalty * pilot) * (2 if second and r.stage != "steady" else 1)
        if defect == "seat" and arm == "PH" and r.side == "R":
            duration *= 2
        if defect == "control" and arm == "HH" and r.side == "L":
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


class CalibrationTests(unittest.TestCase):
    def setUp(self):
        self.ctx = fixture.context(1)
        self.enterContext(patch.object(cal, "TARGETS", (cal.HELD[0], cal.HELD[1])))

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
        cases = result.replay(*synthetic(self.ctx))["cases"]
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
            cases = result.replay(*synthetic(self.ctx, penalty=penalty, defect=defect))["cases"]
            self.assertEqual({c["verdict"]["steady"] for c in cases.values()}, {want})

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
            key = next(k for k in children if k.startswith("fixed-HH-R"))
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
