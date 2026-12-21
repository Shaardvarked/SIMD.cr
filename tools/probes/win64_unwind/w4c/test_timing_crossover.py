"""Counterbalance the two archived M1 workloads on one allocation at a time."""

from collections import Counter
from hashlib import sha256
from itertools import groupby
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from inventory import decode, digest, encode
import timing_calibration as cal
import timing_calibration_result as result
from test_timing_calibration import context, synthetic


# From the ordered W4TIME1 responses, labeled by actual image, for the M1
# prefix of 50562318537/repeat and all of 50707057217/first. The independent
# sequences omit host-specific CPU words, challenges, PIDs and clock values.
WORK = {
    "A": "dc678c65faf3e9fcf982e8721d90cad153f442a2322a100bfa7561397dfbae20",
    "B": "be8edc67dab9eee470e3cfe44629f98638f731ef424da80898f653bc7be78b3e",
}
PRIMARY = "M1/fp16_to_f32_avx512/f16c/64/1"


class Schedule(unittest.TestCase):
    def test_both_orders_reproduce_the_frozen_requests(self):
        for digit, expected in (
            ("0", ["A1", "B1", "B2", "A2"]),
            ("f", ["B1", "A1", "A2", "B2"]),
        ):
            ctx = dict(context(1), allocation="a" * 31 + digit)
            plan = cal.schedule(**ctx)
            pre = decode(plan.preflight)
            self.assertEqual(pre["order"], expected)
            groups = plan.groups()
            roles = {"H1": "H", "original": "O", "pilot": "P"}
            labels = {
                k: roles[v] for seats in groups.values() for k, v in seats.items()
            }
            seen = set()
            blocks = []
            for name, rows in groupby(plan.requests(), lambda trial: trial.period):
                blocks.append(name)
                launches = {}
                work = sha256()
                for r in rows:
                    self.assertNotIn(r.challenge, seen)
                    seen.add(r.challenge)
                    c = r.case
                    work.update(
                        encode(
                            [
                                launches.setdefault(r.child, len(launches)),
                                labels[r.child],
                                r.leg.startswith("fixed-"),
                                c.mask,
                                str(c.code),
                                str(c.n),
                                c.ran,
                                str(c.count // 8),
                                str(c.count),
                                digest(c.data),
                                digest(c.expected),
                            ]
                        )
                    )
                self.assertEqual(work.hexdigest(), WORK[name[0]])
                self.assertEqual(len(launches), 48 if name.startswith("A") else 108)
            self.assertEqual(blocks, expected)
            self.assertEqual(len(seen), 40640)
            self.assertEqual(len(set(plan.launches().values())), 312)
            self.assertEqual(labels.keys(), plan.launches().keys())


class Comparisons(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(cal, "TARGETS", (PRIMARY,)))
        self.enterContext(patch.object(cal, "CLASSIC", (PRIMARY,)))

    def test_repeated_period_flag_is_not_a_host_conclusion(self):
        cost = result.compare([synthetic(context(i), old=8, defect="first_only") for i in (1, 2)])
        self.assertEqual(cost["primary_patterns"], {"inconsistent/inconsistent": 2})
        self.assertEqual(cost["prior_calibration_hold"], PRIMARY)
        self.assertEqual(cost["previous_holds"], cal.HELD)
        self.assertEqual(cost["previous_pending"], cal.PENDING)
        for t in "AB":
            periods = cost["period_comparisons"]
            self.assertEqual(periods[t + "1"]["HO"]["repeated"], [PRIMARY])
            self.assertEqual(periods[t + "2"]["HO"]["repeated"], [])

    def test_period_repeats_cannot_replace_a_second_host(self):
        one = synthetic(context(1), old=8, defect="classic")
        mixed = result.compare(
            [one, synthetic(context(2, 0xB00F21), old=8, defect="classic")]
        )
        self.assertFalse(mixed["zen4_ready"])
        self.assertEqual(mixed["primary_patterns"], {"both_slower/within_band": 1})
        all_three = result.compare(
            [
                one,
                synthetic(context(3), old=8, defect="classic"),
                synthetic(context(4), old=8),
            ]
        )
        self.assertTrue(all_three["zen4_ready"])
        self.assertEqual(
            all_three["primary_patterns"],
            {
                "both_slower/within_band": 2,
                "both_slower/both_slower": 1,
            },
        )
        self.assertFalse(all_three["qualification_credit"])

    def test_disagreement_and_noisy_or_single_order_signals_stay_visible(self):
        for defect, expected in (
            ("first_only", "inconsistent"),
            ("original", "noisy_control"),
            ("one_order", "seat_sensitive"),
        ):
            report = result.replay(*synthetic(context(5), old=9, defect=defect))
            self.assertEqual(report["primary"]["A"], expected)
            self.assertTrue(report["alerts"])
            self.assertEqual(
                Counter(report["periods"].keys()), Counter(("A1", "B1", "B2", "A2"))
            )

    def test_period_swap_or_repetition_with_fresh_seal_fails(self):
        ctx, files, _ = synthetic(context(6))
        plan = cal.schedule(**ctx)
        lines = iter(files["samples.tsv"].splitlines(keepends=True))
        blocks = {
            p: b"".join(next(lines) for _ in trials)
            for p, trials in groupby(plan.requests(), lambda r: r.period)
        }
        self.assertIsNone(next(lines, None))
        for label in ("A1", "B2"):
            changed = files | {
                "samples.tsv": b"".join(
                    blocks[label] if k == "A2" else data for k, data in blocks.items()
                )
            }
            with self.assertRaisesRegex(ValueError, "timing observation"):
                result.replay(ctx, changed, result.seal(changed))
