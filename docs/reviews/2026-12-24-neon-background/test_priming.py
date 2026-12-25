"""Offline fixtures. Run with python3 -IB test_priming.py."""

from fractions import Fraction
from pathlib import Path
from statistics import median
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from priming import Batch, Work, check_condition, scored_excess, slow_share


class PrimingTest(unittest.TestCase):
    def setUp(self):
        self.work = {"A": Work("X", 1344, 80000), "B": Work("Y", 1388, 81600)}
        kinds = ["prime", "prime", "scored", "scored", "scored", "scored"] * 2
        self.rows = [
            Batch(i, kind, label, self.work[label])
            for i, (kind, label) in enumerate(zip(kinds, "BAABBA" "ABBAAB", strict=True))
        ]

    def check(self, rows, first="ABBA"):
        check_condition(rows, start=0, first_order=first, expected=self.work)

    def test_orders_and_assignments(self):
        self.check(self.rows)
        rev = [r._replace(ordinal=i) for i, r in enumerate(self.rows[6:] + self.rows[:6])]
        self.check(rev, "BAAB")
        # Same loop address is allowed. Physical files still have to match.
        self.work = {"A": Work("Y", 1344, 80000), "B": Work("X", 1344, 80000)}
        self.check([r._replace(work=self.work[r.label]) for r in self.rows])

    def test_missing_prime_in_either_quartet(self):
        with self.assertRaises(ValueError):
            self.check([r for i, r in enumerate(self.rows) if i not in (0, 6)])
        for i in (0, 1, 6, 7):
            with self.subTest(i=i), self.assertRaises(ValueError):
                self.check(self.rows[:i] + self.rows[i+1:])
            with self.subTest(phase=i), self.assertRaises(ValueError):
                bad = self.rows.copy()
                bad[i] = bad[i]._replace(kind="scored")
                self.check(bad)

    def test_mismatches(self):
        r = self.rows[0]
        for change in (r._replace(ordinal=1), r._replace(work=self.work["A"]),
                       r._replace(work=r.work._replace(visits=80000)),
                       r._replace(work=r.work._replace(loop_pc=1344))):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.check([change] + self.rows[1:])
        for i, j in ((0, 1), (2, 3), (6, 7), (9, 11)):
            bad = self.rows.copy()
            bad[i], bad[j] = bad[j]._replace(ordinal=i), bad[i]._replace(ordinal=j)
            with self.subTest(i=i), self.assertRaises(ValueError):
                self.check(bad)

    def test_different_files_are_required_even_at_the_same_position(self):
        self.work["B"] = self.work["A"]
        with self.assertRaises(ValueError):
            self.check([r._replace(work=self.work[r.label]) for r in self.rows])

    def test_slow_first(self):
        self.assertEqual(slow_share([(104, 100), (105, 100), (100, 105)]), Fraction(1, 3))
        for bad in ([], [(0, 1)], [(1, -2)], [(1.04, 1)]):
            with self.assertRaises(ValueError):
                slow_share(bad)

    def test_swap_quartets(self):
        # Synthetic one-sided priming. Only Y's first batch of a job costs extra.
        # U puts Y in the middle. In V its slow batch is the unscored lead prime.
        x, y, slow_y = ("X", 100), ("Y", 100), ("Y", 108)
        u = ((x, slow_y, y, x), (y, x, x, y))
        v = ((y, x, x, y), (x, y, y, x))
        original = [u, v]
        swapped = [(second, first) for first, second in original]
        self.assertEqual(scored_excess(original, {"Y"}), 1)
        self.assertEqual(scored_excess(swapped, {"Y"}), -1)
        self.assertEqual(scored_excess(original, {"X"}), 0)
        self.assertEqual(slow_share([(slow_y[1], v[0][0][1])]), 1)

        def pooled(conditions):
            gaps = []
            for pair in conditions:
                for _, (file, a), (_, b), _ in pair:
                    if file == "Y":
                        gaps.append(abs(a - b) / min(a, b))
            return median(gaps)

        self.assertEqual(pooled(original), pooled(swapped))
        with self.assertRaises(ValueError):
            scored_excess([(u[0], (slow_y, *v[1]))], {"Y"})  # prime included
        with self.assertRaises(ValueError):
            scored_excess([u], {"Y"})  # no eligible second quartet


if __name__ == "__main__":
    unittest.main()
