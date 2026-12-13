from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import qualify as q
from test_pilot import rows
from pilot import label, summarize


def fixture():
    result = {}
    for run in q.RUNS:
        for role in q.ROLES:
            report = result[f"{run}-{role}"] = {}
            for case in q.cases_for("adv1", role):
                value = .95 if role == "comparison" else 1
                report[label(case)] = dict(ci95=[value, value], groups={"AB": [value, value]})
                if role.endswith("-extra"):
                    report[label(case)]["raw"] = [1.05, 1.05]
    return result


class Decisions(unittest.TestCase):
    def test_grids(self):
        self.assertEqual([len(q.grid(t)) for t in q.TRIALS], [48, 18, 10])
        self.assertEqual([len(q.cases_for(t, "trial")) for t in q.TRIALS], [4, 1, 1])
        with self.assertRaises(ValueError):
            q.route("avx512", ("add", 16, 8, "avx512"), 1, "AVX2 | AVX512 | BMI2")
        for role, routes in [("base", ["scalar", "scalar"]), ("trial", ["neon", "neon"]),
                             ("comparison", ["scalar", "neon"])]:
            plan = dict(trial="adv1", sources=[{}, {}], features="NEON")
            decl = q.declaration(plan, 1, role)
            self.assertEqual(decl["routes"]["mul_i32 4 0 default"], routes)

    def test_comparison_and_controls(self):
        plan = dict(trial="adv1")
        data = fixture()
        self.assertFalse(q.verdict(plan, data))
        key = "mul_i32 4 0 default"
        for role in ("base", "base-extra", "trial", "trial-extra", "comparison"):
            data = fixture()
            for run in q.RUNS:
                data[f"{run}-{role}"][key]["groups"]["AB"] = [1.06, 1.06]
            self.assertTrue(q.verdict(plan, data))
        data = fixture()
        data["2-base-extra"][key]["raw"] = [1, 1.05]
        data["1-trial"]["mul_u32 4 8 default"]["ci95"] = [.98, .99]
        data["2-comparison"]["mul_i32 3 8 default"]["ci95"] = [.99, 1.041]
        data["1-comparison"][key]["ci95"] = [.98, 1]
        for i in q.RUNS:
            data[f"{i}-comparison"]["mul_u32 33 0 default"]["ci95"] = [1.001, 1.01]
        self.assertEqual(len(q.verdict(plan, data)), 5)

    def test_bias_by_order_or_duration(self):
        for by_order in (True, False):
            for run in q.RUNS:
                def score(order, d):
                    if (order == "AB" if by_order else d == 1):
                        return .9
                    return 1.14 if (d == run if by_order else (order == "AB") == (run == 1)) else 1.02
                c = ("mul_i32", 4, 0, "default")
                pairs = [(*r[:-2], "scalar", "neon") for r in rows(c, score)]
                s = summarize(c, pairs, 1, expected_routes=("scalar", "neon"))
                self.assertLess(s["ci95"][1], 1)
                self.assertGreater(s["groups"]["BA" if by_order else "2"][0], 1.04)
                with self.assertRaises(ValueError):
                    summarize(c, rows(c), 1, expected_routes=("scalar", "neon"))
                with self.assertRaises(ValueError):
                    summarize(c, pairs, 1, True, expected_routes=("scalar", "neon"))

    def test_duplicate_samples(self):
        seen = set()
        q.unique_sample({0: rows()}, seen)
        with self.assertRaises(ValueError):
            q.unique_sample({0: rows()[::-1]}, seen)
