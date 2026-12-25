import csv
import gzip
import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from itertools import product
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from replay import validate
from pilot import (BUILDS, CASES, DRIVER, EXTRA, FIELDS, HERE, ORDER, TARGET, analyze,
                   calibrate, control_ok, durations, fingerprint, label, measure_block, schedule, summarize)


def rows(case=TARGET, ratio=lambda order, d: 1, blocks=1):
    return [(*case, i, d, j, order, 20000*d, 20000*d, 20000*d, 100000*d,
             round(100000*d*ratio(order, d)), "neon", "neon")
            for i, d, (j, order) in product(BUILDS, durations(case), enumerate(ORDER * blocks))]


def metadata(mode="candidate"):
    a = {f"tools/elementwise/{name}": "c"*64 for name in DRIVER}
    a["src/SIMD.cr"] = "a"*64
    b = {**a, "src/SIMD.cr": "b"*64} if mode == "candidate" else a.copy()
    return dict(comparison=mode, injection=False, mask=None, grid="target", blocks=1,
                A_files=a, B_files=b, A_sources=fingerprint(a), B_sources=fingerprint(b),
                routes={label(TARGET): ["neon", "neon"]})


class PilotTest(unittest.TestCase):
    def test_grid(self):
        self.assertEqual(len(set(CASES)), 56)
        self.assertEqual(len(set(EXTRA)), 48)
        self.assertEqual(sum(len(rows(c)) for c in CASES), 2304)

    def test_calibration_and_scheduling(self):
        order = []
        case = ("add", 16384, 8, "default")

        def runner(side):
            def run(_, reps):
                order.append(side)
                return reps * 1000, reps, "neon"
            return run
        reps = calibrate({s: runner(s) for s in "AB"}, case, 150, "BA")
        self.assertGreaterEqual(reps, 500)
        self.assertEqual(order[:4], list("BAAB"))
        self.assertEqual([d for _, _, d in schedule(TARGET, 0)][:4], [1, 2, 2, 1])
        self.assertEqual([d for _, _, d in schedule(TARGET, 1)][:4], [2, 1, 1, 2])
        with self.assertRaises(ValueError):
            summarize(case, rows(case), 1)  # 100 µs is short for 16K.

    def test_short_bracket_repeats_entire_block(self):
        calls = []
        def worker(case, count, nominal):
            calls.append(count)
            return (49000 if len(calls) == 3 else 100000), count, "neon"
        pair = {"A": worker, "B": worker}
        meta = {}
        rows = measure_block(pair, TARGET, 1, 0, 20000, False, meta)
        self.assertEqual((len(calls), len(rows)), (64, 16))
        self.assertTrue(all(row[9] == row[5] * 40000 for row in rows))
        self.assertEqual(meta["short_blocks"][0]["shortest_ns"], 49000)
        always_short = lambda case, count, nominal: (49000, count, "neon")
        with self.assertRaises(RuntimeError):
            measure_block(dict(A=always_short, B=always_short), TARGET, 1, 0, 20, False, {})

    def test_broken_rows(self):
        grid = rows()
        for data in [grid[:-1], grid + grid[:1], grid[:-1] + grid[:1], []]:
            with self.assertRaises(ValueError):
                summarize(TARGET, data, 1)
        with self.assertRaises(ValueError):
            analyze((TARGET,), {TARGET: grid, EXTRA[0]: []}, 1)

    def test_order_and_duration_visible(self):
        for score in [lambda order, d: .90 if order == "AB" else 1.10,
                      lambda order, d: 1.05 if d == 2 else 1.0]:
            result = summarize(TARGET, rows(ratio=score), 1)
            for order, d in product(("AB", "BA"), (1, 2)):
                self.assertEqual(result["scores"][f"{order}-{d}"], score(order, d))

    def test_one_case_slower_even_under_four_percent(self):
        other = ("add", 8, 0, "default")
        data = {TARGET: rows(ratio=lambda *_: 1.03), other: rows(other)}
        report = analyze((TARGET, other), data, 1)
        target = report[label(TARGET)]
        self.assertEqual(target["result"], "slower")
        self.assertEqual(target["ratio"], 1.03)
        self.assertEqual(target["blocks_slower"], 3)
        self.assertEqual(report[label(other)]["result"], "uncertain")

    def test_clustered_by_restart_and_build(self):
        # Duration and order replicas carry no independent information.
        grid = [(*r[:12], r[11] * (9 + r[4] - 1) // 10, *r[13:]) for r in rows(blocks=9)]
        result = summarize(TARGET, grid, 9)
        self.assertEqual(result["ci95"], [.9, 1.1])
        self.assertEqual(result["blocks"], 27)
        self.assertEqual(result["blocks_faster"], 9)
        self.assertEqual(result["blocks_slower"], 9)

    def test_injection_requires_extra_work(self):
        with self.assertRaises(ValueError):
            summarize(TARGET, rows(ratio=lambda *_: 1.05), 1, True)

    def test_archived_shard_name(self):
        meta = metadata()
        for side in ("A", "B"):
            files = meta[side + "_files"]
            files["src/simd.cr"] = files.pop("src/SIMD.cr")
            meta[side + "_sources"] = fingerprint(files)
        validate(meta, (TARGET,), {TARGET: rows()})
        meta["A_files"]["src/SIMD.cr"] = "a"*64
        meta["A_sources"] = fingerprint(meta["A_files"])
        with self.assertRaises(ValueError):
            validate(meta, (TARGET,), {TARGET: rows()})

    def test_source_integrity(self):
        data = {TARGET: rows()}
        for mode in ("candidate", "identical"):
            meta = metadata(mode)
            validate(meta, (TARGET,), data)
            for change in [dict(mask="all"), dict(B_sources="xyz"), dict(B_sources="b"*64),
                           dict(A_sources="0"*64, B_sources="0"*64), dict(comparison="injected"),
                           dict(routes={label(TARGET): ["avx2", "avx2"]})]:
                with self.assertRaises(ValueError):
                    validate({**meta, **change}, (TARGET,), data)
            meta["comparison"] = "identical" if mode == "candidate" else "candidate"
            with self.assertRaises(ValueError):
                validate(meta, (TARGET,), data)

    def test_injection_adjusted_per_call(self):
        for ratio, expected in [(1.05, True), (1.11, False), (1, False)]:
            grid = rows(ratio=lambda *_: ratio)
            data = {TARGET: [(*r[:10], r[9]*21//20, *r[11:]) for r in grid]}
            target = analyze((TARGET,), data, 1, True)[label(TARGET)]
            self.assertEqual(control_ok(target, True), expected)

    def test_isolated_replay(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            cmd = [sys.executable, "-I", HERE / "replay.py", folder]
            meta = metadata()
            raw = folder / "pairs.csv.gz"
            with gzip.open(raw, "wt", newline="") as out:
                csv.writer(out).writerows([FIELDS, *rows()])
            meta["pairs_sha256"] = hashlib.sha256(raw.read_bytes()).hexdigest()
            meta["cases"] = analyze((TARGET,), {TARGET: rows()}, 1)
            (folder / "results.json").write_text(json.dumps(meta))
            subprocess.run(cmd, check=True, capture_output=True)
            result = subprocess.run([*cmd, "--candidate", HERE.parents[1]], capture_output=True)
            self.assertIn(b"source mismatch", result.stderr)
            raw.write_bytes(b"changed")
            self.assertIn(b"changed pairs", subprocess.run(cmd, capture_output=True).stderr)


if __name__ == "__main__":
    unittest.main()
