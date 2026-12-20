"""The paired overlay replaces only four authenticated kernel vectors per mode."""
from copy import deepcopy
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parent))
import baseline_static_fixture as fixture
import entry_scope
import pilot_sources
import pilot_static as pilot
from test_baseline_static_fixture import commitments
from test_state_walk import Fixture


class PilotStatic(unittest.TestCase):
    def test_patch_preserves_originals_and_residuals(self):
        index, rows = fixture.inventory(fixture.PATH)
        second, joined = fixture.inventory(pilot.PATH)
        self.assertEqual(rows, joined)
        self.assertEqual(index.keys(), second.keys())
        self.assertEqual(sum(map(len, rows.values())), 1128)
        for mode, group in rows.items():
            with self.subTest(mode=mode):
                key = fixture.PREFIX+mode
                before, after = index[key], second[key]
                self.assertEqual(after["pilot"]["source"], pilot_sources.PILOT)
                self.assertEqual(after["pilot"]["h1"], before["sha256"])
                self.assertEqual(after["pilot"]["fixture"], pilot.SHA256)
                self.assertNotEqual(after["sha256"], before["sha256"])
                base = fixture.mode(fixture.PATH, mode, before, group)
                edit = fixture.mode(pilot.PATH, mode, after, group)
                self.assertEqual({n for n in group if base[n] != edit[n]}, pilot.EDITED)
                self.assertTrue(all(base[n]["body"] != edit[n]["body"] for n in pilot.EDITED))
                with self.assertRaises(ValueError):
                    fixture.mode(pilot.PATH, mode, before, group)
                with self.assertRaises(ValueError):
                    fixture.mode(fixture.PATH, mode, after, group)
                # A mutable return must never become the next caller's approved facts.
                name = min(pilot.EDITED)
                edit[name]["checks"]["call"].clear()
                self.assertNotEqual(edit, fixture.mode(pilot.PATH, mode, after, group))
        self.assertEqual((index, rows), fixture.inventory(fixture.PATH))

    def test_pinned_bytes_before_cached_reuse(self):
        with self.assertRaisesRegex(ValueError, "wrong pilot baseline"):
            pilot.overlay(pilot.PATH, {}, fixture.PREFIX, "0"*64)
        with TemporaryDirectory() as area:
            target = Path(area)/pilot.PATH.name
            target.write_bytes(pilot.PATH.read_bytes())
            fixture.inventory(target)
            for bad in (fixture.PATH.read_bytes(), target.read_bytes()+b"\0"):
                target.write_bytes(bad)
                with self.assertRaisesRegex(ValueError, "wrong pilot static fixture"):
                    fixture.inventory(target)

    def test_stable_support_ids_with_side_specific_case_counts(self):
        base = entry_scope.scopes()
        trial = pilot.scopes()
        # Case deltas from the independent COFF inventory. Moving the cleanup
        # to the source argument adds one widening case in S3, S4 and M1.
        deltas = {
            "S1": (1, 1, 7, 1), "S2": (1, 1, 7, 1), "S3": (1, 2, 1, 0),
            "S4": (0, 1, 0, 0), "M1": (0, 1, 0, 0),
            "M2": (0, 1, 1, 0), "M3": (0, 1, 1, 0),
        }
        kernels = ("fp16_to_f32_f16c_128", "fp16_to_f32_avx512",
                   "fp16_from_f32_avx512", "fp16_dot_f32_avx2_f16c_fma")
        self.assertEqual(trial.keys(), deltas.keys())
        self.assertEqual(sum(map(len, trial.values())), 4140)
        changes = 0
        for mode, rows in trial.items():
            self.assertEqual(rows.keys(), base[mode].keys())
            counts = {}
            different = set()
            for uid, row in rows.items():
                old = base[mode][uid]
                if old == row:
                    continue
                name, _, kind, _ = row["key"][4:]
                different.add((name,kind))
                self.assertNotEqual(row["expected"], old["expected"])
                self.assertEqual(dict(old,expected=row["expected"],count=row["count"]), row)
                if row["count"] != old["count"]:
                    self.assertEqual(kind, "synthetic")
                    changes += 1
                if kind == "synthetic":
                    method = name.split("<", 1)[0].split("::")[-1]
                    self.assertNotIn(method, counts)
                    counts[method] = row["count"] - old["count"]
            self.assertEqual(different, {(n,k) for n in pilot.EDITED for k in ("static","synthetic")})
            self.assertEqual(counts, dict(zip(kernels, deltas[mode], strict=True)), mode)
        self.assertEqual(changes, 17)
        self.assertEqual(base, entry_scope.scopes())

    def test_residual_field_change_despite_identical_mismatch_indices(self):
        pred = Fixture("53 4883ec20 31db 4883c420 5b c5f877 c3", "01050200 0532 0130").derive()
        facts, rows = commitments(pred)
        checked = fixture.reconcile({"run":pred}, facts, rows)["run"][1]["cases"]
        other = deepcopy(pred)
        target = other["cases"][checked["mismatches"][0]]
        target[-1] = ["rip"]
        self.assertEqual(fixture.state_walk.projection(other), checked)
        with self.assertRaisesRegex(ValueError, "prediction differs"):
            fixture.reconcile({"run":other}, facts, rows)
