"""Independent H1/pilot product selection and projection controls."""

from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import entry_products as entry
import guards
from inventory import digest, encode
import path_sites
import pilot_products as products
import pilot_sources
import supplement_inputs


class ObserverPair(unittest.TestCase):
    def test_distinct_images_and_common_guard(self):
        base = entry.reference()
        left = products.reference("H1")
        right = products.reference("pilot")
        self.assertEqual(digest(encode(base)), entry.REFERENCE)
        self.assertEqual(base["all_images"], left["all_images"])
        self.assertEqual(left["work"], right["work"])
        self.assertEqual(set(left["all_images"]), set(right["all_images"]))
        self.assertEqual(set(left["all_images"].values()) & set(right["all_images"].values()),
                         {left["all_images"]["guard/S1"]})
        for field in ("build_products", "supplemental", "status_set", "commission", "fixture"):
            self.assertNotEqual(left[field], right[field])
        for side, ref in zip(("H1", "pilot"), (left, right)):
            self.assertEqual(ref["build"]["run"], 50570550451)
            self.assertEqual(ref["source"], pilot_sources.SIDES[side])
            self.assertEqual(digest(encode(ref["status_images"])), ref["status_set"])
            for mode,pair in ref["path_pairs"].items():
                self.assertEqual(pair["plain"], ref["all_images"]["plain/" + mode])
                self.assertEqual(pair["marked"], ref["all_images"]["companion/" + mode])
                self.assertEqual(ref["status_images"][mode], ref["all_images"]["status/" + mode])

    def test_linked_entries_preserve_exact_workloads(self):
        from copy import deepcopy

        pair = products._commission("H1")["numerical_entries"]["M1"]
        left = dict(image="a", assignment="first", entries=pair["H1"], batches=[1, 2])
        right = dict(image="b", assignment="second", entries=pair["pilot"], batches=[1, 2])
        check = products.check_numerical_inputs
        check("M1", left, right)
        check("S1", left, dict(right, entries=left["entries"]))
        for mode, a, b in (
            ("M2", left, right),
            ("M1", right, left),
            ("M1", left, left),
            ("M1", left, dict(right, batches=[2, 1])),
            ("M1", left, dict(right, entries={})),
        ):
            with self.assertRaises(ValueError):
                check(mode, a, b)
        for side in (0, 1):
            for name in pair["H1"]:
                for lane in ("plain", "trace"):
                    a, b = deepcopy((left, right))
                    (a, b)[side]["entries"][name][lane]["rva"] += 1
                    with self.assertRaisesRegex(ValueError, "uncommissioned"):
                        check("M1", a, b)
        a, b = deepcopy((left, right))
        for row in (a, b):
            row["entries"]["bf16_dot_f32_avx512bf16"]["traced_sites"][0] += 16
        with self.assertRaisesRegex(ValueError, "uncommissioned"):
            check("M1", a, b)

    def test_unreviewed_reference(self):
        raw = products.FILE.read_bytes()
        with patch.object(products,"FILE") as changed:
            changed.read_bytes.return_value = raw + b" "
            for lookup in (products.reference, products.bounds):
                with self.assertRaisesRegex(ValueError,"pilot product reference"):
                    lookup("pilot")
        for unknown in (None, "G", "Pilot"):
            with self.assertRaisesRegex(ValueError, "unknown observer side"):
                products.reference(unknown)

    def test_reject_spliced_observer_before_inspecting_files(self):
        ref = products.reference("pilot")
        other = products.reference("H1")
        for key in ("side","source","all_images","path_pairs","status_images","build_products","commission"):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError,"changed observer reference"):
                products.verify(None, dict(ref, **{key: other[key]}), {})

    def test_build_binds_both_observers_to_one_side(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            guard = root/"controls/guards"/guards.BINARY
            guard.parent.mkdir(parents=True)
            guard.write_bytes(b"guard fixture")
            for side in pilot_sources.SIDES:
                folder = root/side
                with patch.object(entry.commission_observers, "build") as path, \
                        patch.object(entry.public_process, "commission") as public, \
                        patch.object(entry, "check_products") as check:
                    products.build(folder, {}, {}, side)
                    path.assert_called_once_with(folder, {}, {}, side=side)
                    public.assert_called_once_with(folder/"observers", {}, side=side)
                    check.assert_called_once_with(folder, products.reference(side))
                    self.assertEqual((folder/"guard"/guards.BINARY).read_bytes(), guard.read_bytes())

    def test_trial_mapping_and_rederived_report(self):
        for side in pilot_sources.SIDES:
            ref = products.reference(side)
            with patch.object(entry, "verify") as verify:
                verify.return_value = dict(commission=ref["commission"])
                products.verify(None, ref, {})
                trial = verify.call_args.kwargs["trial"]
                if side == "pilot":
                    self.assertEqual(digest(encode(trial)), ref["fixture"])
                else:
                    self.assertIsNone(trial)
                verify.return_value = dict(commission="a"*64)
                with self.assertRaisesRegex(ValueError, "different commissioned observer proof"):
                    products.verify(None, ref, {})

    def test_marker_ids_survive_distinct_ordinal_and_offset_changes(self):
        left = products.bounds("H1")
        right = products.bounds("pilot")
        before = path_sites.manifest()
        after = pilot_sources.fixture()["paths"]["modes"]
        total = shifted = changed = 0
        for mode, bound in left.items():
            self.assertEqual(right[mode]["kernels"], bound["kernels"])
            self.assertEqual(right[mode]["sites"].keys(), bound["sites"].keys())
            for i,row in bound["sites"].items():
                new = right[mode]["sites"][i]
                old_marker = before[mode]["sites"][str(i)]
                marker = after[mode]["sites"][str(i)]
                self.assertEqual(marker, dict(old_marker, ordinal=marker["ordinal"]))
                self.assertEqual(new, dict(row, pc=new["pc"]))
                self.assertEqual(new["name"], marker["name"])
                total += 1
                shifted += marker != old_marker
                changed += new != row
        self.assertEqual((total, shifted, changed), (450, 23, 15))
        self.assertEqual(supplement_inputs.load()[1], left)
        for mode in ("S1", "S2"):
            k = right[mode]["kernels"]["fp16_from_f32_avx512"]
            width, site = k["generated"]
            self.assertEqual((width, right[mode]["sites"][site]["pc"]), (8, 1632))
