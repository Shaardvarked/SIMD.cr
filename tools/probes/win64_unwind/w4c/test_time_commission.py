"""The timing build marker commissions a new set of images without launching them."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import commission
import inventory


class TimingBuildRequest(unittest.TestCase):
    def test_isolated_build(self):
        marker = "[w4-build-only] [w4-time-build]"
        self.assertTrue(commission.timing_request(marker))
        self.assertFalse(commission.timing_request("[w4-build-only] [w4-observers]"))
        self.assertIn(marker, (inventory.ROOT / inventory.WORKFLOW).read_text())
        for other in ("[w4-time-build]", marker.upper(), marker + " [w4-pilot]", marker + " [w4-time]"):
            with self.assertRaises(ValueError):
                commission.timing_request(other)

    def test_equal_images_distinct_allocations(self):
        records = {
            lane: dict(inventory=dict(stack="stack", allocation=lane), timing={"pilot": {"M3": "a"}})
            for lane in inventory.LANES
        }
        self.assertEqual(commission.compare(records), [])
        altered = deepcopy(records)
        altered["repeat"]["timing"]["pilot"]["M3"] = "b"
        self.assertEqual(commission.compare(altered), ["timing executable hashes"])
        records["repeat"] = records["first"]
        self.assertEqual(commission.compare(records), ["allocation"])
