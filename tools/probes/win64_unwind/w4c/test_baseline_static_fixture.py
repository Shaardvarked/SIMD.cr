"""Exercise the public H1 reference path without any private archive."""
from copy import deepcopy
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import baseline_static_fixture as fixture
from inventory import digest, encode
from test_state_walk import Fixture


def commitments(pred):
    cases = fixture.state_walk.projection(pred)
    base = pred["linked"]["start"]
    fact = dict(projection=digest(encode(cases)), states=fixture.shared.state_digest(pred, base),
                checks={}, metadata=fixture.metadata("uid", pred))
    return {"run":fact}, {"run":dict(link_key="uid")}


class BaselineStaticFixture(unittest.TestCase):
    def test_h1_scope_and_index(self):
        index, rows = fixture.inventory(fixture.PATH)
        self.assertEqual(rows.keys(), fixture.layout.MODES.keys())
        self.assertEqual(sum(map(len, rows.values())), 1128)
        for mode, group in rows.items():
            item = index[fixture.PREFIX+mode]
            facts = fixture.mode(fixture.PATH, mode, item, group)
            self.assertEqual(group.keys(), facts.keys())
            detached = [k for k,r in group.items() if r["role"] == "uncalled scalar"]
            self.assertEqual(len(detached), 12 if mode in ("M2","M3") else 0)
            self.assertTrue(all(facts[k]["states"] and facts[k]["checks"]["unwind"]
                                for k in detached))
            bad = dict(item, dependencies=dict(ledger="0"*64))
            with self.assertRaisesRegex(ValueError, "changed H1 identity"):
                fixture.mode(fixture.PATH, mode, bad, group)
            group.popitem()
            with self.assertRaisesRegex(ValueError, "changed H1 identity"):
                fixture.mode(fixture.PATH, mode, item, group)

    def test_approval_checks_actual_file_before_decompression(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/fixture.PATH.name
            path.write_bytes(fixture.PATH.read_bytes())
            fixture.inventory(path)
            path.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "wrong H1 static fixture"):
                fixture.inventory(path)

    def test_position_checks_cannot_mutate_the_verified_cache(self):
        index, rows = fixture.inventory(fixture.PATH)
        args = (fixture.PATH, "M3", index[fixture.PREFIX+"M3"], rows["M3"])
        facts = fixture.mode(*args)
        name = next(iter(facts))
        facts[name]["checks"]["unwind"].clear()
        self.assertTrue(fixture.mode(*args)[name]["checks"]["unwind"])

    def test_metadata_moves_with_the_linked_body(self):
        pred = Fixture("53 4883ec20 31db 4883c420 5b c5f877 c3", "01050200 0532 0130").derive()
        facts, rows = commitments(pred)
        pred["linked"]["start"] += 128
        for case in pred["cases"]:
            case[0] += 128
        for field in ("late", "exits"):
            pred[field] = [pc+128 for pc in pred[field]]
        obligations = fixture.reconcile({"run":pred}, facts, rows)
        self.assertEqual(obligations["run"][0], "uid")
        self.assertEqual(pred["key"], "uid")
        self.assertEqual(len(obligations["run"][1]["cases"]["mismatches"]), 2)
        for name, value in (("late", []), ("exits", []), ("unwind", "")):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "linked H1 metadata"):
                fixture.reconcile({"run":dict(pred, **{name:value})}, facts, rows)
        with self.assertRaisesRegex(ValueError, "linked H1 metadata"):
            fixture.reconcile({"run":pred}, facts, {"run":dict(link_key="other")})

    def test_clean_cold_return_has_both_state_and_graph_checks(self):
        image = Fixture("4883ec28 e800000000 cc", "01040100 04420000")
        image.call(5, "__crystal_raise_overflow")
        pred = image.derive()
        facts, rows = commitments(pred)
        checked = fixture.reconcile({"run":pred}, facts, rows)["run"][1]["cases"]
        self.assertEqual(checked["observations"], [[2,1,4,9]])
        self.assertFalse(checked["mismatches"])
        for column, value in ((1,"post_call"), (4,40)):
            altered = deepcopy(pred)
            altered["cases"][-1][column] = value
            self.assertEqual(fixture.state_walk.projection(altered), checked)
            with self.assertRaisesRegex(ValueError, "prediction differs"):
                fixture.reconcile({"run":altered}, facts, rows)
        facts["run"]["projection"] = "0"*64
        with self.assertRaisesRegex(ValueError, "prediction differs"):
            fixture.reconcile({"run":pred}, facts, rows)
        with self.assertRaisesRegex(ValueError, "H1 prediction scope"):
            fixture.reconcile({}, facts, rows)
