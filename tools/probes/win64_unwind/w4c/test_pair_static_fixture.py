"""Offline checks for authenticated Gate A references and linked-state comparisons."""
from copy import deepcopy
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pair_static_fixture as fixture
import prerequisite_static as static
import production
from w1a_binary import EXECUTE, READ, Section, Symbol


class PairStaticFixture(unittest.TestCase):
    def test_scoped_inventory(self):
        for pair, sides in fixture.PAIRS.items():
            index, rows = static.inventory(fixture.PATH, pair)
            self.assertEqual(set(rows), {(s,m) for s in sides for m in static.layout.MODES})
            for (side, label), group in rows.items():
                prefix = pair+"/"+side
                item = index[prefix+"/23/"+label]
                facts = fixture.mode(fixture.PATH, static.INDEX, prefix, label, item, group)
                self.assertEqual(len(static.kernels(facts)), 6)
            group.clear()
            with self.assertRaisesRegex(ValueError, "changed pair identity"):
                fixture.mode(fixture.PATH, static.INDEX, prefix, label, item, group)

    def test_changed_fixture_fails_before_decompression(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/fixture.PATH.name
            path.write_bytes(fixture.PATH.read_bytes())
            static.inventory(path, "p-g")
            path.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "wrong paired static fixture"):
                static.inventory(path, "p-g")

    def test_relocation_and_instruction_commitments(self):
        code = Section(Path("source.obj"), 1, ".text", EXECUTE|READ, 6, b"\xe8"+bytes(4)+b"\xc3")
        root = Symbol("entry", code, 0, 2, True)
        code.symbols = [root]
        code.relocs[1] = (4, Symbol("target", None, 0, 2, True))
        body = production._body(root, {})
        facts = {"entry": dict(body=fixture.body_digest(body))}
        self.assertEqual(fixture.authenticate(facts, {"entry":root}, {}), {"entry":body})
        for changed in (body._replace(unwind=b"bad"), body._replace(code=b"\xc3"),
                        body._replace(refs=(body.refs[0]._replace(name="other"),))):
            facts["entry"]["body"] = fixture.body_digest(changed)
            with self.assertRaisesRegex(ValueError, "COFF differs"):
                fixture.authenticate(facts, {"entry":root}, {})

    def test_relocated_state_and_ledger_are_separate_obligations(self):
        pred = dict(cases=[[128,"instruction",0,None,0,[]]], states=[[0,[],[],[],0]],
                    depth=0, saves={}, successors=[[]], linked={"start":128})
        cases = static.state_walk.projection(pred)
        fact = dict(checks={}, projection=fixture.digest(fixture.encode(cases)),
                    states=fixture.state_digest(pred,128))
        pred["linked"]["start"] = pred["cases"][0][0] = 512
        self.assertEqual(fixture.obligation(fact, pred, "entry")["cases"], cases)
        altered = deepcopy(pred)
        altered["states"][0][-1] = 1
        for bad_ref, bad_pred in ((fact, altered), (dict(fact, projection="0"*64), pred)):
            with self.assertRaisesRegex(ValueError, "prediction differs"):
                fixture.obligation(bad_ref, bad_pred, "entry")
