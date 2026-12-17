"""Regression tests for the boundary between stack discovery and controls."""
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

sys.path.insert(0, str(Path(__file__).resolve().parent))
import controls as c


class Controls(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.ctx = dict(run=42, attempt=1)
        self.pins = json.loads(c.PINS.read_bytes())
        self.record = dict(c.inv.header(self.ctx, "first"), allocation="a"*32,
                           stack=next(iter(json.loads(c.PINS.read_text())["profiles"].values()))["stack"],
                           cpu=c.inv.cpu.inventory("AuthenticAMD", 1, [1,0,0,0,0,0,0,0]))

    def test_preflight(self):
        plan = c.admit(self.record, self.ctx, "first", self.pins)
        self.assertFalse(plan["h1_execution"])
        self.assertEqual(len(set(plan["layouts"])), 14)
        self.assertEqual(sum(plan["strict"].values()), 258)
        for field, value in self.record["stack"].items():
            with self.subTest(field=field), self.assertRaises(ValueError):
                record = dict(self.record, stack={**self.record["stack"], field:value+"1"})
                c.admit(record, self.ctx, "first", self.pins)
        with patch.dict(os.environ, W3_SIDE="baseline"), self.assertRaises(ValueError):
            c.admit(self.record, self.ctx, "first", self.pins)
        with self.assertRaises(ValueError):
            c.admit(self.record, self.ctx, "repeat", self.pins)

    def test_distinct_stacks_cannot_be_spliced(self):
        profiles = json.loads(c.PINS.read_bytes())["profiles"]
        stacks = [p["stack"] for p in profiles.values()]
        self.assertEqual(len(stacks), 2)
        approvals = [c.admit(dict(self.record, stack=v), self.ctx, "first", self.pins) for v in stacks]
        self.assertNotEqual(approvals[0]["stack"], approvals[1]["stack"])
        for key in stacks[0]:
            if stacks[0][key] != stacks[1][key]:
                hybrid = {**stacks[0],key:stacks[1][key]}
                with self.subTest(field=key), self.assertRaisesRegex(ValueError, "unreviewed Windows stack"):
                    c.admit(dict(self.record, stack=hybrid), self.ctx, "first", self.pins)

    def test_fixture_assignment(self):
        plan = c.admit(self.record, self.ctx, "first", self.pins)["standalone"]
        results = dict(frames=dict(states=dict(calibration=290,legacy=41), seeds=2, launches=4,
                                   masks=["plain","masked"], isolated_fields=20),
                       direct=dict(sequences=104, calls=1664, echoes=64, aliases=32, status=1),
                       guards=dict(calibrations=[dict(boundary=b, exit=86) for b in ("start","end")]))
        c.check_counts(plan,results)
        for group, dirty in (("frames", {"seeds":1}), ("direct", {"calls":16}),
                             ("guards", {"calibrations":[dict(boundary="end", exit=86)]})):
            with self.subTest(group=group), self.assertRaises(ValueError):
                c.check_counts(plan,{**results,group:{**results[group],**dirty}})

    def archive(self, name, bad=False, extra=False):
        archive = self.root / "test.zip"
        data = {"strict.zip":b"strict", "assignment.json": b"lanes", "fixtures.json":b"tests", name:b"object"}
        listing = c.encode(dict(strict={"listing":"test"}, files={k:c.digest(v) for k,v in data.items()}))
        with ZipFile(archive, "w") as z:
            z.writestr("files.json", listing)
            if extra:
                z.writestr("other", b"extra")
            if bad:
                data[name] = b"wrong"
            for key, value in data.items():
                z.writestr(key, value)
        return archive,dict(digest="sha256:"+c.sha(archive),listing=c.digest(listing))

    def test_archive(self):
        name="layouts/startup/S1/objects/0000.obj"
        archive, expected = self.archive(name)
        out = self.root/"out"
        self.assertEqual(c.unpack(archive, out, expected), {"listing":"test"})
        self.assertEqual((out/name).read_bytes(), b"object")
        for key in ("digest", "listing"):
            with self.assertRaises(ValueError):
                c.unpack(archive, self.root/key, {**expected, key:"a"*64})
        for idx, (path,bad,extra) in enumerate([(name,True,False),(name,False,True),
                                              ("layouts/../escape",False,False),
                                              ("layouts/dir\\bad",False,False),
                                              ("layouts//bad",False,False)]):
            archive, expected = self.archive(path,bad,extra)
            with self.subTest(path=path), self.assertRaises(ValueError):
                c.unpack(archive,self.root/str(idx),expected)

    def test_preflight_before_standalone_and_no_h1_execution(self):
        dest=self.root/"controls"
        def capture(folder):
            self.assertTrue((dest/"assignment.json").is_file())
            folder.mkdir()
        with (patch.dict(os.environ, GITHUB_JOB="first", GITHUB_OUTPUT=str(self.root/"output")),
              patch.object(c.inv, "actions_context", return_value=self.ctx),
              patch.object(c.libraries, "preflight") as pins,
              patch.object(c.libraries, "strict", return_value={}) as links,
              patch.object(c.libraries, "layouts") as layouts,
              patch.object(c, "strict", return_value={}) as strict,
              patch.object(c, "fixtures", return_value={"group":"synthetic"}) as groups,
              patch("capture.build", side_effect=capture) as build,
              patch.object(c.subprocess, "run", side_effect=AssertionError("unexpected process"))):
            (self.root/c.inv.MEMBER).write_bytes(c.encode(self.record))
            c.collect(dest,self.root)
            self.assertEqual((self.root/"output").read_text().splitlines()[0],
                             "assignment="+c.sha(dest/"assignment.json"))
            strict.assert_called_once()
            groups.assert_called_once_with(dest,self.record,c.admit(self.record,self.ctx,"first",self.pins),
                                           replay=False)
            build.assert_called_once_with(dest/"layouts")
            pins.assert_called_once_with(self.pins, self.record["stack"]["image_version"])
            links.assert_called_once_with(self.pins, self.record["stack"]["image_version"], self.root/"w3-strict")
            layouts.assert_called_once_with({}, dest/"layouts")
            pins.side_effect = ValueError("library rejected")
            with self.assertRaisesRegex(ValueError, "library rejected"):
                c.collect(self.root/"changed", self.root)
            strict.assert_called_once()
            groups.assert_called_once()
            self.record["stack"]["image_version"] = "1.2.3"
            (self.root/c.inv.MEMBER).write_bytes(c.encode(self.record))
            with self.assertRaisesRegex(ValueError, "unreviewed Windows stack"):
                c.collect(self.root/"wrong", self.root)
            strict.assert_called_once()
            build.assert_called_once()

    def test_lane_reuse_and_library_drift(self):
        def row(stack, library, nonce, result):
            return dict(assignment=dict(stack=stack), layouts=dict(libraries={"x.lib":library}),
                        fixtures=dict(direct=dict(challenge=nonce, process=dict(result=result))))

        first = row("a", "x", "n1", "r1")
        def check(*values):
            c.check_lanes({"first":first, "repeat":row(*values)})

        check("a", "x", "n2", "r2")
        check("b", "y", "n2", "r2")
        with self.assertRaisesRegex(ValueError, "same-stack library drift"):
            check("a", "y", "n2", "r2")
        with self.assertRaisesRegex(ValueError, "reused direct"):
            check("a", "x", "n1", "r2")
        with self.assertRaisesRegex(ValueError, "reused direct"):
            check("b", "y", "n2", "r1")
