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
        self.record = dict(c.inv.header(self.ctx, "first"), allocation="a"*32,
                           stack=json.loads(c.PINS.read_text())["stack"],
                           cpu=c.inv.cpu.inventory("AuthenticAMD", 1, [1,0,0,0,0,0,0,0]))

    def test_preflight(self):
        plan = c.admit(self.record, self.ctx, "first")
        self.assertFalse(plan["w4_execution"])
        self.assertEqual(len(set(plan["layouts"])), 14)
        self.assertEqual(sum(plan["strict"].values()), 258)
        for field, value in self.record["stack"].items():
            with self.subTest(field=field), self.assertRaises(ValueError):
                record = dict(self.record, stack={**self.record["stack"], field:value+"1"})
                c.admit(record, self.ctx, "first")
        with patch.dict(os.environ, W3_SIDE="baseline"), self.assertRaises(ValueError):
            c.admit(self.record, self.ctx, "first")
        with self.assertRaises(ValueError):
            c.admit(self.record, self.ctx, "repeat")

    def archive(self, name, bad=False, extra=False):
        archive = self.root / "test.zip"
        data = {"strict.zip":b"strict", "assignment.json": b"lanes", name:b"object"}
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

    def test_no_baseline_or_layout_execution(self):
        dest=self.root/"controls"
        def capture(folder):
            self.assertTrue((dest/"assignment.json").is_file())
            folder.mkdir()
        with (patch.dict(os.environ, GITHUB_JOB="first", GITHUB_OUTPUT=str(self.root/"output")),
              patch.object(c.inv, "actions_context", return_value=self.ctx),
              patch.object(c, "strict", return_value={}) as strict,
              patch("capture.build", side_effect=capture) as build,
              patch.object(c.subprocess, "run", side_effect=AssertionError("unexpected process"))):
            (self.root/c.inv.MEMBER).write_bytes(c.encode(self.record))
            c.collect(dest,self.root)
            strict.assert_called_once()
            build.assert_called_once_with(dest/"layouts")
            self.record["stack"]["image_version"] = "1.2.3"
            (self.root/c.inv.MEMBER).write_bytes(c.encode(self.record))
            with self.assertRaisesRegex(ValueError, "unreviewed Windows stack"):
                c.collect(self.root/"wrong", self.root)
            strict.assert_called_once()
            build.assert_called_once()
