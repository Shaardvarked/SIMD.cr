"""No PE execution. Stand in only for the Windows build and host inventory."""
import json
import os
from pathlib import Path
from struct import pack_into
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import public_process as public
import value_process as values
from inventory import digest


def image(tag):
    """An AMD64 image with one readable exception directory and an opaque trailer."""
    data = bytearray(524)
    data[:2] = b"MZ"
    pack_into("<I", data, 60, 64)
    pack_into("<4sHH12xH", data, 64, b"PE\0\0", 0x8664, 1, 240)
    pack_into("<H", data, 88, 0x20b)
    pack_into("<I", data, 88+56, 8192)
    pack_into("<I", data, 88+108, 16)
    pack_into("<II", data, 88+136, 4096, 12)
    pack_into("<8sIIII12xI", data, 88+240, b".pdata", 12, 4096, 12, 512, 0x40000000)
    pack_into("<III", data, 512, 32, 40, 0)
    return bytes(data) + tag.encode()


class ObserverBuilds(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.out = self.root/"images"
        compiler = self.root/"crystal.exe"
        compiler.write_bytes(b"compiler")
        self.record = dict(job="first", context={"source":public.inv.SOURCE},
                           stack=dict(crystal_sha256=digest(compiler.read_bytes())))
        self.runtime = {"gc.dll":digest(b"gc.dll"), "iconv-2.dll":digest(b"iconv-2.dll")}
        self.pins = dict(guard_runtime=self.runtime, crystal_imports={digest(compiler.read_bytes()):{}})
        (self.root/"pins").write_text(json.dumps(self.pins))
        for obj, key, value in (
                (public.controls, "PINS", self.root/"pins"),
                (public, "verify_host", lambda record:None),
                (public.shutil, "which", lambda _:str(compiler)),
                (public.pair_sources, "exports", lambda p:(p/"p-g/G").mkdir(parents=True)),
                (public.subprocess, "run", self.compile)):
            self.enterContext(patch.object(obj, key, value))
        self.enterContext(patch.dict(os.environ, RUNNER_TEMP=str(self.root)))
        self.commands = []

    def compile(self, cmd, *, cwd, env, timeout, check):
        self.assertTrue(check)
        self.assertEqual(cmd[1], "build")
        self.assertEqual(cmd.count("--link-flags"), 1)
        self.assertEqual(cmd[-2], "-o")
        target = Path(cmd[-1])
        self.assertTrue((cwd/cmd[2]).is_file())
        self.assertEqual(cmd[-3], "/OPT:REF /OPT:ICF /Brepro" if target.parent.name=="M3" else "/Brepro")
        cache = Path(env["CRYSTAL_CACHE_DIR"])
        cache.mkdir(parents=True)
        self.commands.append((cmd, cwd, cache))
        target.write_bytes(image(cmd[2]+target.parent.name))
        for name in self.runtime:
            (target.parent/name).write_bytes(name.encode())

    def test_same_recipe_in_build_only_and_staging(self):
        hashes = public.commission(self.out, self.record)
        self.assertEqual(set(hashes), {"public_images","value_images"})
        self.assertEqual(len({cache for _,_,cache in self.commands}), 14)
        self.assertEqual(sum(p.is_file() for p in self.out.rglob("*")), 14)
        sources = public._sources()
        plan = public._build_plan(self.record, sources, self.pins)
        with patch.object(public, "plan", return_value=plan):
            public.prepare(self.root/"public", None, self.record)
        layout = values.prepare(self.root/"values", plan, self.record)
        self.assertEqual(layout["images"], hashes["value_images"])
        self.assertEqual(public.observer_layout(self.root/"public", plan, prepared=True)["images"],
                         hashes["public_images"])
        self.assertEqual(self.commands[:14], self.commands[14:])

    def test_full_bytes_and_closed_membership(self):
        before = public.commission(self.out, self.record)
        target = self.out/"values/M2/public.exe"
        replacement = target.read_bytes()+b"extra"
        target.write_bytes(replacement)
        after = public.review_builds(self.out)
        self.assertNotEqual(before, after)
        self.assertEqual(after["value_images"]["M2"], digest(replacement))
        target.with_name("gc.dll").write_bytes(b"gc.dll")
        with self.assertRaisesRegex(ValueError, "layout files"):
            public.review_builds(self.out)

    def test_stale_cache_rejected_before_build_and_left_intact(self):
        stale = self.root/"w4-public_validation/cache/S1"
        stale.mkdir(parents=True)
        with self.assertRaises(FileExistsError):
            public.commission(self.out, self.record)
        self.assertTrue(stale.exists())
        self.assertFalse(self.commands)

    def test_discovery_does_not_admit_an_unreviewed_profile(self):
        with patch.object(public.controls, "admit", side_effect=ValueError("unreviewed stack")) as admit:
            public.commission(self.out, self.record)
            admit.assert_not_called()
            with self.assertRaisesRegex(ValueError, "unreviewed stack"):
                public.plan(self.root, self.record)
            admit.assert_called_once()
