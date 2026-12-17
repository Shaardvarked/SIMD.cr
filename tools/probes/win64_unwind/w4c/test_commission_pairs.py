"""Build-only pair matrix, transfer isolation and offline receipt checks."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import commission_pairs as pairs
import test_pair_sources


ROWS = {f"{experiment}/{mode}/{side}" for experiment, sides in
        (("h0-p", ("H0","P")), ("p-g", ("P","G"))) for side in sides
        for mode in ("S1","S2","S3","S4","M1","M2","M3")}


class PairCommission(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name)/"pairs"
        pins = json.loads(pairs.controls.PINS.read_bytes())
        compiler, self.imports = next(iter(pins["crystal_imports"].items()))
        self.record = {"stack":{"crystal_sha256":compiler}}

    def test_only_companions_and_never_stage_runtime(self):
        repo = self.out.parent/"repo"
        self.enterContext(patch.multiple(pairs.pair_sources, **test_pair_sources.fixture(repo)))
        seen = set()

        def compile_image(dest, source, mode, role, work, stack):
            key = dest.parent.relative_to(self.out).as_posix()
            self.assertEqual((role, dest.name, stack), ("companion","companion",self.record["stack"]))
            self.assertTrue((source/"prerequisite/entry.cr").is_file())
            self.assertEqual(key.split("/"), [source.parents[3].name, mode, source.parents[2].name])
            self.assertFalse(any(work.iterdir()))
            (work/"gc.dll").write_bytes(b"private")
            seen.add(work)

        with patch.object(sys,"platform","win32"), patch.object(pairs.links,"_compile",compile_image), \
                patch.object(pairs.links,"private_runtime") as runtime, redirect_stdout(StringIO()):
            pairs.build(self.out, self.record)
        runtime.assert_not_called()
        self.assertEqual(len(seen), 28)
        self.assertFalse(any(p.exists() for p in seen))
        self.assertFalse(any(self.out.rglob("*.dll")))
        self.assertEqual({p.parent.relative_to(self.out).as_posix()
                          for p in self.out.rglob("companion")}, ROWS)

    def test_review_requires_matrix_and_independent_links(self):
        builds = {}
        for key in ROWS:
            (self.out/key/"companion").mkdir(parents=True)
            experiment, mode, side = key.split("/")
            builds[key] = dict(source_root=f"C:/src/{experiment}/{side}", cache=f"C:/work/{key}/cache/x",
                               libraries=dict(self.imports), image=mode+side)

        def read(folder, role, mode, stack):
            key = folder.parent.relative_to(self.out).as_posix()
            self.assertEqual((role, mode, stack), ("companion", key.split("/")[1], self.record["stack"]))
            return key, None, [key], builds[key]

        def verify(folder, image, objects, side):
            self.assertEqual((folder, objects, side), (self.out/image/"companion", [image], image.split("/")[-1]))
            return dict(fingerprint=image)

        self.enterContext(patch.object(pairs.links, "read", read))
        self.enterContext(patch.object(pairs.observer, "verify", verify))
        results = pairs.review(self.out,self.record)
        self.assertEqual({k:v["fingerprint"] for k,v in results.items()}, {k:k for k in ROWS})
        for name, value in builds["h0-p/S1/H0"].items():
            if name == "libraries":
                value = {**value, "gc-dynamic.lib":"0"*64}
            with self.subTest(name=name), patch.dict(builds["p-g/M2/G"], {name:value}), \
                    self.assertRaises(ValueError):
                pairs.review(self.out,self.record)
        (self.out/"h0-p/S1/P/ordinary").mkdir()
        with self.assertRaisesRegex(ValueError,"directory"):
            pairs.review(self.out,self.record)
        (self.out/"p-g/M3/G").rename(self.out/"p-g/M3/other")
        with self.assertRaisesRegex(ValueError,"directory M3"):
            pairs.review(self.out,self.record)
