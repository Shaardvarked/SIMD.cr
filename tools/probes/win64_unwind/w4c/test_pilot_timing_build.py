"""Portable checks for the product boundary and linked branches. Never launch observers."""

import os
from copy import deepcopy
from pathlib import Path
import struct
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from inventory import digest
import pilot_timing_build as products
import pilot_timing_link as linked
import timing_sources as sources
from w1a_binary import Section, Symbol


class TimingProducts(unittest.TestCase):
    def test_original_rebuild_and_product_identity(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.assertEqual(sources.original(root), sources.ORIGINAL)
            self.assertNotEqual(sources.ORIGINAL, sources.TREES["pilot"])
            self.assertTrue((root / "p-g/G/src/simd/backends/x86/avx512/half_float.cr").is_file())
            with self.assertRaises(FileExistsError):
                sources.original(root)
        with self.assertRaisesRegex(ValueError, "historical"):
            sources._blob(lambda *a: b"wrong fixture", "pilot-commission.json.xz", sources.FIXTURE)
        prior = sources.history()[1]
        rows = dict(H1=prior["H1"], original={"M1": prior["pilot"]["M1"]},
                    pilot={k: digest(k.encode()) for k in prior["pilot"]})
        sources.verify(rows)
        for side, mode in (("original", "M1"), ("H1", "S2")):
            changed = deepcopy(rows)
            changed[side][mode] = digest(b"drift")
            with self.assertRaisesRegex(ValueError, "drift"):
                sources.verify(changed)
        with self.assertRaisesRegex(ValueError, "matrix"):
            sources.verify(prior)
        with self.assertRaisesRegex(ValueError, "matrix"):
            sources.verify(dict(rows, original=prior["pilot"]))

    def test_image_manifest(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "timing"
            for side, modes in products.images(root).items():
                for mode, image in modes.items():
                    image.parent.mkdir(parents=True)
                    image.write_bytes((side + mode).encode())
                    for name in (*products.modules(mode), products.MAP):
                        (image.parent / name).touch()
            fake = {k: digest(("H1" + k).encode()) for k in products.capture.MODES}
            prior = dict(H1=fake, pilot={"M1": digest(b"originalM1")})
            with (
                patch.object(products.timing, "check_module") as coff,
                patch.object(linked, "inspect") as pe,
                patch.object(sources, "history", return_value=(None, prior)),
            ):
                hashes = products.verify(root)
                self.assertEqual(15, coff.call_count)
                self.assertEqual(15, pe.call_count)
                self.assertEqual(hashes["original"], prior["pilot"])
                self.assertEqual(hashes["pilot"]["M2"], digest(b"pilotM2"))
                unexpected = root / "gc.dll"
                unexpected.touch()
                with self.assertRaisesRegex(ValueError, "roster"):
                    products.verify(root)
                unexpected.unlink()
                products.images(root)["pilot"]["M2"].write_bytes(b"H1M2")
                with self.assertRaisesRegex(ValueError, "shared"):
                    products.verify(root)

    def test_private_build_on_failure(self):
        def fail(side, mode, work, folder, *args):
            self.assertEqual(products.timing.OBSERVER.read_bytes().replace(b"\r\n", b"\n"),
                             (work / products.ENTRY).read_bytes())
            folder.mkdir()
            (folder / "gc.dll").touch()
            raise RuntimeError("compile failed")

        with TemporaryDirectory() as tmp, patch.dict(os.environ, RUNNER_TEMP=tmp), \
                patch.object(products.products, "installed", return_value=Path(tmp)), \
                patch.object(products.pilot_sources, "export", return_value=products.pilot_sources.SIDES["H1"]), \
                patch.object(products, "_mode", side_effect=fail):
            root = Path(tmp) / "products"
            with self.assertRaisesRegex(RuntimeError, "compile failed"):
                products.build(root)
            self.assertEqual(list(Path(tmp).rglob("*")), [root])

    def test_stage_checks_every_private_runtime_copy(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            root = folder / "product"
            runtime = {"gc.dll": digest(b"copy")}
            for modes in products.images(root).values():
                for path in modes.values():
                    path.parent.mkdir(parents=True)
                    path.touch()
            with patch.object(products.products, "installed", return_value=folder), \
                    patch.object(products.products, "runtime", return_value=runtime):
                (folder / "gc.dll").write_bytes(b"copy")
                private = products.stage(root, folder / "private")
                self.assertEqual(private["pilot"]["S2"].with_name("gc.dll").read_bytes(), b"copy")
                self.assertEqual([], list(root.rglob("*.dll")))
                (folder / "gc.dll").write_bytes(b"changed")
                with self.assertRaisesRegex(ValueError, "private timing runtime"):
                    products.stage(root, folder / "bad")


class TimingLink(unittest.TestCase):
    def test_targeted_site_and_tail(self):
        sec = Section(Path("a.obj"), 1, ".text", 0, 10, b"\xe8" + bytes(4) + b"\xe9" + bytes(4))
        caller = Symbol("batch", sec, 0, 3, True)
        sec.frames[0] = (10, None, 0)
        sec.relocs = {1: (4, Symbol("clock", None, 0, 2, False)),
                      6: (4, Symbol("tail", None, 0, 2, False))}
        raw = bytearray(struct.pack("<BiBi", 0xe8, 15, 0xe9, -15))
        image = SimpleNamespace(read=lambda va, size, code: raw[va-50:va-50+size])
        targets = {"clock": 70, "tail": 45}
        self.assertEqual(["clock", "tail"], linked._edges(image, caller, 50, targets))
        for index in (0, 1, 5, 6):
            raw[index] ^= 1
            with self.assertRaisesRegex(ValueError, "timing transfer"):
                linked._edges(image, caller, 50, targets)
            raw[index] ^= 1

    def test_counter_provider_slot_and_name(self):
        stub = b"\xff\x25" + struct.pack("<i", 10)
        image = SimpleNamespace(read=lambda *args, **kw: stub,
                                import_name=lambda slot: ("KERNEL32.dll", linked.QPC))
        names = {linked.QPC: 16, "__imp_" + linked.QPC: 32}
        public = SimpleNamespace(image=image, public_row=lambda name: (names[name], ""))
        ranges = []
        self.assertEqual(16, linked._clock(public, linked.QPC, ranges))
        self.assertEqual([16, 32], [r[0] for r in ranges])
        for wrong in (("other.dll", linked.QPC), ("kernel32.dll", linked.QPF)):
            image.import_name = lambda slot: wrong
            with self.assertRaisesRegex(ValueError, "clock import"):
                linked._clock(public, linked.QPC, [])
        names["__imp_" + linked.QPC] += 8
        with self.assertRaisesRegex(ValueError, "clock thunk"):
            linked._clock(public, linked.QPC, [])

    def test_mode_specific_route(self):
        for mode in products.capture.MODES:
            graph = linked._route(mode)
            found = {linked.BATCH}
            for depth in range(len(graph)):
                found |= {key for origin in found for key in graph.get(origin, [])}
            self.assertEqual({linked.DETAIL + k for k in products.timing.KERNELS},
                             {n for n in found if n.startswith(linked.DETAIL)})
            self.assertEqual(mode in ("S3", "S4", "M1"), linked.TICKS in graph)
            self.assertEqual(mode not in ("S1", "S2"), any(n.startswith(linked.PUBLIC) for n in found))
