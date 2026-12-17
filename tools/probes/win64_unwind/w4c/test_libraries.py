"""Positive and negative Windows link receipts, independent of the local compiler."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path, PureWindowsPath as Win
import sys
import tempfile
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import libraries as lib
from inventory import encode


class Libraries(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.pins = json.loads((HERE / "w4_manifest.json").read_bytes())
        self.version = next(iter(self.pins["profiles"]))
        self.stack = self.pins["profiles"][self.version]["stack"]
        self.imports = lib.approved(self.pins, self.version)

    def test_preflight(self):
        # All currently admitted compiler hashes have explicit import pins.
        for version in self.pins["profiles"]:
            self.assertEqual(set(lib.approved(self.pins, version)),
                             {"gc-dynamic.lib", "iconv-dynamic.lib"})
        exe = self.root / "crystal.exe"
        exe.write_bytes(b"sample compiler")
        self.stack["crystal_sha256"] = hashlib.sha256(exe.read_bytes()).hexdigest()
        imports = {}
        self.pins["crystal_imports"][self.stack["crystal_sha256"]] = imports
        (self.root / "lib").mkdir()
        for name in self.imports:
            data = name.encode()
            (self.root / "lib" / name).write_bytes(data)
            imports[name] = hashlib.sha256(data).hexdigest()
        with patch.object(lib.shutil, "which", return_value=str(exe)):
            self.assertEqual(lib.preflight(self.pins, self.version), imports)
            for name in self.imports:
                path = self.root / "lib" / name
                path.write_bytes(b"changed")
                with self.assertRaisesRegex(ValueError, "import library drift"):
                    lib.preflight(self.pins, self.version)
                path.write_bytes(name.encode())
            exe.write_bytes(b"another compiler")
            with self.assertRaisesRegex(ValueError, "compiler changed"):
                lib.preflight(self.pins, self.version)
        imports.pop("iconv-dynamic.lib")
        with self.assertRaisesRegex(ValueError, "unapproved"):
            lib.approved(self.pins, self.version)

    def fixture(self, role, mode, probe):
        vc = Win("C:/VC") / self.stack["msvc"]
        sdk = Win("C:/SDK/Lib") / self.stack["sdk"]
        crystal = Win("D:/crystal/crystal.EXE")
        paths = lib.capture.library_paths(vc, sdk, crystal.parent / "lib", role != "ordinary")
        refs = [dict(path=str(p), sha256=self.imports.get(p.name.lower(), "c"*64)) for p in paths]
        link = dict(driver=str(vc / "bin/Hostx64/x64/cl.exe"), sdk_paths=[str(sdk / "ucrt/x64")],
                    libraries=list(map(str, paths)), library_files=refs,
                    args=["/link", *map(str, paths)])
        return dict(command=[str(crystal)], mode=mode, native=True, probe=probe,
                    role=role, link=link, inputs=deepcopy(refs) if role == "strict" else [])

    def strict(self):
        return lib.strict(self.pins, self.version, self.root)

    def start(self):
        compiler = dict(path="D:/crystal/crystal.exe", sha256=self.stack["crystal_sha256"])
        (self.root / "summary.json").write_bytes(encode(dict(compiler=compiler)))
        for probe in ("adjacent", "codegen", "distances"):
            path = self.root / "S1" / probe / "inputs.json"
            path.parent.mkdir(parents=True)
            path.write_bytes(encode(self.fixture("strict", "S1", probe)))
        links = self.strict()
        self.assertEqual(len(links), 14)
        self.assertEqual({k: links[k] for k in self.imports}, self.imports)
        return links

    def test_strict_records(self):
        self.start()
        path = self.root / "S1/adjacent/inputs.json"
        for index in (0, 3, 1):
            row = self.fixture("strict", "S1", "adjacent")
            ref = row["link"]["library_files"][index]
            ref["sha256"] = "e"*64
            path.write_bytes(encode(row))
            with self.assertRaisesRegex(ValueError, "strict library inputs"):
                self.strict()
            row["inputs"][index] = ref
            path.write_bytes(encode(row))
            reason = "conflicting strict" if index == 1 else "import library drift"
            with self.assertRaisesRegex(ValueError, reason):
                self.strict()
        for delta in ("remove", "duplicate", "redirect"):
            row = self.fixture("strict", "S1", "adjacent")
            refs = row["link"]["library_files"]
            if delta == "remove":
                refs.pop(0)
            elif delta == "duplicate":
                refs.append(refs[0])
            else:
                refs[0]["path"] = "D:/other/lib/gc-dynamic.lib"
            row["inputs"] = refs
            row["link"]["libraries"] = [r["path"] for r in refs]
            row["link"]["args"] = ["/link", *row["link"]["libraries"]]
            path.write_bytes(encode(row))
            with self.assertRaisesRegex(ValueError, "library paths"):
                self.strict()
        row = self.fixture("strict", "S1", "adjacent")
        for key in ("msvc", "sdk"):
            version = self.stack[key]
            path.write_bytes(encode(row).replace(version.encode(), b"0.0.0"))
            with self.assertRaisesRegex(ValueError, "strict MSVC or SDK drift"):
                self.strict()

    def test_layout_against_strict(self):
        links = self.start()
        root = self.root / "layouts"
        for role in ("ordinary", "startup"):
            for mode in ("S1", "S2", "S3", "S4", "M1", "M2", "M3"):
                path = root / role / mode / "inputs.json"
                path.parent.mkdir(parents=True)
                path.write_bytes(encode(self.fixture(role, mode, "half_float")))
        lib.layouts(links, root)
        # Review 70 changed one import in all 14 builds, leaving strict intact.
        receipts = list(root.glob("*/*/inputs.json"))
        self.assertEqual(len(receipts), 14)
        for path in receipts:
            row = json.loads(path.read_bytes())
            row["link"]["library_files"][0]["sha256"] = "e"*64
            path.write_bytes(encode(row))
        with self.assertRaisesRegex(ValueError, "W4 library drift"):
            lib.layouts(links, root)
