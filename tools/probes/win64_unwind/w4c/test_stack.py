"""Exercise the Windows inventory on synthetic installations, with no tool runs."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stack


class StackTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name).resolve()
        self.vc = root / "14.52.37025"
        self.sdk = root / "kits"
        self.stdlib = root / "src"
        self.version = "10.0.26100.0"
        include = self.sdk / "Include" / self.version
        libs = self.sdk / "Lib" / self.version
        headers = [include / "um", include / "ucrt", self.vc / "include"]
        libraries = [libs / "um/x64", libs / "ucrt/x64", self.vc / "lib/x64"]
        for folder in (*headers, *libraries, self.stdlib, root / "System32"):
            folder.mkdir(parents=True)
            (folder / "fixture").write_bytes(b"test")
        (root / "System32/ntdll.dll").touch()
        (self.stdlib / "prelude.cr").touch()
        self.tools = {}
        for name in stack._TOOLS:
            folder = self.vc / "bin/Hostx64/x64" if name in ("cl", "link") else root
            folder.mkdir(exist_ok=True, parents=True)
            self.tools[name] = folder / (name + ".exe")
            self.tools[name].write_text(name)

        self.environment = dict(ImageOS="win25", ImageVersion="20261210.1.0",
                                SystemRoot=str(root), WindowsSDKVersion=self.version + "\\",
                                WindowsSdkDir=str(self.sdk), VCToolsVersion=self.vc.name,
                                VCToolsInstallDir=str(self.vc), PATH="private", LIBPATH="private",
                                INCLUDE=";".join(map(str, headers)), LIB=";".join(map(str, libraries)))
        self.banners = {
            "crystal": "Crystal 1.22.3 [abcd]\n\nLLVM: 23.1.1\nDefault target: x86_64-pc-windows-msvc",
            "cl": "Microsoft (R) C/C++ Optimizing Compiler Version 19.52.37029 for x64",
            "link": "Microsoft (R) Incremental Linker Version 14.52.37029.0",
            "clang": "clang version 20.1.8",
            "llvm-objdump": "  LLVM version 20.1.8",
        }
        self.paths = f"{root}\nlib;{self.stdlib}\n{self.vc}"

    def collect(self):
        def query(exe, *args):
            return (self.paths if args[0] == "env" else self.banners[exe.stem], "0")

        with (patch.dict(os.environ, self.environment, clear=True),
              patch.object(sys, "platform", "win32"),
              patch.object(stack.platform, "machine", return_value="AMD64"),
              patch.object(stack.platform, "python_version", return_value="3.12.10"),
              patch.object(stack, "_windows", return_value="10.0.26100.1234"),
              patch.object(stack, "_decoder", return_value={
                  "iced_x86": "1.21.0", "iced_x86_sha256": "a"*64}),
              patch.object(stack, "_tool", side_effect=self.tools.get),
              patch.object(stack, "_query", side_effect=query)):
            return stack.collect()

    def test_offline_validation_and_privacy(self):
        data = json.dumps(self.collect())
        self.assertNotIn("private", data)
        self.assertNotIn(self.stdlib.parent.name, data)
        record = json.loads(data)
        stack.validate(record)
        self.assertEqual(record["llvm"], "23.1.1")
        self.assertEqual(record["clang"], "20.1.8")
        for key in record:
            with self.subTest(key=key), self.assertRaises(ValueError):
                stack.validate({k: v for k, v in record.items() if k != key})
        for key, value in (("extra", ""), ("crystal", "1.22.4"), ("iced_x86", "1.20.0"),
                           ("target", "x86_64-unknown-linux-gnu"), ("python", "3.13.0"),
                           ("link_help_exit", True), ("stdlib_files", "0"),
                           ("sdk_um_sha256", "z" * 64), ("link_default_debug", "/OPT:ICF")):
            with self.subTest(key=key), self.assertRaises(ValueError):
                stack.validate({**record, key: value})

    def test_windows_2025_image_variants(self):
        self.environment["ImageOS"] = "win25-vs2026"
        record = self.collect()
        self.assertEqual(record["image_os"], "win25-vs2026")
        for other in ("win22", "win25-vs", "win25-vs2026-extra", "win25-vs2026\\n"):
            with self.subTest(other=other), self.assertRaisesRegex(ValueError, "invalid image_os"):
                stack.validate({**record, "image_os": other})

    def test_tree_and_search_order_are_bound(self):
        original = self.collect()
        (self.stdlib / "fixture").rename(self.stdlib / "other")
        self.environment["LIB"] = ";".join(reversed(self.environment["LIB"].split(";")))
        (self.vc / "lib/x64/fixture").write_bytes(b"changed")
        changed = self.collect()
        for field in ("stdlib_sha256", "LIB_sha256", "msvc_lib_sha256"):
            self.assertNotEqual(original[field], changed[field])

    def test_mixed_toolchain_or_ambient_flags(self):
        for key, value in (("CL", "/other"), ("_LINK_", "/DEBUG"), ("LIB", ""),
                           ("VCToolsVersion", "14.52.37026")):
            with patch.dict(self.environment, {key: value}), self.assertRaises(ValueError):
                self.collect()
        self.paths = self.paths.replace("lib;", f"{self.stdlib.parent};")
        (self.stdlib.parent / "prelude.cr").touch()
        with self.assertRaisesRegex(ValueError, "ambiguous Crystal standard library"):
            self.collect()

    def test_missing_binary_and_shim(self):
        self.tools["link"].unlink()
        with self.assertRaisesRegex(ValueError, "^stack inventory failed: FileNotFoundError$"):
            self.collect()
        self.tools["link"].touch()
        actual = self.stdlib / "crystal.exe"
        actual.touch()
        self.paths = str(self.stdlib) + "\n" + self.paths.split("\n", 1)[1]
        with self.assertRaisesRegex(ValueError, "ambiguous Crystal executable"):
            self.collect()

    def test_link_help_1100_exception_is_narrow(self):
        for tool, output, allowed in (("link", b"banner", True), ("cl", b"banner", False),
                                      ("link", b"error LNK1100", False)):
            response = subprocess.CompletedProcess([], 1100, stdout=output)
            with patch.object(subprocess, "run", return_value=response):
                if allowed:
                    self.assertEqual(stack._query(self.tools[tool], "/?"), ("banner", "1100"))
                else:
                    with self.assertRaises(ValueError):
                        stack._query(self.tools[tool], "/?")


if __name__ == "__main__":
    unittest.main()
