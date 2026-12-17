"""Windows layout producer regression checks. No compiler or PE execution."""
import ast
from copy import deepcopy
from pathlib import Path, PureWindowsPath as Win
import sys
from tempfile import TemporaryDirectory
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import capture as c


class CaptureTests(unittest.TestCase):
    def test_build_commands(self):
        assignments = ast.parse((c.HARNESS / "w1b.py").read_bytes()).body
        modes, = [ast.literal_eval(node.value) for node in assignments if isinstance(node, ast.Assign)
                  and any(getattr(lhs, "id", "") == "MODES" for lhs in node.targets)]
        self.assertEqual(modes, c.MODES)
        work, source = Win("D:/work dir"), Win("D:/probe checkout")
        for mode in modes:
            for role, name in c.ROLES.items():
                cmd, helpers = c.commands(work, mode, role, "crystal.exe", "clang.exe", source)
                self.assertEqual(cmd[:-4], ["crystal.exe", "build", str(source / name),
                                            "-Dw1b_half_float", "--verbose", *modes[mode]])
                self.assertEqual(cmd[-4], "--link-flags")
                self.assertEqual(cmd[-2:], ["-o", str(work / "probe.exe")])
                self.assertEqual("/OPT:REF /OPT:ICF" in cmd[-3], mode == "M3")
                self.assertEqual("/INCLUDE:" in cmd[-3], role == "startup")
                self.assertEqual("bcrypt.lib" in cmd[-3], role == "startup")
                self.assertEqual([p[5] for p in helpers], [str(work / name) for name in c.HELPERS]
                                 if role == "startup" else [])
                for unit in helpers:
                    self.assertEqual(unit[:3], ["clang.exe", "--target=x86_64-pc-windows-msvc", "-c"])
                    if unit[3].endswith(".c"):
                        self.assertIn("-mno-avx", unit)
                        self.assertIn("-fms-runtime-lib=dll", unit)

    def test_driver_rejects_extra_inputs_and_switches(self):
        work = Win("D:/build")
        cwd = work / "cache/crystal"
        vc, sdk, crystal = Win("C:/vs"), Win("C:/sdk/Lib/10"), Win("C:/crystal/lib")
        cl = vc / "bin/Hostx64/x64/cl.exe"
        image, mapping = {"path": str(work / "probe.exe")}, {"path": str(work / "probe.map")}
        objects = [cwd / "_main.o3.obj", cwd / "second.o3.obj", *(work / p for p in c.HELPERS)]
        inputs = [{"path": str(obj)} for obj in objects]
        libs = [str(p) for p in c.library_paths(vc, sdk, crystal, True)]
        args = ["/nologo", "_main.o3.obj", "second.o3.obj", "/Fe" + image["path"], "/link",
                *("/LIBPATH:" + str(path) for path in
                  (vc / "atlmfc/lib/x64", vc / "lib/x64", sdk / "ucrt/x64", sdk / "um/x64")),
                "/INCREMENTAL:NO", "/STACK:0x800000", "/LIBPATH:" + str(crystal),
                "/ENTRY:wmainCRTStartup", *map(str, objects[2:]), *c.PINS, "/MAP:" + mapping["path"],
                "/OPT:REF", "/OPT:ICF", *libs]
        link = dict(cwd=str(cwd), driver=str(cl), cl=dict(path=str(cl)),
                    linker=dict(path=str(cl.with_name("link.exe"))), args=args,
                    sdk_paths=[str(sdk / "ucrt/x64")], crystal_objects=2, helpers=6,
                    options=["/OPT:REF", "/OPT:ICF"], libraries=libs,
                    library_files=[dict(path=p) for p in libs], responses=[])

        def check(record):
            c.audit(record, inputs, image, mapping, "M3", "startup")

        check(link)
        for changed in [dict(link, args=args + ["/GL"]), dict(link, args=args + ["other.obj"]),
                        dict(link, args=[arg for arg in args if arg != "/INCLUDE:w4_echo"]),
                        dict(link, args=args[::-1]), dict(link, responses=[dict(path="D:/file")]),
                        dict(link, libraries=libs[::-1]), dict(link, helpers=5)]:
            with self.assertRaises(ValueError):
                check(changed)
        other = deepcopy(link)
        other["library_files"][0]["path"] = str(work / "gc-dynamic.lib")
        with self.assertRaises(ValueError):
            check(other)

    def test_diagnostic_keeps_build_only_outputs(self):
        with TemporaryDirectory() as temp:
            work, dest = Path(temp).resolve() / "build", Path(temp) / "failed"
            cache = work / "cache/crystal"
            cache.mkdir(parents=True)
            for path in [work / "probe.map", work / "probe.exe", work / "build.log",
                         work / "other.exe", cache / "_main.o3.obj", cache / "vendor.lib",
                         cache / "linker_args.txt", cache / "other.txt", work / "abi_shim.obj"]:
                path.write_bytes(path.name.encode())
            c._diagnostics(dest, work, "startup")
            self.assertEqual({f.read_bytes() for f in dest.rglob("*") if f.is_file()},
                             {b"probe.map", b"probe.exe", b"build.log", b"_main.o3.obj",
                              b"linker_args.txt", b"abi_shim.obj"})
            self.assertFalse((dest / "inputs.json").exists())
            with self.assertRaisesRegex(ValueError, "not a generated file"):
                c._save(dest, work, "extra", c.record(dest / "build.log"))
