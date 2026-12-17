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
        self.select(next(iter(self.pins["profiles"])))

    def select(self, version):
        self.version = version
        self.stack = self.pins["profiles"][version]["stack"]
        self.imports = lib.approved(self.pins, version)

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

    @staticmethod
    def tool_fields(driver, stack):
        return dict(cl=dict(path=str(driver), sha256=stack["cl_sha256"]),
                    linker=dict(path=str(driver.with_name("link.exe")), sha256=stack["link_sha256"]),
                    linker_version="Microsoft (R) Incremental Linker Version " + stack["link"],
                    linker_help_exit=int(stack["link_help_exit"]))

    def fixture(self, role, mode, probe):
        vc = Win("C:/VC") / self.stack["msvc"]
        sdk = Win("C:/SDK/Lib") / self.stack["sdk"]
        crystal = Win("D:/crystal/crystal.EXE")
        paths = lib.capture.library_paths(vc, sdk, crystal.parent / "lib", role != "ordinary")
        refs = [dict(path=str(p), sha256=self.imports.get(p.name.lower(), "c"*64)) for p in paths]
        driver = vc / "bin/Hostx64/x64/cl.exe"
        link = dict(driver=str(driver), sdk_paths=[str(sdk / "ucrt/x64")],
                    libraries=list(map(str, paths)), library_files=refs,
                    args=["/link", *map(str, paths)], **self.tool_fields(driver, self.stack))
        row = dict(command=[str(crystal)], mode=mode, native=True, probe=probe,
                   role=role, link=link, inputs=[])
        if role == "strict":
            # W3's S1 driver has two sibling observer objects and no W4 /INCLUDE flags.
            base = Win("D:/work dir/S1")
            work, observer = base / probe, base / (probe + "-observer")
            image, mapping = str(work / "probe.exe"), str(work / "probe.map")
            cwd = work / "cache/source"
            helpers = [str(observer / obj) for obj in ("w1a_check.obj", "controls.obj")]
            objects = [str(cwd / "_main.o3.obj"), *helpers]
            flags = f'"{helpers[0]}" "{helpers[1]}" bcrypt.lib "/MAP:{mapping}"'
            row.update(image=dict(path=image), map=dict(path=mapping), objects=objects,
                       inputs=[dict(path=p, sha256="d"*64) for p in objects] + deepcopy(refs),
                       command=[str(crystal), "build", r"D:\src\tools\probes\win64_unwind\w1c_probe.cr",
                                "-Dw1b_" + probe, "--verbose", "--release", "--no-debug",
                                "--link-flags", flags, "-o", image])
            search = (vc / "atlmfc/lib/x64", vc / "lib/x64", sdk / "ucrt/x64", sdk / "um/x64")
            link.update(cwd=str(cwd), crystal_objects=1, helpers=2, options=[], responses=[],
                        sdk_paths=list(map(str, search[2:])),
                        args=["/nologo", "_main.o3.obj", "/Fe" + image, "/link",
                              *("/LIBPATH:" + str(p) for p in search), "/INCREMENTAL:NO",
                              "/STACK:0x800000", "/LIBPATH:" + str(crystal.parent / "lib"),
                              "/ENTRY:wmainCRTStartup", *helpers, "/MAP:" + mapping, *link["libraries"]])
        return row

    def strict(self):
        return lib.strict(self.pins, self.version, self.root)

    def start(self):
        compiler = dict(path="D:/crystal/crystal.exe", sha256=self.stack["crystal_sha256"])
        for probe in ("adjacent", "codegen", "distances"):
            path = self.root / "S1" / probe / "inputs.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            row = self.fixture("strict", "S1", probe)
            path.write_bytes(encode(row))
        tools = {"cl.exe": row["link"]["cl"], "link.exe": row["link"]["linker"]}
        for name in ("clang", "llvm-objdump"):
            tools[name] = dict(path="D:/LLVM/bin/"+name+".exe", sha256=self.stack[name+"_sha256"])
        (self.root / "summary.json").write_bytes(encode(dict(compiler=compiler, tools=tools)))
        links = self.strict()
        self.assertEqual(len(links), 14)
        self.assertEqual({k: links[k] for k in self.imports}, self.imports)
        return links

    def test_strict_llvm_tools(self):
        summary = self.root / "summary.json"
        for version in self.pins["profiles"]:
            self.select(version)
            links = self.start()
            original = summary.read_bytes()
            for name in ("clang", "llvm-objdump"):
                for change in ("missing", "empty", "wrong"):
                    data = json.loads(original)
                    if change == "missing":
                        del data["tools"][name]
                    elif change == "empty":
                        del data["tools"][name]["sha256"]
                    else:
                        data["tools"][name]["sha256"] = "0"*64
                    summary.write_bytes(encode(data))
                    with self.subTest(profile=version, tool=name, change=change), self.assertRaisesRegex(
                            ValueError, "strict LLVM tool drift " + name):
                        self.strict()
            summary.write_bytes(original)
            self.assertEqual(self.strict(), links)

    def test_strict_msvc_profiles(self):
        # Review 74 used different binaries in the same versioned MSVC directory.
        old, new = "20261207.335.1", "20261213.340.1"
        for actual, other in ((old, new), (new, old)):
            self.select(actual)
            self.start()
            donor = self.pins["profiles"][other]["stack"]
            self.assertEqual(self.stack["msvc"], donor["msvc"])
            for path in sorted((self.root / "S1").glob("*/inputs.json")):
                row = json.loads(path.read_bytes())
                fields = self.tool_fields(Win(row["link"]["driver"]), donor)
                for keys in (("cl",), ("linker",), ("linker_version",), ("cl","linker","linker_version")):
                    changed = {**row["link"], **{k:fields[k] for k in keys}}
                    path.write_bytes(encode({**row, "link":changed}))
                    with self.subTest(actual=actual, probe=row["probe"], keys=keys), self.assertRaises(ValueError):
                        self.strict()
                path.write_bytes(encode(row))
            self.strict()
            # Even a coherent replacement of every hash must match the assigned profile.
            summary = self.root / "summary.json"
            for path in [summary, *(self.root / "S1").glob("*/inputs.json")]:
                data = path.read_bytes()
                for key in ("cl_sha256", "link_sha256"):
                    data = data.replace(self.stack[key].encode(), donor[key].encode())
                path.write_bytes(data)
            with self.assertRaises(ValueError):
                self.strict()

    def test_strict_tool_paths_and_help_status(self):
        self.start()
        path = self.root / "S1/adjacent/inputs.json"
        row = json.loads(path.read_bytes())
        link = row["link"]
        for change in ({"driver":link["driver"].replace("Hostx64","Hostx86")},
                       {"cl":{**link["cl"], "path":"C:/other/cl.exe"}},
                       {"linker":{**link["linker"], "path":"C:/other/link.exe"}},
                       {"linker_help_exit":0}, {"linker_help_exit":"1100"}):
            path.write_bytes(encode({**row, "link":{**link, **change}}))
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.strict()
        path.write_bytes(encode(row))
        summary = self.root / "summary.json"
        data = json.loads(summary.read_bytes())
        data["tools"]["link.exe"]["path"] = "C:/other/link.exe"
        summary.write_bytes(encode(data))
        with self.assertRaises(ValueError):
            self.strict()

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
            row["inputs"][3 + index] = ref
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
            row["inputs"][3:] = refs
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

    def test_strict_link_policy(self):
        self.start()
        for path in sorted((self.root / "S1").glob("*/inputs.json")):
            original = path.read_bytes()
            for case in ("stack", "library search", "default library", "driver only", "Crystal only",
                         "search order", "object order", "helper owner", "inputs", "map", "sdk"):
                row = json.loads(original)
                link, cmd = row["link"], row["command"]
                args = link["args"]
                if case == "stack":
                    args[args.index("/STACK:0x800000")] = "/STACK:0x400000"
                elif case in ("library search", "default library"):
                    extra = r"/LIBPATH:C:\unexpected" if case == "library search" else "/DEFAULTLIB:unexpected"
                    args.insert(-len(link["libraries"]), extra)
                    cmd[-3] += " " + extra
                elif case == "driver only":
                    args.append("/GL")
                elif case == "Crystal only":
                    cmd[-3] += " /GL"
                elif case == "search order":
                    args[4], args[5] = args[5], args[4]
                elif case == "object order":
                    args[12], args[13] = args[13], args[12]
                elif case == "helper owner":
                    # Move every mention together, including both command lines.
                    row = json.loads(original.replace(b"-observer", b"-foreign"))
                elif case == "inputs":
                    row["inputs"][1], row["inputs"][2] = row["inputs"][2], row["inputs"][1]
                elif case == "map":
                    row["map"]["path"] = r"D:\elsewhere\probe.map"
                elif case == "sdk":
                    link["sdk_paths"][1] = r"C:\another\um\x64"
                path.write_bytes(encode(row))
                with self.subTest(case=case, probe=row["probe"]), self.assertRaises(ValueError):
                    self.strict()
            path.write_bytes(original)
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
