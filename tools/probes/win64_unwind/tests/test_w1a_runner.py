"""W1a link evidence and observer protocol. No Windows toolchain required."""
from copy import deepcopy
import os
from pathlib import Path
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import w1a_build as build
import w1a_live as live


class LinkTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory(prefix="w1a test ")
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.cache = self.root / "cache"
        self.cwd = self.cache / "generated code"
        self.cwd.mkdir(parents=True)
        self.image = self.root / "sample.exe"
        self.map = self.root / "sample.map"
        self.helper = self.root / "observer.obj"
        self.main = self.cwd / "_main.o3.obj"
        self.kernel = self.cwd / "distances.obj"
        for f in (self.image, self.map, self.helper, self.main, self.kernel):
            f.write_bytes(f.name.encode())
        self.command = ["/nologo", self.kernel.name, self.main.name, "/Fe" + str(self.image),
                        "/link", str(self.helper), "/MAP:" + str(self.map), "/OPT:REF", "/OPT:ICF"]

    def manifest(self, args, mode="M3"):
        log = subprocess.list2cmdline([r"C:\Build Tools\cl.exe", *args])
        return build.link_manifest(log, self.cache, mode, [self.helper], self.image, self.map, False)

    def test_windows_quoting(self):
        args = [r'C:\a directory\tool.exe', 'value "quoted"', 'path with space\\', '/OPT:ICF', ""]
        self.assertEqual(build.split_windows(subprocess.list2cmdline(args)), args)
        with self.assertRaisesRegex(ValueError, "unbalanced"):
            build.split_windows('"/MAP:bad')

    @patch("w1a_build.subprocess.run")
    def test_linker_help_identity(self, run):
        banner = b"Microsoft (R) Incremental Linker Version 14.52.37025.0"
        for code in (0, 1100):
            run.return_value = subprocess.CompletedProcess([], code, banner + b"\r\nUsage: LINK")
            row = build.linker_identity(self.helper)
            self.assertEqual(row["linker_help_exit"], code)
            self.assertEqual(row["linker_version"], banner.decode())
            self.assertEqual(row["linker"], build.record(self.helper))
        for code, output in [(1, banner), (1100, b""), (0, b"other Linker"),
                             (1100, banner + b"\r\nLINK : fatal error LNK1100: bad input")]:
            run.return_value = subprocess.CompletedProcess([], code, output)
            with self.assertRaisesRegex(ValueError, "unexpected Microsoft LINK"):
                build.linker_identity(self.helper)

    def test_response_file_and_order(self):
        rsp = self.cwd / "linker args.txt"
        rsp.write_text(subprocess.list2cmdline(self.command), encoding="utf-16")
        row, paths = self.manifest(["@" + str(rsp)])
        self.assertEqual(paths, [self.kernel, self.main, self.helper])
        self.assertEqual(row["args"], self.command)
        self.assertEqual(row["responses"], [build.record(rsp)])
        rsp.write_text(subprocess.list2cmdline(["@" + str(rsp)]))
        with self.assertRaisesRegex(ValueError, "recursive"):
            self.manifest(["@" + str(rsp)])

    def test_effective_invocation(self):
        c = self.command
        for args, error in [
            (c[:-1], "options"),
            (c + ["/DEBUG:FULL"], "options"),
            (c + ["/OPT:NOICF"], "options"),
            (c[:6] + c[7:], "MAP"),
            (c[:4] + [c[6], c[4], c[5]] + c[7:], "before /link"),
            (c[:5] + c[6:], "helper"),
            (c[:1] + c[2:], "ordered"),
            (c + [c[2]], "helper"),
            (c + ["/link"], "one /link"),
        ]:
            with self.subTest(args=args), self.assertRaisesRegex(ValueError, error):
                self.manifest(args)
        with self.assertRaisesRegex(ValueError, "module count"):
            self.manifest(c[:-2], "S1")

    def test_stale_evidence(self):
        receipt = dict(inputs=[build.record(self.main)], image=build.record(self.image),
                       map=build.record(self.map))
        build.verify_inputs(receipt)
        for path in (self.image, self.map, self.main):
            original = path.read_bytes()
            path.write_bytes(b"mismatch")
            with self.assertRaisesRegex(ValueError, "stale"):
                build.verify_inputs(receipt)
            path.write_bytes(original)

    def test_environment(self):
        with patch.dict(os.environ, {"SIMD_DISABLE_FEATURES": "avx2", "LINK": "/DEBUG",
                                     "SIMD_TRACE_DISPATCH": "1", "CL": "/Zi"}):
            clean = build.clean_env()
            self.assertFalse(set(clean) & {"CL", "LINK", "SIMD_DISABLE_FEATURES", "SIMD_TRACE_DISPATCH"})
            self.assertEqual(build.clean_env("all")["SIMD_DISABLE_FEATURES"], "all")


class ProtocolTest(unittest.TestCase):
    def setUp(self):
        self.gate = {"ranges": [dict(kind="code", rva=1024, hex="90")]}
        self.proof = dict(image_sha256="a" * 64, pilots={}, ranges=[])
        for i, name in enumerate(build.PILOTS):
            start, end, unwind, pdata = 2048 + 1024*i, 2561 + 1024*i, 8192 + i*4, 16384 + i*12
            body = self.proof["pilots"][name] = dict(rva=start, end=end, interior=start+4,
                code_hex="90" * 513, unwind_rva=unwind, unwind_hex="01000000", pdata_rva=pdata)
            self.proof["ranges"].extend([
                dict(kind="code", rva=start, hex=body["code_hex"]),
                dict(kind="unwind", rva=unwind, hex=body["unwind_hex"]),
                dict(kind="pdata", rva=pdata, hex=struct.pack("<III", start, end, unwind).hex()),
            ])

    def test_payload_bounds_and_identities(self):
        request, expected = live.protocol(self.proof, self.gate)
        lines = request.splitlines()
        self.assertEqual(lines[0], "W1A1 " + "a" * 64 + " 9")
        self.assertEqual(lines[2], "X 2560 90")
        self.assertEqual(expected[0], "lookup dot_f32_avx2 2048 2561 8192 2052")
        self.assertEqual(expected[1], "lookup bit_set_counts_avx2 3072 3585 8196 3076")
        self.assertEqual(expected[2], lines[0] + " controls=4")

    def test_incomplete_or_corrupt(self):
        for field, value in [("interior", 2561), ("rva", -1), ("unwind_hex", "ff"),
                             ("pdata_rva", 0), ("code_hex", "90")]:
            proof = deepcopy(self.proof)
            proof["pilots"][build.PILOTS[0]][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                live.protocol(proof, self.gate)
        self.proof["pilots"].pop(build.PILOTS[1])
        with self.assertRaisesRegex(ValueError, "incomplete"):
            live.protocol(self.proof, self.gate)

    def test_offline_never_executes(self):
        with patch("subprocess.run") as run, self.assertRaisesRegex(ValueError, "native execution"):
            live.execute({"native": False}, self.proof, self.gate)
        run.assert_not_called()

    @patch("w1a_live.verify_inputs")
    @patch("subprocess.run")
    def test_driver_requires_both_masks_and_rejects_wrong_digest(self, run, verify):
        receipt = dict(native=True, instrumented=True, image=dict(path="a.exe", sha256="a" * 64))
        _, expected = live.protocol(self.proof, self.gate)
        good = subprocess.CompletedProcess([], 0, "\n".join(expected), "")
        normal = subprocess.CompletedProcess([], 0, "normal 257 AVX2\n", "")
        wrong = subprocess.CompletedProcess([], 10, "", "")
        run.side_effect = [good, good, wrong, normal]
        result = live.execute(receipt, self.proof, self.gate)
        self.assertEqual(result["all"], expected)
        self.assertNotIn("SIMD_DISABLE_FEATURES", run.call_args_list[0].kwargs["env"])
        self.assertEqual(run.call_args_list[1].kwargs["env"]["SIMD_DISABLE_FEATURES"], "all")
        self.assertEqual(run.call_args_list[2].kwargs["input"], "W1A1 0" + "a"*63 + " 1\n")
        run.side_effect = [good, subprocess.CompletedProcess([], 0, expected[0], "")]
        with self.assertRaisesRegex(ValueError, "frame check"):
            live.execute(receipt, self.proof, self.gate)
        run.side_effect = [good, good, good]
        with self.assertRaisesRegex(ValueError, "stale-image"):
            live.execute(receipt, self.proof, self.gate)
