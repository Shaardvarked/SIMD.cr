"""Exercise persistent binary pipes and cleanup with Python children, never a Windows image."""

from dataclasses import replace
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from inventory import decode, digest
import pilot_timing as timing
import pilot_timing_result as result
import pilot_timing_run as driver
import timing_calibration as lab
import timing_calibration_result as grade
from test_pilot_timing import context

# The child converts the actual operands without access to the schedule or
# reader. The largest request and reply both exceed 4096 bytes.
CHILD = r"""
import os, struct, sys, time

src = sys.stdin.buffer
out = sys.stdout.buffer
launch = os.environ["W4_TIMING_LAUNCH"]
mask = os.environ.get("SIMD_DISABLE_FEATURES", "-")
assert "SIMD_TRACE_DISPATCH" not in os.environ
assert mask in ("-", "avx2")
while data := src.read(41):
    op, token, n, count = struct.unpack("<B32sII", data)
    if fault == "timeout":
        time.sleep(30)
    before, after = ("f", "e") if op == 2 else ("e", "f")
    inputs = src.read(struct.calcsize(before) * n)
    first = time.monotonic_ns()
    outputs = struct.pack(f"<{n}{after}", *struct.unpack(f"<{n}{before}", inputs))
    active = 8389161 if mask == "-" else 8388609
    if fault == "clock":
        first = 1
    fields = ["W4TIME1", launch, os.getpid(), token.hex(), 8389161, active,
              mask, op, n, "f16c_128" if op == 0 else "avx512", count//8,
              count, 10**9, first, first+1, inputs.hex(), outputs.hex()]
    if fault == "challenge":
        fields[3] = "0"*64
    if fault == "oversized":
        fields.append("x"*20000)
    out.write(("\t".join(map(str, fields))+"\n").encode())
    out.flush()
if fault == "tail":
    out.write(b"x")
if fault == "stderr":
    sys.stderr.write("unexpected diagnostic")
if fault == "exit":
    sys.exit(7)
"""


class SupervisorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.enterClassContext(patch.dict(timing.capture.MODES, {"M1": []}, clear=True))
        cls.enterClassContext(patch.object(timing, "PAIRS", 2))
        cases = [
            c
            for c in timing._cases(context(1)["cpu"])
            if c.n == 1024 and c.mask in ("-", "avx2") and c.code in (0, 1, 2)
        ]
        cls.enterClassContext(patch.object(timing, "_cases", return_value=cases))

    def setUp(self):
        self.scratch = Path(self.enterContext(TemporaryDirectory()))
        self.processes = []
        self.enterContext(patch.object(driver, "Popen", self.child))
        self.enterContext(
            patch.object(driver, "creation_time", side_effect=lambda p: len(self.processes))
        )
        self.enterContext(
            patch.object(
                driver, "sys", SimpleNamespace(platform="win32", flags=SimpleNamespace(isolated=1))
            )
        )

    def child(self, args, **kwargs):
        proc = subprocess.Popen([sys.executable, "-IB", *args], **kwargs)
        self.processes.append(proc)
        return proc

    def session(self, fault=""):
        self.root = self.scratch / (fault or "good")
        self.root.mkdir()
        self.ctx = context(1)
        self.images = {}
        for side in timing.SIDES:
            image = self.root / f"{side}.py"
            mode = fault if side == "H1" else ""
            image.write_text(f"# {side}\nfault = {mode!r}\n" + CHILD, encoding="utf-8")
            self.images[side] = {"M1": image}
            self.ctx["images"][side]["M1"] = digest(image.read_bytes())
        self.plan = timing.schedule(**self.ctx)
        (self.root / "preflight.json").write_bytes(self.plan.preflight)

    def collect(self):
        try:
            return driver.run(self.plan, self.images, self.root)
        finally:
            self.assertTrue(all(p.returncode is not None for p in self.processes))
            self.assertTrue(all(f.closed for p in self.processes for f in (p.stdin, p.stdout, p.stderr)))

    def test_persistent_pair_and_replay(self):
        self.session()
        with patch.dict(os.environ, SIMD_TRACE_DISPATCH="1", SIMD_DISABLE_FEATURES="all"):
            births = self.collect()
        self.assertEqual(births, {"H1/M1/-": 1, "pilot/M1/-": 2, "H1/M1/avx2": 3, "pilot/M1/avx2": 4})
        self.assertEqual(len(self.processes), 4)
        files = {
            f: (self.root / f).read_bytes() for f in ("children.json", "preflight.json", "samples.tsv")
        }
        self.assertEqual(result.replay(self.ctx, files, result.seal(files))["observations"], 12)
        self.assertEqual(
            {c["pid"] for c in decode(files["children.json"]).values()},
            {p.pid for p in self.processes},
        )
        with self.assertRaisesRegex(ValueError, "stale"):
            self.collect()
        self.assertEqual(len(self.processes), 4)

    def test_calibration_uses_both_real_child_slots(self):
        self.session()
        path = self.root / "original.py"
        path.write_text("# original\nfault = ''\n" + CHILD, encoding="utf-8")
        self.images["original"] = {"M1": path}
        self.ctx["images"]["original"] = {"M1": digest(path.read_bytes())}
        masks = {}

        def mask(proc, target=None):
            if target is not None:
                masks[proc.pid] = target
            return masks.get(proc.pid, 15)

        with (
            patch.object(timing, "PAIRS", 4),
            patch.object(lab, "TARGETS", ("M1/fp16_to_f32_avx512/-/1024/1",)),
            patch.object(lab, "CLASSIC", ("M1/fp16_to_f32_avx512/-/1024/1",)),
            patch.object(lab, "PRIMARY", "M1/fp16_to_f32_avx512/-/1024/1"),
            patch.object(driver.timing_affinity, "mask", side_effect=mask),
        ):
            self.plan = lab.schedule(**self.ctx)
            (self.root / "preflight.json").write_bytes(self.plan.preflight)
            births = self.collect()
            self.assertEqual(len(births), 104)
            files = {f: (self.root / f).read_bytes() for f in ("children.json", "preflight.json", "samples.tsv")}
            result = grade.replay(self.ctx, files, grade.seal(files))
            self.assertEqual(result["observations"], 832)
            self.assertEqual(result["alerts"], [])
            children = decode(files["children.json"])
            for key in children:
                label, mode, _ = key.split("/")
                arm, period, seat = label.split("-")[1:]
                self.assertIn(period, self.plan.order)
                binary = lab.IMAGES[arm["LR".index(seat)]]
                self.assertEqual(children[key]["image"], self.ctx["images"][binary][mode])

    def test_wrong_inputs_never_launch(self):
        self.session()
        preflight = self.root / "preflight.json"
        preflight.write_bytes(b"{}")
        with self.assertRaisesRegex(ValueError, "preflight"):
            self.collect()
        preflight.write_bytes(self.plan.preflight)
        with self.assertRaisesRegex(ValueError, "schedule drift"):
            driver.run(replace(self.plan, cases=()), self.images, self.root)
        self.images["pilot"]["M1"].write_bytes(b"")
        with self.assertRaisesRegex(ValueError, "image drift"):
            self.collect()
        self.assertFalse(self.processes)

    def test_missing_creation_time_kills_the_pair_before_any_request(self):
        self.session()
        with patch.object(driver, "creation_time", side_effect=[10, 0]):
            with self.assertRaisesRegex(ValueError, "reused timing process"):
                self.collect()
        self.assertEqual(len(self.processes), 2)
        self.assertEqual((self.root / "samples.tsv").read_bytes(), b"")
        self.assertFalse((self.root / "children.json").exists())

    def test_failures_reap_both_and_do_not_publish(self):
        for fault, why in (
            ("challenge", "observation"),
            ("clock", "clock"),
            ("oversized", "extent"),
            ("exit", "exit 7"),
            ("stderr", "stderr"),
            ("tail", "trailing"),
        ):
            with self.subTest(fault=fault):
                self.session(fault)
                previous = len(self.processes)
                with self.assertRaisesRegex(ValueError, why):
                    self.collect()
                self.assertEqual(len(self.processes) - previous, 2)
                self.assertFalse((self.root / "children.json").exists())

    def test_blocking_read_times_out_and_kills_both(self):
        self.session("timeout")
        with patch.object(driver, "REPLY_SECONDS", 0.25), self.assertRaises(TimeoutError):
            self.collect()
        self.assertEqual(len(self.processes), 2)
        self.assertFalse((self.root / "children.json").exists())


if __name__ == "__main__":
    unittest.main()
