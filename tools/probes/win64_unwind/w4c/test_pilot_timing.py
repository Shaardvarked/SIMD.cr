"""Synthetic timing streams. No executable, benchmark result or execution authority."""

from io import BytesIO
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cpu
from inventory import decode, digest, encode
import pilot_timing as timing
import pilot_timing_result as result


def context(vm):
    images = {s: {m: digest((s + m).encode()) for m in timing.capture.MODES} for s in timing.SIDES}
    host = cpu.inventory("AuthenticAMD", 1, [7, 0x38001000, 1, 0xC0030020, 0, 0, 0, 0xE6])
    return dict(
        cpu=host,
        stack=timing.commissioned_stack(),
        images=images,
        allocation=digest(encode([vm, "allocation"]))[:32],
        nonce=digest(encode([vm, "nonce"])),
    )


def synthetic(vm, *, delta=0):
    ctx = context(vm)
    schedule = timing.schedule(**ctx)
    children = {}
    for pid, (key, launch) in enumerate(schedule.launches().items(), 1):
        side, mode, _ = key.split("/")
        children[key] = dict(
            image=ctx["images"][side][mode], launch=launch, pid=pid, status=0, stderr=""
        )
    buf = BytesIO()
    first = 100
    for r in schedule.requests():
        child = children[r.child]
        c = r.case
        duration = 10000
        if r.side == "pilot":
            duration += (1000 if c.n < 64 else 500) + delta
        fields = [
            "W4TIME1",
            child["launch"],
            child["pid"],
            r.challenge,
            8389161,
            c.active,
            c.mask,
            c.code,
            c.n,
            c.ran,
            c.count // 8,
            c.count,
            10000000,
            first,
            first + duration,
            c.data.hex(),
            c.expected.hex(),
        ]
        buf.write(("\t".join(map(str, fields)) + "\n").encode())
        first += duration + 1
    files = {
        "preflight.json": schedule.preflight,
        "children.json": encode(children),
        "samples.tsv": buf.getvalue(),
    }
    return ctx, files, result.seal(files)


class ScheduleTests(unittest.TestCase):
    def test_full_matrix_and_packets(self):
        session = timing.schedule(**context(1))
        self.assertFalse(decode(session.preflight)["execution_authorized"])
        self.assertEqual(len(session.cases), 104)
        for name in (*timing.PILOTS, timing.SIBLING):
            self.assertTrue(set(timing.BASE) <= {c.n for c in session.cases if c.name == name})
        self.assertEqual({c.n for c in session.cases if c.code == 4}, {4, 5, 8, 9})
        self.assertEqual({c.n for c in session.cases if c.code == 0 and c.mask == "-"}, {4, 5, 6, 7})
        self.assertEqual(
            {c.mask: c.expected.hex() for c in session.cases if c.code == 3 and c.n == 64},
            {"-": "0000c842", "fma": "00000000"},
        )
        for code in (1, 2):
            for mask in ("-", "f16c"):
                sizes = {c.n for c in session.cases if c.code == code and c.mask == mask}
                self.assertTrue({8, 9, 16, 17, 23, 24, 25, 31, 33, 527} <= sizes)
        (edge,) = (c for c in session.cases if c.code == 2 and c.mask == "f16c" and c.n == 527)
        self.assertEqual(edge.expected[1024:1040].hex(), "013c02bc010000000080007c00fc007e")
        tasks = list(session.requests())
        self.assertEqual(len({t.challenge for t in tasks}), 29120)
        self.assertEqual([t.side for t in tasks[:4]], ["H1", "pilot", "pilot", "H1"])
        self.assertEqual(
            {t.mode for t in tasks if t.case.name == timing.PILOTS[3]},
            {"S1", "S2", "S3", "S4", "M1", "M2", "M3"},
        )
        task = tasks[0]
        self.assertEqual(task.packet()[1:33], bytes.fromhex(task.challenge))
        self.assertEqual(task.packet()[41:], task.case.data)

    def test_missing_capability_or_image(self):
        ctx = context(1)
        ctx["cpu"] = cpu.inventory("AuthenticAMD", 1, [7, 0x38001000, 1, 32, 0, 0, 0, 6])
        with self.assertRaisesRegex(ValueError, "CPU"):
            timing.schedule(**ctx)
        ctx = context(1)
        ctx["images"]["pilot"]["M2"] = ctx["images"]["H1"]["M2"]
        with self.assertRaisesRegex(ValueError, "image"):
            timing.schedule(**ctx)
        ctx = context(1)
        ctx["stack"]["llvm"] = "15.0.7"
        with self.assertRaisesRegex(ValueError, "identity"):
            timing.schedule(**ctx)


class ReplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Bound mutation cost to two boundary cases. Rehearsal also exercises
        # the full unmodified schedule and checks 29,120 samples per VM.
        cases = [
            c
            for c in timing._cases(context(1)["cpu"])
            if c.n in (63, 64) and c.code == 3 and c.mask == "-"
        ]
        cls.enterClassContext(patch.object(timing, "_cases", return_value=cases))
        cls.boundary = cases[0]
        cls.ok = synthetic(1)
        cls.slow = synthetic(2, delta=1)

    def test_preflight_and_supervision(self):
        ctx, files, _ = self.ok
        bad_ctx = dict(ctx, allocation="f" * 64)
        with self.assertRaisesRegex(ValueError, "identity"):
            timing.schedule(**bad_ctx)
        bad_ctx = dict(ctx, stack=dict(ctx["stack"], ntdll_sha256="0" * 64))
        with self.assertRaisesRegex(ValueError, "identity"):
            timing.schedule(**bad_ctx)
        children = decode(files["children.json"])
        children["pilot/M3/-"]["pid"] = children["H1/M3/-"]["pid"]
        bad = dict(files, **{"children.json": encode(children)})
        with self.assertRaisesRegex(ValueError, "same timing process"):
            result.replay(ctx, bad, result.seal(bad))
        changed, _, _ = self.slow
        alternate = {s: dict(v) for s, v in changed["images"].items()}
        alternate["H1"]["S2"] = "9" * 64
        with self.assertRaisesRegex(ValueError, "changed timing products"):
            result.compare([self.ok, (dict(changed, images=alternate), files, result.seal(files))])

    def test_threshold_and_independent_repeat(self):
        report = result.replay(*self.ok)
        self.assertFalse(report["flagged"])
        for row in report["cases"].values():
            self.assertEqual(row["paired_ratio"]["median"], 1.10 if row["n"] == 63 else 1.05)
            self.assertEqual(row["paired_ratio"]["iqr"], 0)
            self.assertEqual(len(row["pilot_over_h1"]), 20)
        self.assertEqual(result.compare([self.ok, self.slow])["status"], "repeat")
        hold = result.compare([self.slow, synthetic(3, delta=1)])
        self.assertEqual(hold["status"], "hold")
        self.assertEqual(len(hold["repeated"]), 14)
        clean = result.compare([self.slow, synthetic(3)])
        self.assertEqual(clean["status"], "review")
        self.assertEqual(len(clean["unconfirmed"]), 14)
        self.assertFalse(clean["qualification_credit"])
        with self.assertRaisesRegex(ValueError, "reused"):
            result.compare([self.ok, self.ok])

    def test_rejected_despite_new_outer_seal(self):
        ctx, files, _ = self.ok
        lines = files["samples.tsv"].splitlines(keepends=True)

        def reject(name, data):
            changed = {**files, name: data}
            with self.assertRaises(ValueError):
                result.replay(ctx, changed, result.seal(changed))

        for bad in (
            lines[:-1],
            lines + [lines[0]],
            [lines[1], lines[0], *lines[2:]],
            [lines[0], *lines[:-1]],
            [*lines[:-1], lines[-1].rstrip()],
        ):
            reject("samples.tsv", b"".join(bad))
        for field in range(17):
            parts = lines[1].split(b"\t")
            parts[field] = b"1" if field == 12 else b"0"
            with self.subTest(field=field):
                reject("samples.tsv", b"".join([lines[0], b"\t".join(parts), *lines[2:]]))
        for k, value in (("status", 1), ("image", "0" * 64), ("stderr", "error"), ("pid", 0)):
            children = decode(files["children.json"])
            next(iter(children.values()))[k] = value
            reject("children.json", encode(children))
        reject("preflight.json", timing.schedule(**context(4)).preflight)
        with self.assertRaisesRegex(ValueError, "archive"):
            result.replay(ctx, files, "0" * 64)

    def test_actual_paired_ratios_and_outlier_retention(self):
        case = self.boundary
        ticks = {"H1": [100] * 10 + [200] * 10, "pilot": [130] * 19 + [10000]}
        row = result._summarize(case, ticks, 10**7)
        self.assertEqual(row["paired_ratio"], dict(median=1.3, q1=0.65, q3=1.3, iqr=0.65))
        self.assertEqual(row["pilot_over_h1"][-1], 50)
        self.assertTrue(row["flagged"])
