"""Timing registration, publication, failure handling and cross-session twins."""

from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cpu
import entry_adapter
import entry_admission
from gate_policy import seal
import inventory as inv
from inventory import decode, digest, encode
import pilot_timing as timing
import timing_admission as admission
import timing_calibration as cal
import test_timing_calibration as lab
import timing_campaign as campaign


class CostCampaign(unittest.TestCase):
    def setUp(self):
        self.ctx = dict(
            repository=inv.REPOSITORY,
            branch=inv.BRANCH,
            source=inv.SOURCE,
            head="a" * 40,
            tree="b" * 40,
            workflow="c" * 64,
            event="push",
            attempt=1,
            run=99,
        )
        self.vm = lab.context(1)
        self.record = dict(
            inv.header(self.ctx, "first"),
            **{k: self.vm[k] for k in ("cpu", "stack", "allocation")},
        )
        self.pins = entry_admission.manifest()
        self.profile = self.pins["profiles"][timing.PROFILE]
        self.profile.pop("timing_approval", None)
        self.enterContext(
            patch.object(entry_admission, "manifest", return_value=self.pins)
        )
        self.ref = dict(
            build="4" * 40, run=1, review="2" * 64, images=self.vm["images"]
        )
        self.enterContext(patch.object(admission, "products", return_value=self.ref))
        self.reg = admission.registration(self.ctx)

    def test_timing_is_not_correctness_or_build(self):
        self.assertIs(entry_adapter.protocol("[w4-time] x").campaign, campaign)
        for msg in ("[w4-entry]", "[w4-pilot]", "[w4-build-only] [w4-time-build]"):
            self.assertIsNot(entry_adapter.protocol(msg).campaign, campaign)
        with self.assertRaisesRegex(ValueError, "no timing approval"):
            admission.check_approval(self.reg, self.ctx)
        self.profile["timing_approval"] = seal(self.reg["policy"]["contract"])
        reg = admission.registration(self.ctx)
        policy = reg["policy"]
        parent, tree = "e" * 40, self.ctx["tree"]
        message = "[w4-time] " + seal(
            dict(policy, checkout=dict(policy["checkout"], head=parent))
        )
        admission.marker(policy, message, parent, tree)
        for m, h, t in (
            (message + " extra", parent, tree),
            (message, "d" * 40, tree),
            (message, parent, "e" * 40),
            (message.replace("time", "pilot"), parent, tree),
        ):
            with self.assertRaises(ValueError):
                admission.marker(policy, m, h, t)
        with self.assertRaises(ValueError):
            admission.registration(dict(self.ctx, attempt=2))
        self.ref["review"] = "7" * 64
        with self.assertRaisesRegex(ValueError, "approval"):
            admission.check_approval(admission.registration(self.ctx), self.ctx)

    def test_hardware_shortage_is_specific(self):
        def check(row):
            return admission.capacity(self.reg, self.ctx, "first", row)

        self.assertIsNone(check(self.record))
        host = cpu.inventory("AuthenticAMD", 1, [7, 0x38001000, 1, 0x20, 0, 0, 0, 6])
        record = dict(self.record, cpu=host)
        miss = check(record)
        self.assertEqual(miss["missing"], ["avx512"])
        self.assertEqual(miss["inventory"], seal(record))
        self.assertEqual(miss["observations"], 0)
        for bad in (
            dict(record, job="repeat"),
            dict(record, stack=dict(record["stack"], link_sha256="0" * 64)),
        ):
            with self.assertRaises(ValueError):
                check(bad)

    def test_publication_binds_launches_and_processes(self):
        original = cal.schedule(**self.vm)
        plan = decode(original.preflight)
        before = dict(schedule=plan)
        _, a = campaign._session(before, "a" * 64)
        _, b = campaign._session(before, "b" * 64)
        self.assertFalse(set(a.launches().values()) & set(b.launches().values()))
        self.assertEqual(a.cases, original.cases)
        plan["cases"].pop()
        with self.assertRaisesRegex(ValueError, "published schedule"):
            campaign._session(before, "a" * 64)
        children = {k: dict(pid=i + 1) for i, k in enumerate(a.launches())}
        births = dict.fromkeys(children, 77)
        campaign._births(a, children, births)
        x, y, *rest = children
        for earlier in (x, y):
            with self.assertRaisesRegex(ValueError, "launch order"):
                campaign._births(a, children, {**births, earlier: 78})
        children[y] = children[x]
        with self.assertRaisesRegex(ValueError, "creation time"):
            campaign._births(a, children, births)
        births[y] = 78
        births.update(dict.fromkeys(rest, 78))
        campaign._births(a, children, births)
        del births[x]
        with self.assertRaisesRegex(ValueError, "birth roster"):
            campaign._births(a, children, births)

    def test_build_and_receipts(self):
        with (
            patch.object(campaign.build, "verify", return_value=self.vm["images"]),
            patch.object(campaign, "members", return_value={"a": "b"}),
        ):
            checks = campaign._checks(Path("."), self.reg, self.record)
            self.assertEqual(checks["direct_plan"], seal(self.vm["images"]))
            with patch.object(campaign.build, "verify", return_value={}):
                with self.assertRaisesRegex(ValueError, "uncommissioned"):
                    campaign._checks(Path("."), self.reg, self.record)
        jobs, replays = {}, {}
        with (
            patch.object(cal, "TARGETS", (cal.HELD[0],)),
            patch.object(cal, "CLASSIC", (cal.HELD[0],)),
            patch.object(cal, "PRIMARY", cal.HELD[0]),
        ):
            for i, lane in enumerate(inv.LANES, 1):
                jobs[lane] = dict(
                    job_id=i,
                    runner_id=i + 10,
                    artifact_id=i + 20,
                    context=self.ctx,
                    job=lane,
                    conclusion="success",
                    result_id=i + 40,
                )
                replays[lane] = (
                    {"challenge": digest(encode(i))},
                    lab.synthetic(lab.context(i), penalty=9+i),
                )
            review = campaign.compare(self.reg, replays, jobs)
            self.assertFalse(review["qualification_credit"])
            self.assertEqual(review["cost"]["status"], "calibration_only")
            for label in ("B1", "B2"):
                self.assertEqual(review["cost"]["period_comparisons"][label]["HP"]["repeat_required"], [cal.HELD[0]])
            jobs["repeat"]["runner_id"] = jobs["first"]["runner_id"]
            with self.assertRaisesRegex(ValueError, "runner_id"):
                campaign.compare(self.reg, replays, jobs)
