"""No approved machine is needed for the pre-job policy and roster controls."""
from copy import deepcopy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parent))
import controls
import gate_archive
import gate_jobs
import gate_policy as policy
import inventory as inv
from inventory import encode


class Campaign(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.source = dict(head="a"*40,tree="b"*40,source=inv.SOURCE,repository=inv.REPOSITORY,
                           branch=inv.BRANCH,workflow="c"*64,event="workflow_dispatch")
        self.ctx = dict(self.source,run=42,attempt=3)
        self.enterContext(patch.object(inv,"checkout",return_value=self.source))
        self.pins = json.loads(controls.PINS.read_bytes())
        self.profile = next(iter(self.pins["profiles"]))
        self.stack = self.pins["profiles"][self.profile]
        self.approval = {"controls_review":"f"*64}
        self.stack["native_controls_review"] = self.approval["controls_review"]
        self.stack["baseline_images"] = dict(helpers="1"*64,public_images="2"*64,value_images="3"*64)
        self.stack["prerequisite_observers"] = {f"h0-p/{mode}/{side}":"a"*64
                                                for mode in controls.MODES for side in ("H0","P")}
        self.stack["prerequisite_text"] = dict(self.stack["prerequisite_observers"])
        path = self.root/"pins.json"
        path.write_bytes(encode(self.pins))
        self.enterContext(patch.object(controls,"PINS",path))

    def prepare(self,experiment):
        approval = self.approval.copy()
        if experiment=="baseline":
            approval.update(helpers="1"*64,public_images="2"*64,value_images="3"*64)
        self.policy = policy.create(self.source,experiment,self.profile,approval,self.pins)
        self.roster = policy.register(self.policy,self.ctx)

    def inventory(self,lane):
        return dict(inv.header(self.ctx,lane),allocation=("a" if lane=="first" else "b")*32,
                    stack=self.stack["stack"],cpu=inv.cpu.inventory("AuthenticAMD",1,[1,0,0,0,0,0,0,0]))


class PolicyTests(Campaign):
    def test_pre_job_approval_and_runtime_binding(self):
        self.prepare("baseline")
        self.assertFalse({"run","attempt","inventory","allocation"} & self.policy.keys())
        row = self.inventory("first")
        def bind(p=None,record=row,ctx=None,lane="first",experiment="baseline",roster=None):
            return policy.bind(p or self.policy,roster or self.roster,record,lane,experiment,ctx or self.ctx)[0]
        original = bind()
        for kwargs in (dict(lane="repeat"),dict(experiment="p-g"),dict(ctx=dict(self.ctx,attempt=4)),
                       dict(record=dict(row,context=dict(self.ctx,run=1))),
                       dict(record=dict(row,stack=dict(row["stack"],image_version="wrong")))):
            with self.assertRaises(ValueError):
                bind(**kwargs)
        for key,value in (("approval",{}),("approval",dict(self.policy["approval"],controls_review="e"*64)),
                          ("manifest","9"*64),("checkout",dict(self.source,workflow="6"*64)),
                          ("lanes",["first"]),("obligations","3"*64),("inventory",row)):
            with self.assertRaises(ValueError):
                bind(p=dict(self.policy,**{key:value}))
        # Stale pair IDs and even a valid replacement host change the external admission seal.
        changed = bind(record=dict(row,allocation="c"*32))
        self.assertNotEqual(original["pair_id"],changed["pair_id"])
        self.assertNotEqual(policy.seal(original),policy.seal(changed))
        with self.assertRaisesRegex(ValueError,"duplicate roster"):
            policy.register(self.policy,self.ctx,prior=self.roster,supplement="first")
        extra = policy.register(self.policy,dict(self.ctx,run=43),prior=self.roster,supplement="first")
        self.assertEqual(original,bind(roster=extra))
        extra["slots"]["repeat"]["attempt"] = 2
        with self.assertRaisesRegex(ValueError,"mixed"):
            bind(roster=extra)

    def test_approvals_required_before_launch(self):
        self.prepare("baseline")
        for field in policy.BASELINE_IMAGES:
            for replacement in (None, "e"*64):
                with self.subTest(field=field, replacement=replacement), \
                     patch.dict(self.stack["baseline_images"],{field:replacement}), \
                     self.assertRaisesRegex(ValueError,"unapproved baseline"):
                    self.prepare("baseline")
        self.prepare("h0-p")
        self.assertEqual(policy.check(self.policy),self.pins)
        del self.stack["prerequisite_text"]["h0-p/S1/P"]
        with self.assertRaisesRegex(ValueError,"h0-p/S1/P"):
            self.prepare("h0-p")
        self.stack["prerequisite_text"]["h0-p/S1/P"] = "b"*64
        del self.stack["prerequisite_observers"]["h0-p/M3/P"]
        with self.assertRaisesRegex(ValueError,"h0-p/M3/P"):
            self.prepare("h0-p")
        del self.stack["native_controls_review"]
        with self.assertRaisesRegex(ValueError,"unapproved controls"):
            self.prepare("baseline")

    def test_preserve_failure_across_supplement(self):
        self.prepare("h0-p")
        with patch.object(gate_jobs,"outcome",side_effect=[dict(conclusion="failure"),
                          dict(conclusion="missing"),dict(conclusion="cancelled")]):
            first = gate_archive.admissions(self.policy,self.roster,{})
            next_run = policy.register(self.policy,dict(self.ctx,run=51),prior=self.roster,supplement="repeat")
            appended = gate_archive.admissions(self.policy,next_run,{},prior=first)
            for slot in inv.LANES:
                self.assertEqual(first["producers"][slot],appended["producers"][slot])
            self.assertEqual(appended["producers"]["supplement-1"]["conclusion"],"cancelled")
            with self.assertRaisesRegex(ValueError,"replace"):
                gate_archive.admissions(self.policy,next_run,{"first":{}},prior=first)
            extra = deepcopy(first)
            extra["producers"]["supplement-1"] = dict(conclusion="undeclared")
            with self.assertRaisesRegex(ValueError,"replace"):
                gate_archive.admissions(self.policy,next_run,{},prior=extra)
            for broken in (None,appended,dict(first,tickets={})):
                with self.assertRaisesRegex(ValueError,"invalid job ledger"):
                    gate_archive.admissions(self.policy,next_run,{},prior=broken)
            altered = deepcopy(next_run)
            altered["slots"]["first"]["attempt"] = altered["slots"]["repeat"]["attempt"] = 4
            with self.assertRaisesRegex(ValueError,"invalid job ledger"):
                gate_archive.admissions(self.policy,altered,{},prior=first)
