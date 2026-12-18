"""Offline entry twins. No Windows subprocess, live GitHub request or approval."""
from copy import deepcopy
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

sys.path.insert(0,str(Path(__file__).resolve().parent))
import baseline_inputs
import controls
import cpu
import entry_admission as admission
import entry_campaign as campaign
import entry_compare as compare
import entry_products as products
import entry_scope
import gate_policy
import guards
import inventory as inv
from inventory import digest, encode
import numerical_plan
import path_process
import supplement_inputs
from test_cpu import FULL


class Campaign(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.context = dict(repository=inv.REPOSITORY,branch=inv.BRANCH,source=inv.SOURCE,
                           head="f"*40,tree="9"*40,workflow="8"*64,event="push",attempt=1,run=800)
        cls.pins = json.loads(controls.PINS.read_bytes())
        cls.ref = products.reference()
        cls.stack = cls.pins["profiles"][cls.ref["profile"]]["stack"]
        cls.registered = admission.registration(cls.context)
        cls.host = cpu.inventory("GenuineIntel",1,FULL[:5]+[0,0,FULL[7]])
        cls.record = dict(inv.header(cls.context,"first"),allocation="1"*32,cpu=cls.host,stack=cls.stack)

    def test_distinct_contract_and_empty_marker(self):
        policy = self.registered["policy"]
        self.assertFalse(policy["contract"]["qualification_credit"])
        parent = "c"*40
        before = dict(policy,checkout=dict(policy["checkout"],head=parent))
        msg = "[w4-entry] "+gate_policy.seal(before)
        tree = self.context["tree"]
        admission.marker(policy,msg,parent,tree)
        for values in [(msg,parent,"1"*40),(msg,self.context["head"],tree),
                       (msg.replace("entry","diagnostic"),parent,tree),(msg+" extra",parent,tree),
                       (msg,parent+" "+parent,tree)]:
            with self.assertRaises(ValueError):
                admission.marker(policy,*values)
        for change in (dict(attempt=True),dict(attempt=2),dict(event="workflow_dispatch"),
                       dict(source="0"*40),dict(branch="main")):
            with self.assertRaises(ValueError):
                admission.registration(dict(self.context,**change))
        # Simulate an absent approval even on a later explicitly approved checkout.
        pins = deepcopy(self.pins)
        profile = pins["profiles"][self.ref["profile"]]
        profile.pop("entry_approval",None)
        with patch.object(controls,"PINS") as file,patch.object(inv,"checkout",return_value=policy["checkout"]), \
                patch.object(inv,"git") as git:
            file.read_bytes.return_value = encode(pins)
            with self.assertRaisesRegex(ValueError,"no entry execution approval"):
                admission.check_approval(admission.registration(self.context),self.context)
            git.assert_not_called()
            profile["entry_approval"] = gate_policy.seal(policy["contract"])
            file.read_bytes.return_value = encode(pins)
            approved = admission.registration(self.context)
            sealed = dict(approved["policy"],checkout=before["checkout"])
            git.side_effect = ["[w4-entry] "+gate_policy.seal(sealed),parent,tree]
            admission.check_approval(approved,self.context)

    def test_raw_cpu_stack_and_roster(self):
        def admit(record,reg=self.registered):
            return admission.admit(reg,self.context,"first",record)
        row,_ = admit(self.record)
        self.assertEqual(row["stack"],self.ref["stack"])
        for bit in (5,16,17,30,31):
            regs = FULL.copy()
            regs[3] &= ~(1<<bit)
            bad = cpu.inventory("GenuineIntel",1,regs)
            with self.assertRaises(ValueError):
                admit(dict(self.record,cpu=bad))
        for regs in (FULL[:-1]+[7], [FULL[0],FULL[1]&~(1<<12),*FULL[2:]],
                     [FULL[0],FULL[1]&~(1<<29),*FULL[2:]]):
            with self.assertRaises(ValueError):
                admit(dict(self.record,cpu=cpu.inventory("GenuineIntel",1,regs)))
        with self.assertRaises(ValueError):
            admit(dict(self.record,stack=dict(self.stack,link_sha256="a"*64)))
        missing = deepcopy(self.registered)
        missing["roster"]["slots"].pop("repeat")
        with self.assertRaises(ValueError):
            admit(self.record,missing)

    def test_ineligible_inventory_retained_before_any_control(self):
        with TemporaryDirectory() as tmp,patch.object(inv,"actions_context",return_value=self.context), \
                patch.object(admission,"check_approval"),patch.object(controls,"collect") as collect:
            root = Path(tmp)
            host = cpu.inventory("GenuineIntel",1,FULL[:-1]+[7])
            raw = encode(dict(self.record,cpu=host))
            (root/inv.MEMBER).write_bytes(raw)
            with self.assertRaisesRegex(ValueError,"unsupported entry host"):
                campaign.prepare(root/"entry",self.registered,root,"first")
            self.assertEqual((root/"entry"/inv.MEMBER).read_bytes(),raw)
            collect.assert_not_called()

    def test_entry_reference_survives_windows_checkout(self):
        # Require the checkout rule while keeping the reader byte-exact.
        name = products.FILE.relative_to(inv.ROOT).as_posix()
        self.assertEqual(inv.git("check-attr","eol","--",name),name+": eol: lf")
        original = products.FILE.read_bytes()
        self.assertEqual(digest(original),products.REFERENCE)
        with patch.object(products,"FILE") as file:
            file.read_bytes.return_value = original.replace(b"\n",b"\r\n")
            with self.assertRaisesRegex(ValueError,"entry product reference"):
                products.reference()

    def test_scope_rejects_changed_multiplicity(self):
        full = entry_scope.baseline_plan.manifest(baseline_inputs.PATH)
        scope = entry_scope.scopes()
        self.assertEqual(sum(map(len,scope.values())),4140)
        uid = next(u for u,row in scope["S1"].items() if row["key"][6]=="numerical")
        full["S1"][uid]["count"] += 1
        with patch.object(entry_scope.baseline_plan,"manifest",return_value=full),self.assertRaises(ValueError):
            entry_scope.scopes()

    def test_reject_guard_drift_before_launch(self):
        with TemporaryDirectory() as tmp,patch.object(guards.sys,"platform","win32"), \
                patch.object(guards,"_build",return_value=[]),patch.object(guards,"Image") as image, \
                patch.object(guards,"_launch") as launch:
            image.return_value.data = b"changed"
            with self.assertRaisesRegex(ValueError,"uncommissioned guard"):
                guards.run(Path(tmp)/"guard",self.host,expected_image=self.ref["all_images"]["guard/S1"])
            launch.assert_not_called()

    def test_observation_requires_the_reconstructed_publication(self):
        with TemporaryDirectory() as tmp,patch.object(campaign,"_observe",side_effect=RuntimeError("entered")) as run:
            root = Path(tmp)
            raw = encode(dict(inventory=self.record,nonce="a"*64))
            plan = campaign.Schedule(raw,{}, {})
            archive = root/"before.zip"
            with ZipFile(archive,"x") as z:
                z.writestr("preflight.json",raw)
            meta = dict(id=123,name="w4-preflight-first-1",run=self.context["run"],attempt=1,
                        repository=self.context["repository"],head=self.context["head"],job="first",
                        sha256=controls.sha(archive))
            seal = root/"preflight.json"
            seal.write_bytes(raw+b" ")
            with self.assertRaises(ValueError):
                campaign._finish(root,plan,archive,meta,stage=root)
            seal.write_bytes(raw)
            with self.assertRaises(ValueError):
                campaign._finish(root,plan,archive,dict(meta,job="repeat"),stage=root)
            run.assert_not_called()
            with self.assertRaisesRegex(RuntimeError,"entered"):
                campaign._finish(root,plan,archive,meta,stage=root)
            run.assert_called_once()

    def test_full_path_schedule_and_shared_outputs(self):
        scopes = entry_scope.scopes()
        catalog = numerical_plan.load(baseline_inputs.PATH)
        shared = 0
        for mode,bound in supplement_inputs.load()[1].items():
            spec = path_process.plan(bound,catalog,scopes[mode],self.host,self.ref["path_pairs"][mode]).seal
            outcomes = {t["key"]:dict(order=t["events"],route=t["route"],output=t["expected"])
                        for t in spec["trials"]}
            row = dict(mode=mode,assigned=spec["assigned"],grid=spec["grid"],held={},
                       results=outcomes,plan=digest(encode(spec)),qualification_credit=False)
            def check(other):
                return compare._paths(bound,scopes[mode],dict.fromkeys(inv.LANES,spec),
                                      dict(first=row,repeat=other))
            result = check(row)
            shared += result["checks"]["shared_trials"]
            changed = deepcopy(row)
            trial = next(iter(spec["assigned"]))
            changed["results"][trial]["output"] = "b"*64
            with self.assertRaisesRegex(ValueError,"cross-host"):
                check(changed)
            changed["results"].pop(trial)
            with self.assertRaises(ValueError):
                check(changed)
            with self.assertRaises(ValueError):
                check(dict(row,plan="0"*64))
        self.assertEqual(shared,1240)
