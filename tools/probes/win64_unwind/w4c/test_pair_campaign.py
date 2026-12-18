"""Exercise campaign approvals, attempt identity and projection commitments offline."""
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pair_campaign as pc
from inventory import decode, digest, encode
import positions
import prerequisites as plan
import prerequisite_stream as stream


class Approval(unittest.TestCase):
    def setUp(self):
        self.parent = "a"*40
        self.source = dict(head="b"*40, tree="c"*40, event="push", workflow="d"*64,
                           source=pc.inv.SOURCE, branch=pc.inv.BRANCH, repository=pc.inv.REPOSITORY)
        self.ctx = dict(self.source, run=777, attempt=1)
        prior = pc.candidate(dict(self.source, head=self.parent), "h0-p")
        self.message = "[w4-pair] h0-p "+pc.gate_policy.seal(prior)
        self.root = Path(self.enterContext(TemporaryDirectory()))

    def test_only_approved_parent_and_same_tree(self):
        def check(message=self.message, parent=self.parent, tree=self.source["tree"], **edits):
            return pc.approved(dict(self.source, **edits), message, parent, tree)
        self.assertEqual(check(), pc.candidate(self.source, "h0-p"))
        for change in (dict(tree="0"*40),dict(parent="d"*40),dict(parent=self.parent+" "+"b"*40),
                       dict(message=self.message.replace("h0-p", "p-g")),
                       dict(message=self.message.replace("h0-p", "baseline")),
                       dict(message=self.message+" "),dict(workflow="0"*64),
                       dict(event="workflow_dispatch")):
            with self.subTest(change=change), self.assertRaises(ValueError):
                check(**change)

    def test_bind_both_roles_and_block_replacement(self):
        self.enterContext(patch.object(pc.inv,"actions_context",return_value=self.ctx))
        self.enterContext(patch.object(pc,"policy_at_head",return_value=pc.candidate(self.source,"p-g")))
        out = self.root/"out"
        env = self.enterContext(patch.dict(os.environ,GITHUB_JOB="prepare",GITHUB_OUTPUT=str(out)))
        expected = pc.register(self.root/"pre", "prepare")
        self.assertEqual(set(expected[1]["slots"]),set(pc.inv.LANES))
        env.update({"W4_"+k.upper():v for k,v in (s.split("=",1) for s in out.read_text().splitlines())})
        for job,stage in (("first","worker"),("repeat","worker"),("aggregate","replay")):
            env["GITHUB_JOB"] = job
            self.assertEqual(pc.register(self.root/job,stage),expected)
        with self.assertRaisesRegex(ValueError,"wrong pair campaign job"):
            pc.register(self.root/"wrong","worker")
        with self.assertRaisesRegex(ValueError,"replace"):
            pc.registration(dict(self.ctx,attempt=2))
        for name in ("W4_EXPERIMENT","W4_POLICY_SHA256","W4_ROSTER_SHA256"):
            with patch.dict(env,{name:"changed"}),self.assertRaisesRegex(ValueError,"differs"):
                pc.register(self.root/name,"replay")

    def test_baseline_needs_its_own_marker_and_review(self):
        prior = pc.candidate(dict(self.source,head=self.parent), "baseline")
        marker = "[w4-baseline] "+pc.gate_policy.seal(prior)
        def check(message):
            return pc.approved(self.source,message,self.parent,self.source["tree"])
        self.assertEqual(check(marker),pc.candidate(self.source,"baseline"))
        self.assertEqual(set(check(marker)["approval"]),
                         {"helpers","public_images","value_images","controls_review"})
        for bad in ("[w4-baseline] "+self.message.split()[-1],
                    "[w4-pair] p-g "+marker.split()[-1],
                    marker+"\n[w4-build-only]",marker+" extra"):
            with self.assertRaises(ValueError):
                check(bad)
        with patch.object(pc.controls,"PINS",self.root/"manifest"):
            pc.controls.PINS.write_bytes(encode({"profiles":{pc.PROFILE:{"native_controls_review":"d"*64}}}))
            with self.assertRaisesRegex(ValueError,"missing H1 review"):
                check(marker)

    def test_baseline_replay_is_diagnostic_only(self):
        result = dict(status="held", holds=["pending_witness"], complete=False,
                      qualification_credit=False, checked=1, pending_witness=["case"],
                      unobservable=[], held_host_cap=[], diagnostic_only=[], pending_exclusions=[])
        policy = {"experiment":"baseline"}
        with patch.dict(os.environ,FIRST="{}",REPEAT="{}"), \
             patch.object(pc.gate_archive,"admissions",return_value={"producers":{}}), \
             patch.object(pc.gate_archive,"aggregate",return_value=result) as aggregate:
            self.assertEqual(pc.replay(self.root,policy,{}),3)
            for i,change in enumerate((dict(qualification_credit=True),dict(complete=True),
                                       dict(holds=[]),dict(status="measured"),dict(status="failed"))):
                root = self.root/str(i)
                root.mkdir()
                aggregate.return_value = dict(result,**change)
                with self.subTest(change=change), self.assertRaisesRegex(ValueError,"independent witnesses"):
                    pc.replay(root,policy,{})

    def test_partial_download_preserves_other_lane(self):
        ledger = dict(producers={k:dict(conclusion="success",artifact=str(i))
                                 for i,k in enumerate(pc.inv.LANES,1)})

        def download(cmd, *, stdout, **options):
            stdout.write(b"raw")
            if cmd[-1].endswith("/1/zip"):
                raise pc.subprocess.CalledProcessError(1,cmd)

        def compare(out, receipts, *args, **kwargs):
            self.assertEqual([p.name for p in receipts.iterdir()], ["repeat"])
            self.assertEqual((receipts/"repeat/job.zip").read_bytes(), b"raw")
            raise ValueError("incomplete comparison")

        with patch.dict(os.environ,FIRST="{}",REPEAT="{}"), \
             patch.object(pc.gate_archive,"admissions",return_value=ledger), \
             patch.object(pc.subprocess,"run",side_effect=download), \
             patch.object(pc.gate_archive,"aggregate",side_effect=compare), \
             self.assertRaisesRegex(ValueError,"incomplete comparison"):
            pc.replay(self.root,{"experiment":"p-g"}, {})
        self.assertEqual(decode((self.root/"first-download-error.json").read_bytes())["artifact"],"1")

    def test_failed_pair_keeps_outputs_and_ledger(self):
        policy = pc.candidate(self.source,"h0-p")
        roster = pc.gate_policy.register(policy,self.ctx)
        failure = dict(conclusion="failure",job_id="19")
        with patch.dict(os.environ,FIRST='{"w4_admission":"partial"}',REPEAT="{}"), \
             patch.object(pc.gate_policy,"check"), \
             patch.object(pc.gate_archive.gate_jobs,"outcome",return_value=failure), \
             self.assertRaisesRegex(ValueError,"incomplete"):
            pc.replay(self.root,policy,roster)
        raw = decode((self.root/"outputs.json").read_bytes())
        self.assertEqual(raw["first"]["w4_admission"],"partial")
        ledger = decode((self.root/"ledger.json").read_bytes())
        self.assertEqual(ledger["producers"]["first"],failure)
        self.assertEqual(decode((self.root/"comparison/coverage.json").read_bytes())["status"],"failed")


class NumericProjection(unittest.TestCase):
    def test_private_plan_commitment_and_reference_values(self):
        path = pc.pair_numeric_fixture.PATH
        data = plan.reconcile(path,positions.INDEX)
        self.assertEqual(digest(encode(data)), "a20bfe42eeb37ed49c9cb8ccbc806ddab2211b966bd7856feae51402360b3374")
        table, thresholds = stream.oracle(path,data["sources"])
        self.assertEqual((len(table),len(thresholds)),(65536,763))
        self.assertEqual(set(plan.selectors(path,data["sources"])),{"H0","P","G"})
        with self.assertRaisesRegex(ValueError,"different Gate A"):
            plan.reconcile(path,"0"*64)
        with TemporaryDirectory() as folder:
            changed = Path(folder)/"input"
            changed.write_bytes(path.read_bytes() + b"x")
            with self.assertRaisesRegex(ValueError,"changed paired"):
                plan.reconcile(changed,positions.INDEX)
