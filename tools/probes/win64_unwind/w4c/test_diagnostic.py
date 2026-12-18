"""Offline workflow boundary tests. No native processes, credentials or provider queries."""
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

sys.path.insert(0,str(Path(__file__).resolve().parent))
import diagnostic as adapter
import gate_jobs
import inventory as inv
from inventory import decode, digest, encode


class Workflow(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(TemporaryDirectory()))
        self.ctx = dict(repository=inv.REPOSITORY,branch=inv.BRANCH,head="a"*40,
                        tree="b"*40,workflow="d"*64,source=inv.SOURCE,event="push",run=17,attempt=1)
        self.enterContext(patch.dict(os.environ,dict(GITHUB_OUTPUT=str(self.folder/"out"),
            RUNNER_ENVIRONMENT="github-hosted",RUNNER_OS="Windows",RUNNER_ARCH="X64"),clear=True))

    def test_job_and_earlier_registration(self):
        reg = adapter.admission.registration(self.ctx)
        os.environ.update(W4_EXPERIMENT="diagnostic",W4_POLICY_SHA256=adapter.seal(reg["policy"]),
                          W4_ROSTER_SHA256=adapter.seal(reg["roster"]))
        self.enterContext(patch.object(adapter.admission,"check_approval"))
        for stage in ("prepare","seal","observe"):
            def call():
                return adapter._registration(self.ctx,"first",stage,self.folder)
            self.assertEqual(call(),reg)
            for key in ("GH_TOKEN","GITHUB_TOKEN","RUNNER_OS","RUNNER_ENVIRONMENT","RUNNER_ARCH",
                        "W4_EXPERIMENT","W4_ROSTER_SHA256","W4_POLICY_SHA256"):
                with self.subTest(stage=stage,key=key),patch.dict(os.environ,{key:"wrong"}):
                    with self.assertRaises(ValueError):
                        call()
        with self.assertRaises(ValueError):
            adapter._registration(self.ctx,"aggregate","fetch",self.folder)

    def test_registration_denial_precedes_any_work(self):
        os.environ.update(GITHUB_JOB="prepare",RUNNER_OS="Linux",RUNNER_TEMP=str(self.folder))
        with patch.object(inv,"actions_context",return_value=self.ctx), \
             patch.object(adapter.admission,"check_approval",side_effect=ValueError("unapproved")), \
             patch.object(sys,"argv",["diagnostic.py","register"]),self.assertRaisesRegex(ValueError,"unapproved"):
            adapter.main()
        self.assertFalse(list(self.folder.iterdir()))

    def test_unchanged_publication_required_before_collect(self):
        data = dict(inventory=dict(context=self.ctx,job="first"),nonce="b"*64)
        root = self.folder/"w4-diagnostic"
        root.mkdir()
        raw = encode(data)
        (root/"preflight.json").write_bytes(raw)
        private = self.folder/"w4-publication"
        private.mkdir()
        archive = private/"preflight.zip"
        with ZipFile(archive,"x") as z:
            z.writestr("preflight.json",raw)
        meta = dict(id=4,run=17,attempt=1,job="first",name="w4-preflight-first-1",
                    head=self.ctx["head"],repository=inv.REPOSITORY,sha256=adapter.controls.sha(archive))
        (private/"metadata.json").write_bytes(encode(meta))
        token = adapter.admission.publication(archive,meta,data)
        os.environ.update(W4_SEALED=digest(raw),W4_PUBLISHED=token,
                          **{"W4_"+k.upper():"c"*64 for k in adapter.CONTROL_KEYS})
        receipt = dict(listing="a"*64,summary="b"*64,preflight=digest(raw),challenge=token)
        collect = self.enterContext(patch.object(adapter.campaign,"collect",return_value=receipt))
        def call():
            adapter._observe(root,self.folder,{},"first")
        call()
        collect.assert_called_once()
        collect.reset_mock()
        for key in ("W4_SEALED","W4_PUBLISHED"):
            with patch.dict(os.environ,{key:"f"*64}),self.assertRaises(ValueError):
                call()
        (private/"metadata.json").write_bytes(encode(dict(meta,id=5)))
        with self.assertRaises(ValueError):
            call()
        (private/"metadata.json").write_bytes(encode(meta))
        archive.write_bytes(archive.read_bytes()+b"changed")
        with self.assertRaises(ValueError):
            call()
        collect.assert_not_called()

    def test_ordered_stages_on_both_jobs(self):
        workflow = (inv.ROOT/inv.WORKFLOW).read_text()
        first,rest = workflow.split("\n  repeat:\n")
        self.assertEqual(first.split("\n  first:\n")[1].split("    outputs:\n")[1].strip(),
                         rest.split("\n  aggregate:\n")[0].split("    outputs:\n")[1].strip())
        for lane,body in [("first",first.split("\n  first:\n")[1]),("repeat",rest.split("\n  aggregate:\n")[0])]:
            with self.subTest(lane=lane):
                self.assertIn("needs: prepare",body)
                self.assertIn("if: env.W4_EXPERIMENT != 'diagnostic'",body)
                body = body.replace("${{ env.W4_EXPERIMENT }}","diagnostic")
                sections = body.split("      - name: ")
                steps = {s.splitlines()[0]:s for s in sections[1:]}
                self.assertEqual([s.splitlines()[0] for s in sections[1:] if s.splitlines()[0] in
                                  gate_jobs.DIAGNOSTIC_STEPS],list(gate_jobs.DIAGNOSTIC_STEPS))
                self.assertEqual(body.count("GH_TOKEN:"),1)
                self.assertIn("GH_TOKEN:",steps["Retrieve diagnostic preflight"])
                self.assertNotIn("GITHUB_TOKEN:",body)


class Replay(unittest.TestCase):
    def setUp(self):
        self.base = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.dict(os.environ,{},clear=True))
        self.ctx = dict(repository=inv.REPOSITORY,branch=inv.BRANCH,head="c"*40,event="push",run=17,attempt=1)
        repo = dict(id=37,full_name=inv.REPOSITORY)
        self.run = dict(id=17,run_attempt=1,path=inv.WORKFLOW,head_sha=self.ctx["head"],
                        head_branch=inv.BRANCH,event="push",repository=repo,head_repository=repo)
        self.jobs,self.uploads,self.data,self.outputs = [],{},{},{}
        for i,lane in enumerate(inv.LANES):
            steps = [dict(number=n,name=name,conclusion="success")
                     for n,name in enumerate(gate_jobs.DIAGNOSTIC_STEPS,1)]
            # Times from the first successful producer in run 50334678349.
            observe, = (s for s in steps if s["name"]=="Run diagnostic observers")
            observe.update(started_at="2026-12-18T16:14:37Z",completed_at="2026-12-18T16:16:41Z")
            self.jobs.append(dict(id=100+i,runner_id=200+i,runner_name=lane,labels=["windows-2025"],
                             name="W4 diagnostic "+lane,run_id=17,head_sha=self.ctx["head"],
                             conclusion="success",status="completed",steps=steps))
            out = {"diagnostic_"+k:digest((lane+k).encode())
                   for k in adapter.CONTROL_KEYS+adapter.RECEIPT_KEYS}
            out.update(sealed=out["diagnostic_preflight"],published=out["diagnostic_challenge"])
            for kind in ("preflight","diagnostic"):
                uid = len(self.uploads)+1
                self.data[uid] = (lane+kind).encode()
                signature = "sha256:"+digest(self.data[uid])
                run = dict(id=17,repository_id=37,head_repository_id=37,
                           head_branch=inv.BRANCH,head_sha=self.ctx["head"])
                self.uploads[uid] = dict(id=uid,name=f"w4-{kind}-{lane}-1",digest=signature,
                                         created_at=("2026-12-18T16:14:31Z" if kind=="preflight"
                                                     else "2026-12-18T16:16:49Z"),
                                         expired=False,workflow_run=run)
                out[kind+"_id"],out[kind+"_digest"] = str(uid),signature
            self.outputs[lane] = out
            os.environ[lane.upper()+"_RESULT"] = "success"
        self.enterContext(patch.object(gate_jobs,"_get",side_effect=self.get))
        self.enterContext(patch.object(subprocess,"run",side_effect=self.download))
        self.reader = self.enterContext(patch.object(adapter.campaign,"replay_lane",side_effect=self.check))
        held = dict(status="held",qualification_credit=False)
        self.compare = self.enterContext(patch.object(adapter.supplement_compare,"compare",return_value=held))

    def get(self,path,*,pages=False):
        if pages:
            self.assertEqual(path,"runs/17/attempts/1/jobs?per_page=100")
            return [dict(total_count=len(self.jobs),jobs=self.jobs)]
        if path=="runs/17/attempts/1":
            return self.run
        return self.uploads[int(path.removeprefix("artifacts/"))]

    def download(self,cmd,*,stdout,timeout,check):
        self.assertEqual(cmd[:4],["gh","api","--hostname","github.com"])
        self.assertTrue(check and timeout>0)
        stdout.write(self.data[int(cmd[-1].split("/")[-2])])

    def check(self,root,registered,context,lane,preflight,meta,capture,expected,producer,earlier):
        self.assertEqual(preflight.read_bytes(),(lane+"preflight").encode())
        self.assertEqual(capture.read_bytes(),(lane+"diagnostic").encode())
        self.assertEqual(expected,digest(capture.read_bytes()))
        self.assertEqual(context,self.ctx)
        self.assertEqual(meta["job"],lane)
        for fields,keys in [(producer,adapter.RECEIPT_KEYS),(earlier,adapter.CONTROL_KEYS)]:
            if fields!={k:digest((lane+k).encode()) for k in keys}:
                raise ValueError("reconstructed receipt mismatch")
        return lane

    def run_pair(self,*,failure=False):
        root = self.base/str(len(list(self.base.iterdir())))
        for lane,outputs in self.outputs.items():
            os.environ[lane.upper()] = json.dumps(outputs)
        if failure:
            with self.assertRaises(ExceptionGroup) as errors:
                adapter.replay(root,{},self.ctx)
            self.assertTrue(all(isinstance(e,ValueError) for e in errors.exception.exceptions))
            self.assertFalse((root/"comparison.json").exists())
            self.compare.assert_not_called()
        else:
            self.assertEqual(adapter.replay(root,{},self.ctx),3)
            self.assertEqual(self.compare.call_count,1)
            self.assertEqual(self.compare.call_args.args[1],dict(first="first",repeat="repeat"))
        ledger = decode((root/"ledger.json").read_bytes())
        self.assertEqual(ledger["status"],"incomplete" if failure else "held")
        self.assertIs(ledger["qualification_credit"],False)
        return ledger["producers"]

    def test_both_receipts_can_only_hold(self):
        rows = self.run_pair()
        self.assertTrue(all(v["replayed"] for v in rows.values()))

    def test_upload_times_must_bracket_observation(self):
        observe, = (s for s in self.jobs[0]["steps"] if s["name"]=="Run diagnostic observers")
        before,after = self.uploads[1],self.uploads[2]
        for row,field,value in (
                (before,"created_at","2026-12-18T16:16:59Z"),  # Review 114, F1e
                (before,"created_at","2026-12-18T16:14:39Z"),
                (after,"created_at","2026-12-18T16:16:39Z"),
                (observe,"completed_at","2026-12-18T16:14:36Z"),
                (observe,"started_at",None),
                (observe,"completed_at","2026-12-18T16:16:41"),
                (before,"created_at","2026-02-30T16:14:31Z"),
                (after,"created_at",False)):
            with self.subTest(field=field,value=value),patch.dict(row,{field:value}):
                rows = self.run_pair(failure=True)
                self.assertFalse(rows["first"]["replayed"])
                self.assertTrue(rows["repeat"]["replayed"])

    def test_upload_and_step_clocks_can_round_to_adjacent_seconds(self):
        self.uploads[1]["created_at"] = "2026-12-18T16:14:38Z"
        self.uploads[2]["created_at"] = "2026-12-18T16:16:40Z"
        self.assertTrue(self.run_pair()["first"]["replayed"])

    def test_no_credit_even_if_comparison_claims_it(self):
        self.compare.return_value = dict(status="held",qualification_credit=True)
        for lane,out in self.outputs.items():
            os.environ[lane.upper()] = json.dumps(out)
        root = self.base/"review"
        with self.assertRaisesRegex(ValueError,"prohibited"):
            adapter.replay(root,{},self.ctx)
        ledger = decode((root/"ledger.json").read_bytes())
        self.assertEqual(ledger["comparison_error"],"ValueError")
        self.assertEqual(ledger["status"],"incomplete")
        self.assertFalse((root/"comparison.json").exists())

    def test_null_or_missing_outputs_do_not_hide_provider_result(self):
        for conclusion,out in (("failure",None),("cancelled",dict(preflight_digest=None)),
                               ("skipped",{}),("timed_out",None),(None,None)):
            with self.subTest(conclusion=conclusion),patch.dict(self.jobs[0],conclusion=conclusion):
                self.outputs["first"] = out
                rows = self.run_pair(failure=True)
                self.assertEqual(rows["first"]["provider"],conclusion or "incomplete")
                self.assertEqual(rows["first"]["job_id"],100)
                self.assertTrue(rows["repeat"]["replayed"])
        self.jobs.pop(0)
        self.assertEqual(self.run_pair(failure=True)["first"]["provider"],"missing")

    def test_concurrent_failures_preserve_both_outcomes(self):
        self.jobs[0]["conclusion"] = "failure"
        self.jobs[1]["conclusion"] = "cancelled"
        rows = self.run_pair(failure=True)
        self.assertEqual([rows[lane]["provider"] for lane in inv.LANES],["failure","cancelled"])
        self.reader.assert_not_called()

    def test_success_is_distinct_from_artifact_validity(self):
        out = self.outputs["first"]
        for key in out:
            with self.subTest(key=key),patch.dict(out,{key:None}):
                rows = self.run_pair(failure=True)
                self.assertEqual(rows["first"]["provider"],"success")
                self.assertFalse(rows["first"]["replayed"])
                self.assertTrue(rows["repeat"]["replayed"])
        with patch.dict(os.environ,FIRST_RESULT="failure"):
            self.assertFalse(self.run_pair(failure=True)["first"]["replayed"])
        for field in (*adapter.CONTROL_KEYS,*adapter.RECEIPT_KEYS):
            with patch.dict(out,{"diagnostic_"+field:"f"*64}):
                self.assertFalse(self.run_pair(failure=True)["first"]["replayed"])

    def test_both_producer_and_upload_identities(self):
        for obj,mutation in ((self.run,dict(run_attempt=2)),(self.run,dict(head_sha="e"*40)),
                             (self.jobs[1],dict(runner_id=200)),(self.jobs[0],dict(name="unexpected")),
                             (self.uploads[1],dict(name="w4-preflight-repeat-1")),
                             (self.uploads[2],dict(expired=True)),(self.uploads[2],dict(digest="c"*64)),
                             (self.uploads[1]["workflow_run"],dict(head_sha="e"*40)),
                             (self.outputs["first"],dict(preflight_id="2",diagnostic_id="1"))):
            with self.subTest(mutation=mutation),patch.dict(obj,mutation):
                self.assertFalse(self.run_pair(failure=True)["first"]["replayed"])
        for uid in (1,2):
            with patch.dict(self.data,{uid:b"substitute"}):
                rows = self.run_pair(failure=True)
                self.assertFalse(rows["first"]["replayed"])
                self.assertTrue(rows["repeat"]["replayed"])

    def test_all_six_provider_steps_are_required_in_order(self):
        steps = self.jobs[0]["steps"]
        for i,step in enumerate(steps):
            for change in (dict(name="other"),dict(number=8 if i==0 else 1),
                           dict(conclusion="skipped"),dict(conclusion="failure")):
                with self.subTest(i=i,change=change),patch.dict(step,change):
                    self.assertFalse(self.run_pair(failure=True)["first"]["replayed"])
        steps.append(steps[1].copy())
        self.assertFalse(self.run_pair(failure=True)["first"]["replayed"])
