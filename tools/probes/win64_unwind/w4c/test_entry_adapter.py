"""Exercise entry transport with local ZIPs and a simulated hosted attempt."""
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

sys.path.insert(0,str(Path(__file__).resolve().parent))
import diagnostic as transport
from entry_adapter import ENTRY
import gate_jobs
import inventory as inv
from inventory import decode, digest, encode
import test_diagnostic as diagnostic_fixtures


class EntryWorkflow(unittest.TestCase):
    def setUp(self):
        self.temp = Path(self.enterContext(TemporaryDirectory())).resolve(strict=True)
        self.ctx = dict(repository=inv.REPOSITORY,branch=inv.BRANCH,head="3"*40,
                        event="push",attempt=1,run=51)
        self.reg = dict(policy={"contract":"entry"},roster={"run":51})
        self.enterContext(patch.dict(os.environ,dict(RUNNER_TEMP=str(self.temp),
            GITHUB_OUTPUT=str(self.temp/"out"),GITHUB_JOB="first",RUNNER_OS="Windows",
            RUNNER_ARCH="X64",RUNNER_ENVIRONMENT="github-hosted"),clear=True))
        self.enterContext(patch.object(inv,"actions_context",return_value=self.ctx))
        self.enterContext(patch.object(ENTRY.admission,"registration",return_value=self.reg))
        self.approve = self.enterContext(patch.object(ENTRY.admission,"check_approval"))

    def call(self,stage):
        with patch.object(sys,"argv",["entry_adapter.py",stage]):
            return transport.main(ENTRY)

    def test_missing_approval_precedes_registration_or_collection(self):
        self.approve.side_effect = ValueError("unapproved")
        with patch.dict(os.environ,GITHUB_JOB="prepare",RUNNER_OS="Linux"), self.assertRaisesRegex(
                ValueError,"unapproved"):
            self.call("register")
        with patch.object(inv,"collect") as collect, self.assertRaisesRegex(ValueError,"unapproved"):
            self.call("prepare")
        collect.assert_not_called()
        self.assertEqual(list(self.temp.iterdir()),[])

    def test_isolated_producers_require_prior_entry_registration(self):
        with patch.dict(os.environ,GITHUB_JOB="prepare",RUNNER_OS="Linux"):
            self.call("register")
        facts = dict(row.split("=",1) for row in (self.temp/"out").read_text().splitlines())
        self.assertEqual(facts["experiment"],"entry")
        os.environ.update({"W4_"+k.upper():v for k,v in facts.items()})
        with patch.object(inv,"collect"), patch.object(ENTRY.campaign,"prepare") as prepare:
            self.call("prepare")
            prepare.assert_called_once_with(self.temp/"w4-entry",self.reg,self.temp/"w4-entry-inventory","first")
            prepare.reset_mock()
            for key in ("W4_EXPERIMENT","W4_POLICY_SHA256","W4_ROSTER_SHA256","RUNNER_ARCH",
                        "GITHUB_JOB","RUNNER_ENVIRONMENT","GH_TOKEN","GITHUB_TOKEN"):
                with self.subTest(key=key),patch.dict(os.environ,{key:"diagnostic"}),self.assertRaises(ValueError):
                    self.call("prepare")
            prepare.assert_not_called()

    def test_registration_failure_keeps_both_reported_outcomes(self):
        os.environ.update(GITHUB_JOB="aggregate",RUNNER_OS="Linux",W4_EXPERIMENT="entry",
                          W4_POLICY_SHA256=transport.seal(self.reg["policy"]),
                          W4_ROSTER_SHA256=transport.seal(self.reg["roster"]),
                          FIRST_RESULT="failure",REPEAT_RESULT="cancelled")
        for key in ("W4_POLICY_SHA256","W4_ROSTER_SHA256"):
            with self.subTest(key=key),TemporaryDirectory() as tmp, \
                    patch.dict(os.environ,{key:"","RUNNER_TEMP":tmp}), \
                    patch.object(transport,"_producer") as producer:
                with self.assertRaisesRegex(ValueError,"external campaign registration"):
                    self.call("replay")
                producer.assert_not_called()
                folder = Path(tmp)/"w4-entry-review"
                self.assertEqual({p.name for p in folder.iterdir()},{"ledger.json"})
                ledger = decode((folder/"ledger.json").read_bytes())
                self.assertEqual(ledger["status"],"incomplete")
                self.assertIs(ledger["qualification_credit"],False)
                self.assertIsNone(ledger["registration"])
                self.assertEqual(ledger["registration_error"],"ValueError")
                for lane,row in ledger["producers"].items():
                    self.assertEqual(row,dict(provider="unverified",replayed=False,
                                              result=os.environ[lane.upper()+"_RESULT"]))

    def test_publication_retrieved_and_verified_before_observation(self):
        lane = "first"
        root = self.temp/"w4-entry"
        root.mkdir()
        data = dict(inventory=dict(context=self.ctx,job=lane),nonce="6"*64)
        raw = encode(data)
        (root/"preflight.json").write_bytes(raw)
        archive = self.temp/"upload.zip"
        with ZipFile(archive,"x") as z:
            z.writestr("preflight.json",raw)
        meta = dict(id=3,run=51,attempt=1,job=lane,name="w4-preflight-first-1",
                    head=self.ctx["head"],repository=inv.REPOSITORY,sha256=transport.controls.sha(archive))
        token = ENTRY.admission.publication(archive,meta,data)
        os.environ.update(W4_PREFLIGHT_ID="3",W4_PREFLIGHT_DIGEST=meta["sha256"],W4_SEALED=digest(raw),
                          **{"W4_"+k.upper():"4"*64 for k in transport.CONTROL_KEYS})
        def download(folder,name,upload):
            self.assertEqual(upload,dict(id="3",digest=meta["sha256"]))
            target = folder/(name+".zip")
            target.write_bytes(archive.read_bytes())
            return target
        receipt = dict(listing="2"*64,summary="3"*64,preflight=digest(raw),challenge=token)
        collect = self.enterContext(patch.object(ENTRY.campaign,"collect",return_value=receipt))
        with patch.object(gate_jobs,"published",return_value=meta),patch.object(transport,"_download",download):
            transport._published(root,self.temp,self.ctx,lane,ENTRY)
        collect.assert_not_called()
        self.assertEqual((self.temp/"out").read_text(),"published="+token+"\n")
        os.environ["W4_PUBLISHED"] = token
        transport._observe(root,self.temp,self.reg,lane,ENTRY)
        collect.assert_called_once()
        collect.reset_mock()
        for key in ("W4_PUBLISHED","W4_SEALED"):
            with patch.dict(os.environ,{key:"a"*64}), self.assertRaises(ValueError):
                transport._observe(root,self.temp,self.reg,lane,ENTRY)
        (self.temp/"w4-publication"/"preflight.zip").write_bytes(archive.read_bytes()+b"changed")
        with self.assertRaises(ValueError):
            transport._observe(root,self.temp,self.reg,lane,ENTRY)
        collect.assert_not_called()

    def test_entry_dispatch_excludes_legacy_stages_and_credentials(self):
        workflow = (inv.ROOT/inv.WORKFLOW).read_text()
        guard,registration = workflow.split("      - name: Register the approved entry",1)
        denied = guard.split("Reject mixed entry requests and retries",1)[1]
        for marker in ("entry","diagnostic","observers","build-only","pair","baseline"):
            self.assertIn(f"[w4-{marker}]",denied)
        self.assertIn("github.run_attempt != '1'",denied)
        self.assertIn("run: exit 1",denied)
        self.assertIn("entry_adapter.py register",registration)
        for lane,next_job in zip(inv.LANES,("repeat","aggregate")):
            body = workflow.split(f"\n  {lane}:\n")[1].split(f"\n  {next_job}:\n")[0]
            self.assertIn("needs.prepare.outputs.experiment == 'entry' || !",body)
            self.assertIn("if: env.W4_EXPERIMENT != 'diagnostic' && env.W4_EXPERIMENT != 'entry'",body)
            steps = body.replace("${{ env.W4_EXPERIMENT }}","entry").split("      - name: ")[1:]
            self.assertEqual(tuple(s.splitlines()[0] for s in steps[1:]),gate_jobs.ENTRY_STEPS)
            self.assertEqual([s.splitlines()[0] for s in steps if "GH_TOKEN:" in s],["Retrieve entry preflight"])
            self.assertIn("w4-entry-${{ github.job }}-${{ github.run_attempt }}",steps[-1])
            self.assertIn("**/*.[dD][lL][lL]",steps[-1])
            self.assertIn("W4_PUBLISHED: ${{ steps.retrieve.outputs.published }}",steps[-2])
        self.assertIn("W4_READERS: ${{ steps.readers.outcome }}",workflow)


class EntryReplay(unittest.TestCase):
    def setUp(self):
        # Use the same provider response shapes and offline gh stub as the historical replay.
        provider = diagnostic_fixtures.Replay()
        self.addCleanup(provider.doCleanups)
        provider.setUp()
        self.provider = provider
        for job in provider.jobs:
            job["name"] = job["name"].replace("diagnostic","entry")
            # Preserve the six actual phase boundaries of the first D113 job.
            times = ("16:10:21","16:14:15","16:14:30","16:14:31","16:14:37","16:16:41","16:16:49")
            for step,start,end in zip(job["steps"],times[:-1],times[1:],strict=True):
                step.update(name=step["name"].replace("diagnostic","entry"),
                            started_at="2026-12-18T"+start+"Z",completed_at="2026-12-18T"+end+"Z")
        for info in provider.uploads.values():
            info["name"] = info["name"].replace("-diagnostic-","-entry-")
        self.outputs = {lane:{key.replace("diagnostic_","entry_"):value for key,value in row.items()}
                        for lane,row in provider.outputs.items()}
        os.environ["W4_READERS"] = "success"
        self.enterContext(patch.object(ENTRY.campaign,"replay_lane",side_effect=provider.check))
        self.compare = self.enterContext(patch.object(ENTRY.comparison,"compare",return_value=dict(
            status="pending_review",qualification_credit=False)))

    def run_pair(self,*,failure=None):
        for lane,out in self.outputs.items():
            os.environ[lane.upper()] = json.dumps(out)
        root = self.provider.base/str(len(list(self.provider.base.iterdir())))
        if failure is None:
            self.assertEqual(transport.replay(root,{},self.provider.ctx,ENTRY),0)
        else:
            with self.assertRaises(failure):
                transport.replay(root,{},self.provider.ctx,ENTRY)
        ledger = decode((root/"ledger.json").read_bytes())
        self.assertEqual(ledger["schema"],"w4-entry-ledger-1")
        self.assertIs(ledger["qualification_credit"],False)
        self.assertEqual(ledger["status"],"incomplete" if failure else "pending_review")
        self.assertEqual((root/"comparison.json").is_file(),failure is None)
        self.provider.compare.assert_not_called()
        self.provider.reader.assert_not_called()
        return ledger["producers"]

    def test_complete_receipt_is_only_pending_review(self):
        rows = self.run_pair()
        self.assertTrue(all(row["replayed"] for row in rows.values()))
        jobs = self.compare.call_args.args[2]
        self.assertEqual({r[k] for r in jobs.values() for k in ("artifact_id","result_id")},{1,2,3,4})
        for change in (dict(status="held"),dict(status="accepted"),dict(qualification_credit=True)):
            with patch.dict(self.compare.return_value,change):
                self.run_pair(failure=ValueError)

    def test_unavailable_readers_do_not_mask_valid_producer_replays(self):
        with patch.dict(os.environ,W4_READERS="failure"):
            self.assertTrue(all(r["replayed"] for r in self.run_pair(failure=ValueError).values()))
        self.compare.assert_not_called()

    def test_reused_attempt_runner_or_failed_job(self):
        for changed,value in ((self.provider.ctx,dict(attempt=2)),(self.provider.ctx,dict(event="workflow_dispatch")),
                              (self.provider.jobs[0],dict(runner_id=self.provider.jobs[1]["runner_id"]))):
            with patch.dict(changed,value):
                self.assertFalse(self.run_pair(failure=ExceptionGroup)["first"]["replayed"])
        with patch.dict(self.provider.jobs[0],conclusion="cancelled"),patch.dict(self.outputs,first=None):
            rows = self.run_pair(failure=ExceptionGroup)
            self.assertEqual(rows["first"]["provider"],"cancelled")
            self.assertTrue(rows["repeat"]["replayed"])
        self.compare.assert_not_called()

    def test_entry_brackets_observation_and_orders_all_phase_times(self):
        steps = self.provider.jobs[0]["steps"]
        before,after = self.provider.uploads[1],self.provider.uploads[2]
        for row,change in ((steps[0],dict(completed_at="2026-12-18T16:14:16Z")),
                           (steps[1],dict(started_at=None)),
                           (steps[2],dict(completed_at="2026-12-18T16:14:29Z")),
                           (steps[3],dict(started_at="2026-12-18T16:16:49Z",
                                          completed_at="2026-12-18T16:16:50Z")),
                           (steps[5],dict(started_at="2026-12-18T16:16:40Z")),
                           (before,dict(created_at="2026-12-18T16:14:38Z")),
                           (before,dict(created_at="2026-12-18T16:14:23Z")),
                           (after,dict(created_at="2026-12-18T16:16:40Z")),
                           (after,dict(created_at="2026-12-18T16:18:49Z"))):
            with self.subTest(change=change),patch.dict(row,change):
                failed = self.run_pair(failure=ExceptionGroup)
                self.assertEqual(failed["first"]["stage"],"upload identity")
                self.assertTrue(failed["repeat"]["replayed"])
        with patch.dict(before,created_at="2026-12-18T16:14:32Z"), \
                patch.dict(after,created_at="2026-12-18T16:16:50Z"):
            self.run_pair()

    def test_changed_upload_or_diagnostic_mixing_preserves_the_valid_peer(self):
        job = self.provider.jobs[0]
        for obj,change in ((job,dict(name="W4 diagnostic first")),
                           (job["steps"][3],dict(name="Retrieve diagnostic preflight")),
                           (job["steps"][3],dict(number=7)),
                           (self.outputs["first"],dict(diagnostic_id="2")),
                           (self.outputs["first"],dict(entry_id="4")),
                           (self.outputs["first"],dict(entry_preflight="0"*64)),
                           (self.outputs["first"],dict(entry_assignment="0"*64)),
                           (self.provider.uploads[1],dict(created_at="2026-12-18T16:15:00Z")),
                           (self.provider.uploads[2],dict(name="w4-diagnostic-first-1")),
                           (self.provider.data,{2:b"changed"})):
            with self.subTest(change=change),patch.dict(obj,change):
                rows = self.run_pair(failure=ExceptionGroup)
                self.assertFalse(rows["first"]["replayed"])
                self.assertIn("stage",rows["first"])
                self.assertTrue(rows["repeat"]["replayed"])
        self.compare.assert_not_called()
