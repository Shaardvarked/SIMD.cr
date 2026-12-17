"""Exercise the Linux replay metadata boundary using only stand-in GitHub responses."""
import json
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parent))
import gate_jobs as jobs
import inventory as inv


class Jobs(unittest.TestCase):
    def setUp(self):
        self.ctx = dict(repository=inv.REPOSITORY,branch=inv.BRANCH,head="a"*40,
                        event="workflow_dispatch",run=19,attempt=2)
        repo = dict(full_name=inv.REPOSITORY,id=12)
        self.run = dict(id=19,run_attempt=2,event=self.ctx["event"],head_sha=self.ctx["head"],
                        head_branch=inv.BRANCH,path=inv.WORKFLOW,repository=repo,head_repository=repo)
        self.job = dict(id=44,name="W4 h0-p first",labels=["windows-2025"],run_id=19,
                        head_sha=self.ctx["head"],head_branch=inv.BRANCH,runner_id=5,
                        runner_name="hosted",status="completed",conclusion="success")
        self.pages = [dict(total_count=2,jobs=[dict(self.job,id=43,name="setup",runner_id=4)]),
                      dict(total_count=2,jobs=[self.job])]
        self.artifact = dict(id=57,name="w4-h0-p-first-2",digest="sha256:"+"b"*64,expired=False,
                             workflow_run=dict(id=19,repository_id=12,head_repository_id=12,
                                               head_branch=inv.BRANCH,head_sha=self.ctx["head"]))
        self.transport = self.enterContext(patch.object(jobs.subprocess,"run",side_effect=self.response))

    def response(self, cmd, **kw):
        self.assertEqual(cmd[:6],["gh","api","--hostname","github.com","--method","GET"])
        self.assertTrue(kw["check"] and kw["capture_output"] and kw["timeout"]>0)
        prefix = "repos/"+inv.REPOSITORY+"/actions/"
        attempt = f"runs/{self.ctx['run']}/attempts/{self.ctx['attempt']}"
        paths = {prefix+attempt:self.run,prefix+attempt+"/jobs?per_page=100":self.pages,
                 prefix+"artifacts/57":self.artifact}
        self.assertEqual(cmd[6:-1],["--paginate","--slurp"] if cmd[-1].endswith("=100") else [])
        return subprocess.CompletedProcess(cmd,0,stdout=json.dumps(paths[cmd[-1]]).encode())

    def verify(self):
        return jobs.outcome(self.ctx,"first","h0-p",dict(artifact="57",digest="b"*64))

    def test_vm_follows_runner_not_lane_job_or_attempt(self):
        value = self.verify()
        self.assertEqual(value["job_id"],"44")
        self.assertEqual(value["conclusion"],"success")
        self.assertRegex(value["vm"],"^[a-f0-9]{64}$")
        self.ctx.update(run=20,attempt=1)
        self.run.update(id=20,run_attempt=1,path=inv.WORKFLOW+"@"+inv.BRANCH)
        self.job.update(run_id=20,id=45,name="W4 p-g repeat",runner_name="renamed")
        self.artifact["workflow_run"]["id"] = 20
        self.artifact["name"] = "w4-p-g-repeat-1"
        def second():
            return jobs.outcome(self.ctx,"repeat","p-g",dict(artifact="57",digest="sha256:"+"b"*64))["vm"]
        self.assertEqual(value["vm"],second())
        self.job["runner_id"] = 6
        self.assertNotEqual(value["vm"],second())

    def test_absence_is_distinct_from_failed_or_incomplete_lookups(self):
        for result in ("failure","cancelled","skipped","timed_out"):
            self.job.update(conclusion=result,runner_id=None,runner_name=None,labels=[])
            self.assertEqual(jobs.outcome(self.ctx,"first","h0-p",{}), dict(conclusion=result,job_id="44"))
        self.pages.pop()
        with self.assertRaisesRegex(ValueError,"incomplete"):
            self.verify()
        self.pages[0]["total_count"] = 1
        self.assertEqual(self.verify(),dict(conclusion="missing"))
        for failure in (subprocess.CalledProcessError(1,["gh"]), subprocess.TimeoutExpired(["gh"],60)):
            self.transport.side_effect = failure
            with self.assertRaisesRegex(ValueError,"metadata"):
                self.verify()

    def test_ambiguous_producers_or_inconsistent_pages(self):
        other = self.pages[0]["jobs"][0]
        for owner,key,value in ((other,"name",self.job["name"]),(other,"id",self.job["id"]),
                                (other,"runner_id",5),(self.pages[0],"total_count",3)):
            with self.subTest(field=key), patch.dict(owner,{key:value}), self.assertRaises(ValueError):
                self.verify()

    def test_wrong_workflow_attempt_job_and_artifact(self):
        repo = self.run["repository"]
        for owner,changes in (
            (self.ctx,dict(repository="fork",branch="feature",run=True,attempt=0)),
            (self.run,dict(id=20,run_attempt=3,path="other.yml",event="push",head_sha="b"*40,
                           head_branch="main",head_repository=dict(repo,id=13),repository=dict(repo,full_name="other"))),
            (self.job,dict(run_id=21,run_attempt=1,status="queued",head_sha="b"*40,
                           labels=["windows-2025","self-hosted"],head_branch="main",runner_id=True,runner_name=" ")),
            (self.artifact,dict(id=58,name="w4-h0-p-first-1",expired=True,digest="sha256:"+"a"*64,
                                workflow_run=None)),
            (self.artifact["workflow_run"],dict(id=18,repository_id=10,head_repository_id=10,
                                               head_sha="b"*40,head_branch="main"))):
            for k,v in changes.items():
                with self.subTest(k=k,v=v), patch.dict(owner,{k:v}), self.assertRaises(ValueError):
                    self.verify()
        for invalid in (None,0,-1,"5",5.0):
            with self.subTest(value=invalid), patch.dict(self.job,runner_id=invalid), self.assertRaises(ValueError):
                self.verify()
