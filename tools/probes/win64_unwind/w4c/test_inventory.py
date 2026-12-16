"""The discovery records must remain separate from controls and baseline evidence."""
from copy import deepcopy
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

sys.path.insert(0,str(Path(__file__).resolve().parent))
import inventory as inv
import test_cpu
import test_stack


class Transport(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.ctx = dict(repository=inv.REPOSITORY,branch=inv.BRANCH,head="a"*40,source=inv.SOURCE,
                        tree="b"*40,workflow="c"*64,event="push",run=20,attempt=1)
        fixture = test_stack.StackTests()
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        stack = fixture.collect()
        self.outputs = {}
        self.rows = {}
        for i,lane in enumerate(inv.LANES,1):
            caps = list(test_cpu.FULL)
            if lane=="repeat":
                caps[-1] = 6
            self.rows[lane] = dict(inv.header(self.ctx,lane),allocation=str(i)*32,stack=stack,
                                   cpu=inv.cpu.inventory("GenuineIntel",42,caps))
            self.pack(lane)
        result = inv.compare(self.folder,self.outputs,self.ctx)
        self.assertFalse(result["controls_approved"])
        self.assertEqual(result["stack_differences"],[])
        self.assertEqual(result["observations"]["repeat"]["cpu"]["missing_fp16"],test_cpu.MISSING)

    def pack(self, lane, extra=False):
        raw = inv.encode(self.rows[lane])
        path = self.folder/(lane+".zip")
        with ZipFile(path,"w") as z:
            z.writestr(inv.MEMBER,raw)
            if extra:
                z.writestr("extra.json",b"{}")
        self.outputs[lane] = dict(artifact=str(1+inv.LANES.index(lane)),digest=inv.digest(path.read_bytes()),
                                  listing=inv.digest(raw))

    def test_wrong_observation_source(self):
        original = self.rows["first"]
        for fields in [dict(job="repeat"),dict(context=dict(self.ctx,attempt=2)),dict(stage="baseline"),
                       dict(measurement=0),dict(native=True),dict(allocation="2"*32)]:
            self.rows["first"] = dict(original,**fields)
            self.pack("first")
            with self.assertRaises(ValueError):
                inv.compare(self.folder,self.outputs,self.ctx)

    def test_changed_digest_or_allocation(self):
        for key in self.outputs["repeat"]:
            other = deepcopy(self.outputs)
            other["repeat"][key] = self.outputs["first"][key]
            with self.assertRaises(ValueError):
                inv.compare(self.folder,other,self.ctx)
        self.pack("repeat",extra=True)
        with self.assertRaisesRegex(ValueError,"members"):
            inv.compare(self.folder,self.outputs,self.ctx)

    def test_false_feature_or_drift(self):
        self.rows["first"]["stack"]["llvm"] = "23.1.2"
        self.pack("first")
        self.assertEqual(inv.compare(self.folder,self.outputs,self.ctx)["stack_differences"],["llvm"])
        self.rows["repeat"]["cpu"]["missing_fp16"].clear()
        self.pack("repeat")
        with self.assertRaisesRegex(ValueError,"CPUID"):
            inv.compare(self.folder,self.outputs,self.ctx)

    def test_selector(self):
        row = dict(GITHUB_ACTIONS="true",GITHUB_REPOSITORY=inv.REPOSITORY,GITHUB_SHA="a"*40,
                   GITHUB_EVENT_NAME="push",GITHUB_RUN_ID="20",GITHUB_RUN_ATTEMPT="1",
                   GITHUB_WORKFLOW_SHA="a"*40,GITHUB_REF="refs/heads/"+inv.BRANCH)
        row["GITHUB_WORKFLOW_REF"]=inv.REPOSITORY+"/"+inv.WORKFLOW+"@"+row["GITHUB_REF"]
        with patch.dict(inv.os.environ,row,clear=True), patch.object(inv,"context",return_value=self.ctx):
            self.assertEqual(inv.actions_context(),self.ctx)
            for key in ("GITHUB_REF","GITHUB_REPOSITORY","GITHUB_WORKFLOW_REF","GITHUB_WORKFLOW_SHA"):
                with patch.dict(inv.os.environ,{key:"wrong"}),self.assertRaisesRegex(ValueError,"workflow"):
                    inv.actions_context()
