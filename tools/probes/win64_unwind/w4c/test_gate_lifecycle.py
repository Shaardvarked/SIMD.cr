"""Process-boundary tests for the diagnostic CLI. No native execution or network."""
from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
import os
from pathlib import Path
import sys
from unittest.mock import patch
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
sys.path.insert(0,str(HERE.parent))
import w4_pair as cli
import gate_archive as archive
import gate_driver as driver
import gate_jobs
import gate_policy
import inventory as inv
from inventory import digest, encode, decode
from test_gate_policy import Campaign


class Lifecycle(Campaign):
    def setUp(self):
        super().setUp()
        self.receipts = self.root/"receipts"
        self.receipts.mkdir()
        self.outputs = {}
        self.env = self.enterContext(patch.dict(os.environ,GITHUB_JOB="first",GITHUB_OUTPUT=str(self.root/"output")))
        # Substitute only the platform-specific build/observation and API inputs.
        self.enterContext(patch.object(inv,"actions_context",return_value=self.ctx))
        self.enterContext(patch.object(driver.public_process,"verify_host"))
        self.enterContext(patch.object(driver.controls,"collect",side_effect=self.controls))
        self.enterContext(patch.object(driver,"_strict",return_value={}))
        self.enterContext(patch.object(driver.layout,"verify",return_value={"libraries":{}}))
        self.enterContext(patch.object(driver,"_baseline",side_effect=self.baseline))
        self.enterContext(patch.object(archive.correspondence,"verify",return_value={"complete":False}))
        self.enterContext(patch.object(archive.baseline_capabilities,"reconcile",return_value={"groups":{}}))
        self.enterContext(patch.object(archive.baseline_results,"write",return_value={}))
        self.enterContext(patch.object(driver.baseline,"manifest",side_effect=self.scopes))
        self.enterContext(patch.object(driver.pairs,"plan",side_effect=self.plan))
        self.enterContext(patch.object(driver.pairs,"collect",side_effect=self.pair))
        self.enterContext(patch.object(driver.pairs,"replay",side_effect=self.pair))
        self.enterContext(patch.object(gate_jobs,"outcome",side_effect=self.outcome))
        self.base_args = ["--gate-b",self.root,"--h1",self.root,"--gate-a",self.root]
        self.auth = ["--policy",self.root/"policy","--roster",self.root/"roster"]

    def cli(self,*args):
        with patch.object(sys,"argv",["w4_pair.py",*map(str,args)]), redirect_stdout(StringIO()):
            return cli.main()

    def external(self,name,value):
        data = encode(value)
        path = self.root/name
        path.write_bytes(data)
        self.env["W4_"+name.upper()+"_SHA256"] = digest(data)
        return path

    def start(self,experiment):
        self.prepare(experiment)
        self.external("policy",self.policy)
        self.external("roster",self.roster)
        self.experiment = experiment
        self.expected = self.scopes(None)["S1"]
        self.enterContext(patch.object(archive,"_expected",return_value=self.expected))

    def scopes(self,gate_b):
        def row(path,kind,hosts):
            return dict(key=[self.experiment,"G","S1","probe","op",path,kind,"group"],expected="f"*64,
                        mask=None,needs=[],hardware=[],without=[],count=1,hosts=hosts)
        rows = {"id":row("object","static",1)}
        if self.experiment=="baseline":
            rows.update(interval=row("matrix","public","per dispatch interval"),
                        path=row("direct","witness",1))
        else:
            rows.update(direct=row("direct-sweep","numerical",2))
        return {"S1":rows}

    def controls(self,folder,inventory,*,runtime,strict_dir):
        self.assertIn("w4_assignment=",Path(self.env["GITHUB_OUTPUT"]).read_text())
        self.assertIn("w4_admission=",Path(self.env["GITHUB_OUTPUT"]).read_text())
        rec = decode((inventory/inv.MEMBER).read_bytes())
        folder.mkdir()
        (folder/"direct").mkdir()
        (folder/"direct/plan.json").write_bytes(b"plan")
        with open(self.env["GITHUB_OUTPUT"], "a", encoding="utf-8") as out:
            print("direct_plan="+digest(b"plan"),file=out)
        (folder/"files.json").write_bytes(b"{}")
        (folder/"assignment.json").write_bytes(encode(dict(manifest=self.policy["manifest"])))
        value = rec["allocation"]*2
        fixtures = dict(direct=dict(mask=0xffff,challenge=value,process=dict(result=value)))
        (folder/"fixtures.json").write_bytes(encode(fixtures))
        return {}

    def baseline(self,root,*args,host_mask,diagnostics=None):
        self.assertEqual(host_mask,0xffff)
        if diagnostics is not None:
            diagnostics.initial["S1"]={"plain":"x","trace":"y"}
            diagnostics.intervals["interval"]=dict(route="s",records=1,output="x")
        for name in ("sealed","observations","public","values"):
            (root/name).mkdir(exist_ok=True)
            (root/name/"fixture").write_bytes(b"synthetic")
        (root/"preflight.json").write_bytes(encode(dict(images=dict(modes={"S1":{}}))))
        lane = decode((root/"assignment.json").read_bytes())["job"]
        seals = {key:digest(encode([key,lane])) for key in ("preflight","launches")}
        if self.env["GITHUB_JOB"] != "aggregate":
            with open(self.env["GITHUB_OUTPUT"],"a",encoding="utf-8") as stream:
                for key,value in seals.items():
                    print("baseline_"+key+"="+value,file=stream)
        return dict(**seals,held=["independent witnesses"])

    def plan(self,gate_b,record,experiment):
        return dict(stack="stack",context=self.ctx,allocation=record["allocation"],cases=self.expected,
                    static=["id"],launches={"child":dict(cases=["direct"])},held_host_cap=[])

    def pair(self,folder,*args,**kwargs):
        result = dict(observations={"child":dict(cases=["direct"],streams={"direct":"a"*64})})
        if folder.exists():
            self.assertEqual(decode((folder/"results.json").read_bytes()),result)
        else:
            folder.mkdir()
            (folder/"results.json").write_bytes(encode(result))
        return result

    def outcome(self,ctx,lane,experiment,raw):
        self.assertEqual((ctx,experiment),(self.ctx,self.experiment))
        return dict(conclusion="success",vm=digest(lane.encode()),job_id=str(inv.LANES.index(lane)+4))

    def collect(self,lane):
        self.env["GITHUB_JOB"] = lane
        out = self.root/lane
        file = self.root/"inventory"
        file.write_bytes(encode(self.inventory(lane)))
        inputs = ["--lane",lane,"--inventory",file,"--gate-b",self.root,*self.auth]
        if self.experiment=="baseline":
            args = ["baseline",out,"--h1",self.root,"--staged",self.root]
        else:
            args = ["pair",out,"--gate-a",self.root,"--experiment",self.experiment]
        output = Path(self.env["GITHUB_OUTPUT"])
        output.write_bytes(b"")
        with patch.object(sys,"platform","win32"):
            code = self.cli(*args,*inputs)
        folder = self.receipts/lane
        folder.mkdir()
        payload = folder/"job.zip"
        with ZipFile(payload,"x") as z:
            for item in out.rglob("*"):
                if item.is_file():
                    z.write(item,item.relative_to(out).as_posix())
        values = dict(line.split("=",1) for line in output.read_text().splitlines())
        values["w4_status"] = {0:"measured",3:"held"}[code]
        values.update(artifact=str(inv.LANES.index(lane)+1),digest=digest(payload.read_bytes()))
        self.outputs[lane] = values
        return code

    def ledger(self):
        self.env.update(GITHUB_JOB="aggregate",GITHUB_RUN_ATTEMPT="9")
        file = self.external("outputs",self.outputs)
        self.assertEqual(self.cli("ledger",self.root/"ledger",*self.auth,"--outputs",file),0)
        value = decode((self.root/"ledger").read_bytes())
        self.base_args += [*self.auth,"--admissions",self.external("admissions",value)]
        return value

    def full(self,experiment,code):
        self.start(experiment)
        for lane in inv.LANES:
            self.assertEqual(self.collect(lane),code)
        ledger = self.ledger()
        for lane in inv.LANES:
            proof = ledger["producers"][lane]
            self.assertEqual(proof["conclusion"],"success")
            self.assertFalse(proof["summary"]["qualification_credit"])
            self.assertEqual(self.cli("replay",self.root/("review-"+lane),*self.base_args,"--slot",lane,
                                      "--archive",self.receipts/lane/"job.zip","--digest",proof["archive"],
                                      "--listing",proof["listing"]),code)
        result = self.root/"aggregate"
        self.assertEqual(self.cli("aggregate",result,*self.base_args,"--receipts",self.receipts),code)
        report = decode((result/"coverage.json").read_bytes())
        self.assertEqual(report["missing"],[])
        self.assertFalse(report["complete"] or report["qualification_credit"])
        return report

    def test_baseline_hold_survives_successful_jobs(self):
        report = self.full("baseline",3)
        self.assertEqual(report["unobservable"],["interval"])
        self.assertEqual(report["pending_witness"],["path"])
        self.assertEqual(report["status"],"held")

    def test_measured_pair_and_wrong_inventory(self):
        self.assertEqual(self.full("h0-p",0)["status"],"measured")
        outputs = deepcopy(self.outputs)
        outputs["first"]["direct_plan"] = "e"*64
        ledger = archive.admissions(self.policy,self.roster,outputs)
        self.assertEqual(ledger["producers"]["first"]["conclusion"],"invalid")
        outputs = deepcopy(self.outputs)
        outputs["first"]["w4_inventory"] = outputs["repeat"]["w4_inventory"]
        ledger = archive.admissions(self.policy,self.roster,outputs)
        self.assertEqual(ledger["producers"]["first"]["conclusion"],"invalid")
        self.assertEqual(ledger["producers"]["repeat"]["conclusion"],"success")

    def test_baseline_prelaunch_seals_are_independent_job_outputs(self):
        self.start("baseline")
        for lane in inv.LANES:
            self.assertEqual(self.collect(lane),3)
        for key in ("baseline_preflight","baseline_launches"):
            for replacement in (None, "a"*64, self.outputs["repeat"][key]):
                changed = deepcopy(self.outputs)
                if replacement is None:
                    del changed["first"][key]
                else:
                    changed["first"][key] = replacement
                ledger = archive.admissions(self.policy,self.roster,changed)
                self.assertEqual(ledger["producers"]["first"]["conclusion"],"invalid")
                self.assertEqual(ledger["producers"]["repeat"]["conclusion"],"success")

    def test_swapped_status_fails_replay_and_preserves_other_lane(self):
        self.start("baseline")
        for lane in inv.LANES:
            self.collect(lane)
        raw = self.outputs["first"]
        summary = decode((raw["w4_summary"]+"\n").encode())
        raw["w4_summary"] = encode(dict(summary,status="measured",holds=[])).decode().strip()
        raw["w4_status"] = "measured"
        self.ledger()
        out = self.root/"bad"
        with self.assertRaisesRegex(ValueError,"coverage"):
            self.cli("aggregate",out,*self.base_args,"--receipts",self.receipts)
        report = decode((out/"coverage.json").read_bytes())
        self.assertEqual(report["status"],"failed")
        self.assertEqual(set(report["lanes"]),{"repeat"})
        self.assertIn("first",report["errors"])

    def test_altered_ticket_with_regenerated_outer_hashes_fails(self):
        self.start("h0-p")
        for lane in inv.LANES:
            self.collect(lane)
        ledger = self.ledger()
        ticket = ledger["tickets"]["first"]
        ticket["pair_id"] = "b"*64
        summary = ledger["producers"]["first"]["summary"]
        summary.update(admission=gate_policy.seal(ticket),pair_id=ticket["pair_id"])
        self.external("admissions",ledger)
        out = self.root/"stale"
        with self.assertRaisesRegex(ValueError,"coverage"):
            self.cli("aggregate",out,*self.base_args,"--receipts",self.receipts)
        report = decode((out/"coverage.json").read_bytes())
        self.assertIn("wrong pre-observation binding",report["errors"]["first"])
        self.assertEqual(set(report["lanes"]),{"repeat"})

    def test_external_pin_and_producer_fault(self):
        self.start("baseline")
        with patch.dict(os.environ,W4_POLICY_SHA256="0"*64), self.assertRaisesRegex(ValueError,"W4_POLICY"):
            self.collect("first")
        with patch.object(driver.controls,"collect",side_effect=RuntimeError("original failure")), \
                self.assertRaisesRegex(RuntimeError,"original failure"):
            self.collect("first")
        self.assertFalse((self.root/"first/files.json").exists())
