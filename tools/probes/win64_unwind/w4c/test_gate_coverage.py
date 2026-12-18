"""Diagnostic admission, replay and union. Production workflows supply the trusted ledger."""
from copy import deepcopy
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parent))
import controls
import gate_archive as archive
import gate_coverage as coverage
import gate_driver
import gate_policy
from inventory import digest, encode, decode


def case(path="stream", kind="numerical", hosts=2):
    return dict(key=["p-g","G","S1","half_float","op",path,kind,"id"],hosts=hosts,
                expected="a"*64,coordinates={"backend":"Auto"})


def lane(slot, *, job=None, run=9, held=False):
    values = {"static":"s"}
    if not held:
        values["key"] = "v"
    return dict(artifact=slot,archive=slot,allocation=slot,vm=slot,job_id=slot,
                stream=slot,challenge=slot,context=dict(run=run,attempt=1,head="commit"),
                checked=sorted(values),values=values,held_host_cap={"key":["avx512"]} if held else {},
                stack="stack",manifest="pins",summary=dict(experiment="p-g",job=job or slot,pair_id=slot,status="held" if held else "measured"))


class Coverage(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.expected = {"key":case(),"static":case("source","static",1)}
        self.rows = {name:lane(name) for name in ("first","repeat")}

    def aggregate(self, out, receipts, ledger):
        policy = dict(experiment="p-g",checkout={})
        roster = gate_policy.register(policy,dict(run=9,attempt=1))
        if type(ledger["tickets"]) is dict:
            for n in range(len(ledger["tickets"])-2):
                roster = gate_policy.register(policy,dict(run=10+n,attempt=1),prior=roster,supplement="first")
        ledger = dict(ledger,roster=gate_policy.seal(roster))
        with patch.object(gate_policy,"check"), patch.object(archive,"_expected",return_value=self.expected):
            return archive.aggregate(out,receipts,ledger,None,None,None,policy=policy,roster=roster)

    def test_disjoint_pair_coverage(self):
        checked = coverage.compare(self.rows,self.expected,self.rows)
        self.assertEqual(checked["missing"],[])
        self.assertFalse(checked["qualification_credit"])
        for key in ("artifact","archive","allocation","vm","challenge","stream","job_id"):
            rows = deepcopy(self.rows)
            rows["repeat"][key] = rows["first"][key]
            self.assertEqual(coverage.compare(rows,self.expected,rows)["duplicated"],[["repeat",key,"first"]])
        for changes,category in (
                (dict(stack="other"),"conflicting"),(dict(manifest="other"),"conflicting"),
                (dict(checked=["key","key","static"]),"duplicated"),
                (dict(held_host_cap={"key":["avx2"]}),"conflicting"),
                (dict(checked=["other"]),"extra"),
                (dict(values={"key":"other","static":"s"}),"conflicting"),
                (dict(context=dict(run=9,attempt=2,head="commit")),"conflicting")):
            rows = dict(self.rows,repeat=dict(self.rows["repeat"],**changes))
            self.assertTrue(coverage.compare(rows,self.expected,rows)[category])
        self.rows["repeat"] = lane("repeat",held=True)
        hold = coverage.compare(self.rows,self.expected,self.rows)
        self.assertEqual(hold["held_host_cap"],["key"])
        self.assertEqual(hold["missing"],[])
        self.rows["repeat"]["held_host_cap"].clear()
        self.assertEqual(coverage.compare(self.rows,self.expected,self.rows)["missing"],["key"])
        self.rows["repeat"] = lane("repeat",held=True)
        self.rows["supplement-1"] = lane("extra",job="first",run=10)
        self.assertEqual(coverage.compare(self.rows,self.expected,self.rows)["missing"],[])
        del self.rows["supplement-1"]["values"]["static"]
        self.rows["supplement-1"]["checked"].remove("static")
        self.assertEqual(coverage.compare(self.rows,self.expected,self.rows)["missing"],["static"])
        self.rows["supplement-1"] = lane("extra",job="first",run=10)
        self.rows["repeat"] = lane("repeat")
        self.assertTrue(coverage.compare(self.rows,self.expected,self.rows)["conflicting"])

    def test_extract_logical_values(self):
        cases = dict(self.expected,threshold=case("thresholds"),direct=case("direct-sweep"),
                     reject=dict(case("reject","validation"),route="reject"))
        keys = sorted(set(cases)-{"static"})
        job = dict(cases=cases,static=["static"],held_host_cap=[],launches={"batch":dict(cases=keys)})
        obs = {"batch":dict(cases=keys,streams={"direct":"1","threshold/Auto":"2","Auto":"3"})}
        ref = coverage.paired_values(job,obs)
        self.assertEqual(ref.keys(),cases.keys())
        obs["batch"]["streams"]["Auto"]="4"
        changed = coverage.paired_values(job,obs)
        self.assertEqual([k for k in ref if ref[k]!=changed[k]],["key"])
        with self.assertRaisesRegex(ValueError,"missing graded"):
            coverage.paired_values(job,{})
        obs["batch"]["cases"] = keys[1:]
        with self.assertRaisesRegex(ValueError,"ownership"):
            coverage.paired_values(job,obs)

    def test_missing_hardware_remains_visible_under_witness_hold(self):
        row = case("hardware-without-fma","direct_abi",1)
        row["key"][0] = "baseline"
        expected = {"key":row,"static":self.expected["static"]}
        jobs = {name:lane(name,held=True) for name in self.rows}
        for job in jobs.values():
            job["held_host_cap"] = {"key":["without-fma"]}
            job["summary"]["experiment"] = "baseline"
            job["diagnostics"] = dict(values={},intervals={},vdp={},qualification_credit=False)
        def check(capacity):
            result = coverage.compare(jobs,expected,jobs)
            self.assertEqual(result["pending_witness"],[])
            self.assertEqual(result["diagnostic_only"],[] if capacity else ["key"])
            self.assertEqual(result["held_host_cap"],capacity)
            self.assertEqual(result["checked"],1)
            self.assertFalse(result["missing"] or result["conflicting"] or result["qualification_credit"])
        check(["key"])
        jobs["repeat"]["held_host_cap"] = {}
        jobs["repeat"]["diagnostics"]["values"]["key"] = "a"*64
        check([])
        row["hosts"] = 2
        check(["key"])

    def test_diagnostics_are_not_witnesses_or_qualification(self):
        rows = {"number":case("conversion","numerical"),"static":case("object","static"),
                "missing":case("work","witness"),"abi":case("ordinary","direct_abi"),
                "matrix":case("matrix","public","per dispatch interval"),
                "exclusions":case("exclusions","static"),"sink":case("stderr","public")}
        for row in rows.values():
            row["key"][0] = "baseline"
        jobs = {s:lane(s,held=True) for s in self.rows}
        for job in jobs.values():
            job["summary"]["experiment"] = "baseline"
            job["held_host_cap"].clear()
            job["diagnostics"] = dict(values=dict(number="n",abi="a",sink="e"),
                intervals=dict(matrix=dict(route="avx2",records=12,output="ok")),
                statuses=dict(number=["integer","status"]),vdp={},sinks=dict(sink="avx2"),
                qualification_credit=False)

        result = coverage.compare(jobs,rows,jobs)
        self.assertEqual(result["pending_witness"],["missing"])
        self.assertEqual(result["diagnostic_only"],["abi","number","sink"])
        self.assertEqual(result["pending_exclusions"],["exclusions"])
        self.assertEqual(result["unobservable"],["matrix"])
        self.assertEqual(result["checked"],1)
        self.assertFalse(result["conflicting"] or result["qualification_credit"])
        for change in (lambda d:d["values"].pop("number"),lambda d:d["values"].update(abi="bad"),
                       lambda d:d["values"].update(missing="manufactured"),
                       lambda d:d["statuses"].update(number=["integer","bad"]),
                       lambda d:d["intervals"].clear(),lambda d:d.update(qualification_credit=True),
                       lambda d:d["intervals"]["matrix"].update(output="bad")):
            variant = deepcopy(jobs)
            change(variant["repeat"]["diagnostics"])
            self.assertTrue(coverage.compare(variant,rows,variant)["conflicting"])
        other = jobs["repeat"]["diagnostics"]
        other["statuses"]["number"] = ["avx2_f16c","different"]
        other["sinks"]["sink"] = "avx512fp16"
        other["values"]["sink"] = "different"
        self.assertFalse(coverage.compare(jobs,rows,jobs)["conflicting"])
        other["values"]["number"] = "corrupt result"
        self.assertTrue(coverage.compare(jobs,rows,jobs)["conflicting"])

    def test_successful_producer_required(self):
        ticket = dict(experiment="baseline")
        producer = dict(archive="zip",listing="hash",artifact="1",job_id="2",vm="c"*64,conclusion="success",
                        summary=dict(experiment="baseline",admission=digest(encode(ticket))))
        archive._producer(producer,ticket,"zip","hash")
        for changes in (dict(conclusion="failure"),dict(conclusion="cancelled"),dict(vm=""),
                        dict(job_id="0"),dict(summary=dict(producer["summary"],admission="wrong"))):
            with self.assertRaises(ValueError):
                archive._producer(dict(producer,**changes),ticket,"zip","hash")

    def test_failed_cancelled_absent_and_invalid_lanes_all_reported(self):
        slots = ["first","repeat","supplement-1","supplement-2","supplement-3"]
        ledger = dict(schema="w4-admissions-2",experiment="p-g",
                      tickets={k:dict(experiment="p-g",job=k if i<2 else "first") for i,k in enumerate(slots)},
                      producers={k:dict(conclusion=v,archive="zip",listing="listing")
                                 for k,v in zip(slots,["failure","success","cancelled","success"])})
        for k in ("first","repeat","supplement-2","orphan"):
            (self.root/k).mkdir()
            (self.root/k/"job.zip").write_bytes(b"fixture")
        out = self.root/"report"
        with patch.object(archive,"replay",side_effect=[self.rows["repeat"],ValueError("bad ZIP")]) as replay:
            with self.assertRaisesRegex(ValueError,"coverage"):
                self.aggregate(out,self.root,ledger)
            self.assertEqual(replay.call_count,2)
        report = decode((out/"coverage.json").read_bytes())
        self.assertEqual(set(report["lanes"]),{"repeat"})
        self.assertEqual(report["outcomes"]["first"]["conclusion"],"failure")
        self.assertEqual(report["outcomes"]["supplement-1"]["conclusion"],"cancelled")
        self.assertIn("bad ZIP",report["errors"]["supplement-2"])
        self.assertEqual(report["outcomes"]["supplement-3"]["conclusion"],"missing")
        self.assertIn("orphan",report["errors"])
        self.assertEqual(report["missing"],["key","static"])

    def test_malformed_ledger_preserves_diagnostics(self):
        ledger = dict(schema="w4-admissions-2",experiment="p-g",tickets=[{}],producers={})
        out = self.root/"report"
        with self.assertRaisesRegex(ValueError,"coverage"):
            self.aggregate(out,self.root,ledger)
        report = decode((out/"coverage.json").read_bytes())
        self.assertIn("invalid job ledger",report["errors"]["ledger"])
        self.assertEqual(report["missing_jobs"],["first","repeat"])
        self.assertFalse(report["qualification_credit"])

    def test_predeclared_supplement_and_changed_attempt(self):
        slots = ["first","repeat","supplement-1"]
        ledger = dict(schema="w4-admissions-2",experiment="p-g",
                      tickets={k:dict(job="repeat" if k=="repeat" else "first",experiment="p-g") for k in slots},
                      producers={k:dict(conclusion="success",archive="z",listing="l") for k in slots})
        receipts = self.root/"receipts"
        for name in slots:
            (receipts/name).mkdir(parents=True)
            (receipts/name/"job.zip").write_bytes(b"mocked")
        rows = [lane("first"),lane("repeat",held=True),lane("supplement-1",job="first",run=10)]
        def grade(name):
            with patch.object(archive,"replay",side_effect=rows):
                return self.aggregate(self.root/name,receipts,ledger)
        self.assertEqual(grade("valid")["missing"],[])
        rows[1]["context"]["attempt"]=2
        with self.assertRaisesRegex(ValueError,"coverage"):
            grade("mixed")
        report = decode((self.root/"mixed/coverage.json").read_bytes())
        self.assertIn(["repeat","campaign or attempt"],report["conflicting"])

    def test_strict_replay_uses_only_producer_identity(self):
        folder = self.root
        ctx = dict(head="sha",run=42,attempt=3)
        row = dict(context=ctx,job="repeat",profile="p")
        for key in ("frames","direct","guards","layouts"):
            (folder/key).mkdir()
        files = {"assignment.json":encode(row),"fixtures.json":encode({}),"strict.zip":b"x"}
        for key,data in files.items():
            (folder/key).write_bytes(data)
        listing = dict(strict=dict(zip="x",listing="l"),files={k:digest(v) for k,v in files.items()})
        (folder/"files.json").write_bytes(encode(listing))
        with patch.dict(os.environ,GITHUB_RUN_ID="9",GITHUB_RUN_ATTEMPT="8",GITHUB_SHA="other"), \
             patch.object(controls,"python") as python, patch.object(gate_driver.libraries,"strict"), \
             patch.object(controls,"fixtures",return_value={}):
            gate_driver._strict(folder,row,row,{},dict(direct_plan={}))
            env = python.call_args.kwargs["env"]
            self.assertEqual([env["GITHUB_"+k] for k in ("RUN_ID","RUN_ATTEMPT","SHA","JOB")],
                             ["42","3","sha","repeat"])
            self.assertEqual(os.environ["GITHUB_RUN_ID"],"9")
