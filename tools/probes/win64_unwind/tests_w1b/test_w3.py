"""A pilot is diagnostic only. A completed trial requires native hardware pairs."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import w1c, w1b, w3, validate
from w1a_build import write


class PairTests(unittest.TestCase):
    def test_strict_inventory_and_pinned_exception(self):
        manifest,keys=w1c.requirements("strict")
        self.assertEqual(keys,["S1/codegen","S1/adjacent","S1/distances"])
        with patch.dict(w1c.os.environ,W3_SIDE="candidate"):
            self.assertEqual(w1c.requirements("strict")[1],keys)
        with patch.dict(w1c.os.environ,W3_SIDE="baseline"):
            self.assertEqual(w1c.requirements("strict")[1],keys[:-1])
            def git(*args):
                return {"HEAD":"test","HEAD:src":manifest["candidate_tree"],
                        "write-tree":"staged","staged:src":manifest["candidate_tree"]}.get(args[-1],"")
            with patch.dict(w1c.os.environ,GITHUB_SHA="test"), patch.object(w1c,"git",git):
                self.assertRaisesRegex(ValueError,"wrong paired source",w1c.binding,"strict")
        incomplete=dict(manifest,probes={"codegen":[176,215],"adjacent":[14,17]})
        self.assertRaisesRegex(ValueError,"incomplete strict inventory",w1c.probes_for,incomplete,"strict")

    def test_cleanup_only(self):
        identity=dict(name="dot",features="+avx2",observed=["AVX","INTEL8086"],operation_features=["AVX"],register_roles="rax",
                      width=256,feature_challenges=[],cleanup=[6,11])
        body=dict(depth=24,frame={},saves={},identity=identity,linked={"start":1},
                  cases=[[12,"instruction",0,None,0,["rsp"]]])
        clean=dict(body,identity=dict(identity,observed=["AVX","MULTIBYTENOP"],cleanup=[6,7]),
                   cases=[[8,"instruction",0,None,0,[]]])
        graph=dict(plain="a"*64,without_cleanup="d"*64)
        new=dict(graph,plain="b"*64)
        def pair(b,g,edited=True):
            return w3.compare_kernel("dot",body,b,graph,g,edited,mode="S1")
        self.assertEqual(pair(clean,new)["after"],0)
        self.assertEqual(pair(body,graph,False)["after"],1)
        swar=dict(clean,identity=dict(identity,cleanup=[6,7,8]))
        for name in ("hamming_bytes_avx2_swar","hamming_bytes_avx512_swar"):
            w3.compare_kernel(name,clean,swar,graph,new,True,mode="M2")
            self.assertRaises(ValueError,w3.compare_kernel,name,clean,swar,graph,new,True,mode="S2")
            self.assertRaises(ValueError,w3.compare_kernel,name,clean,clean,graph,new,True,mode="M2")
        for b,g,edited in [(body,new,True),(clean,new,False),(clean,graph,True),
                           (dict(clean,depth=32),new,True),(dict(clean,saves={"rdi":2}),new,True),
                           (dict(clean,identity=dict(identity,operation_features=["AVX512F"])),new,True),
                           (clean,dict(new,without_cleanup="e"*64),True),
                           (dict(body,cases=[[13,"instruction",0,None,0,["rsp"]]]),graph,False)]:
            self.assertRaises(ValueError,pair,b,g,edited)

    def test_candidate_cannot_accept_a_control_failure(self):
        obj=dict(native=True,expected=["S1/distances"],status="complete",errors={},
                 rows={"S1/distances":dict(mode="S1",probe="distances",defects={"one":{}},holds={})},
                 invocation=["--candidate","--native"])
        self.assertRaises(ValueError,validate.inventory,obj,"candidate",obj["expected"],{})
        obj["invocation"]=["--pilot","--native"]
        self.assertRaises(ValueError,validate.inventory,obj,"candidate",obj["expected"],{})

    def test_drop_hardware_pair(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            for lane in w3.LANES:
                (root/lane).mkdir()
                row=dict(held=["avx512"],targets={},direct_samples=0)
                data=dict(experiment=w3.TRIAL,pair_id="test/"+lane,complete=False,
                          modes={m:row for m in w1b.MODES})
                write(root/lane/"pair.json",data)
            self.assertRaisesRegex(ValueError,"no complete hardware pair",w3.aggregate,root)
            data["complete"]=True
            write(root/lane/"pair.json",data)
            self.assertRaisesRegex(ValueError,"incomplete hardware",w3.aggregate,root)

    def test_parent_only_exception(self):
        schema=w3.SCHEMA
        self.assertNotEqual(w1c.source_tree(schema,"baseline"),w1c.source_tree(schema,w3.TRIAL))
        row=dict(holds={},probe="distances",mode="S1",defects={
            n:dict(late=[1],pcs=[1]) for n in w1b.expected("distances")
            if n.split("::")[-1].split("<")[0] not in schema["pilot"]})
        w1c.baseline_row(row,schema,"pilot")
        for role in ("baseline","candidate","strict"):
            self.assertRaises(ValueError,w1c.baseline_row,row,schema,role)
