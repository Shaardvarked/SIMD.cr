"""Separation of W2 diagnostics and coverage tests for actual distance execution."""
from hashlib import sha256
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import w1c, w1c_public as public, validate, w2_results, w2_routes


class Baseline(unittest.TestCase):
    def test_inventory(self):
        schema,keys=w1c.requirements("baseline")
        self.assertEqual(len(keys),7)
        self.assertEqual({k.split("/")[1] for k in keys},{"distances"})
        for k in keys:
            mode=k.split("/")[0]
            affected={name:dict(late=[1],pcs=[2]) for name in w2_routes.KERNELS if
                      mode in ("S1","S2") or ("hamming" in name or "bit_set_counts" in name) and "swar" not in name}
            row=dict(holds={},probe="distances",mode=mode,defects=affected)
            w1c.baseline_row(row,schema)
            affected.pop(next(iter(affected)))
            self.assertRaisesRegex(ValueError,"baseline defects",w1c.baseline_row,row,schema)

    def test_unwind_fields(self):
        row=[22,"instruction",3,None,0,["rip","rsp","r13"]]
        report=dict(bodies={"x":dict(cases=[row],linked={"start":20},identity=True)},defects={"x":{"pcs":[2]}})
        key=int.from_bytes(sha256(b"seal\0x\00022/instruction/3/None").digest()[:8],"little")
        fields=131
        ok=[[key,fields,fields],[key+1,0,0]]
        self.assertEqual(w2_results.failures(report,"seal",ok)[0]["mask"],fields)
        for bad in ([[key,0,0],[key+1,fields,fields]], [[key,fields,3]], [[key,3,3]], [],
                    [[key,fields,fields],[key,fields,fields]], [*ok,[1,4,4]]):
            self.assertRaises(ValueError,w2_results.failures,report,"seal",bad)

    def test_role(self):
        obj=dict(invocation=["out","--native","--baseline"],native=True,status="complete",
                 expected=["S1/distances"],errors={},rows={"S1/distances":dict(mode="S1",probe="distances",
                                                                             holds={},defects={"one":True})})
        validate.inventory(obj,"baseline",obj["expected"],{})
        for role in ("strict","commission"):
            self.assertRaises(ValueError,validate.inventory,obj,role,obj["expected"],{})
        obj["invocation"].append("--ci-default-gate")
        self.assertRaises(ValueError,validate.inventory,obj,"strict",obj["expected"],{})

    def test_load_witnesses(self):
        full=public.KNOWN
        predict=w2_routes.predict
        self.assertEqual(predict(7,3,7,full),0)
        self.assertEqual(w2_routes.NAMES[predict(7,3,8,full)-1],"dot_f32_avx2_fma")
        self.assertEqual(predict(4,6,7,full),0)
        self.assertEqual(w2_routes.NAMES[predict(4,6,8,full)-1],"hamming_bits_avx512")
        self.assertEqual(predict(0,6,63,full),0)
        self.assertEqual(predict(2,6,63,full),0)
        self.assertEqual(predict(5,0,3,public.enabled(full,"vpopcnt")),0)
        for bits,expected in ((full,26),(543,16),(1,0)):
            hits=set()
            for mask in public.MASKS:
                f=public.enabled(bits,mask)
                hits.update(predict(k,tier,n,f) for k,tier,n,special in public.cases(f) if n>=545 and not special)
            self.assertEqual(len(hits-{0}),expected)

    def test_widened_cosine(self):
        text="def self.cosine_parts_f32_avx2(a)\n  asm(\"vmovups ($4, $3, 4), %xmm6\n           vcvtps2pd %xmm6, %ymm6\n"
        self.assertEqual(w2_routes.instrument(text).count("w2_vector_hit"),1)
        self.assertRaisesRegex(ValueError,"narrow load",w2_routes.instrument,text.replace("%ymm6","%ymm5"))
        self.assertEqual(w2_routes.predict(13,3,3,public.KNOWN),0)
        self.assertNotEqual(w2_routes.predict(13,3,4,public.KNOWN),0)
