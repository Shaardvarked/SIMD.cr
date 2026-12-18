"""Test the distinction between a raw bit, an eligible route and observed work."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parent))
import baseline_abi
import baseline_capabilities as cap
import baseline_inputs as inputs
import baseline_plan
import cpu
import gate_coverage
import public_observer as observer
import public_process
from test_cpu import FULL


class Capabilities(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.table = public_process._frozen(inputs.PATH)[1]
        cls.scopes = baseline_plan.manifest(inputs.PATH)

    def test_sse41_raw_floor_and_fma_reduction(self):
        raw = FULL.copy()
        raw[1] &= ~(1<<9)
        host = cpu.inventory("GenuineIntel",1,raw)
        word, live = observer.features(host)
        self.assertTrue(word & observer.bits("SSE41"))
        self.assertEqual(observer.select(self.table,"FP16.add","SSE41",16,live),"reject")
        cap.validate(self.scopes,self.table,host)
        contracts = cap.entry_contracts(self.table)
        for name in ("fp16_dot_f32_avx512","fp16_l2_squared_f32_avx512","bf16_l2_squared_f32_avx512"):
            row = next(v for v in self.scopes["S1"].values()
                       if v["key"][4]==name and v["key"][6]=="numerical")
            self.assertIn("fma",cap.contract(row,contracts)["entry"])
            with self.assertRaisesRegex(ValueError,"entry prerequisites"):
                cap.contract(dict(row,needs=[s for s in row["needs"] if s!="fma"]),contracts)

    def test_equivalent_direct_descriptors_do_not_delete_obligations(self):
        pairs = {}
        for mode,scope in self.scopes.items():
            data = baseline_abi.inputs(inputs.PATH,mode)
            pairs.update(cap._counterparts(scope,data))
        self.assertEqual(len(pairs),56)
        self.assertEqual(sum(len(s) for s in self.scopes.values()),14416)
        self.assertTrue(pairs.keys().isdisjoint(pairs.values()))
        uid = next(key for key in pairs if key in scope)
        row = scope[uid]
        wrong = dict(scope)
        wrong[uid] = dict(row,count=row["count"]+1)
        with self.assertRaisesRegex(ValueError,"short-tail"):
            list(cap._counterparts(wrong,data))

    def test_simulated_extension_does_not_own_a_real_interval(self):
        raw = FULL.copy()
        raw[5] = 0
        amd = cpu.inventory("AuthenticAMD",1,raw)
        raw = raw.copy()
        raw[6] = 0
        intel = cpu.inventory("GenuineIntel",1,raw)
        groups = cap._intervals(self.table,{"first":intel,"repeat":amd})
        self.assertEqual(len(groups),32)
        self.assertEqual(sum(14 for g in groups.values() if "avx512fp16" in g["deficits"]),140)
        self.assertTrue(all(not owners for g in groups.values() for *_,route,_,owners in g["intervals"]
                            if route=="avx512fp16"))
        self.assertGreater(groups[None,False]["deficits"]["avx2_fma"],0)
        extra = cap._intervals(self.table,{"first":intel,"repeat":amd,
                             "supplement-2":intel,"supplement-1":intel})
        owners = cap.contributors({"groups":extra},gate_coverage.order)
        self.assertIn("supplement-1",owners)
        self.assertNotIn("supplement-2",owners)
        self.assertNotIn("avx2_fma",extra[None,False]["deficits"])
