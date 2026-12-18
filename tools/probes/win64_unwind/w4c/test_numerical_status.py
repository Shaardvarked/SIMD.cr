"""Paired W4N3 controls on real Gate B vectors. No binary execution."""
import gzip
from pathlib import Path
from struct import pack
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import baseline_inputs
import baseline_observe
import cpu
from inventory import digest, encode
import numerical_flags as flags
import numerical_plan
import numerical_samples as wire
import numerical_status as status
import numerical_status_process as process
from test_observer_builds import image


class Expectations(unittest.TestCase):
    def test_arithmetic_width_and_tail_status(self):
        row = dict(kind="arithmetic",op="FP16.div",fixture="fp16-div")
        def status_of(route, a, b):
            query = bytes(10) + pack(f"<{2*len(a)}H",*a,*b)
            return flags.expected(row,route,0,query)
        one = 0x3c00
        self.assertEqual(status_of("scalar",[one],[0]),4)
        self.assertEqual(status_of("scalar",[0],[0]),1)
        self.assertEqual(status_of("avx2_f16c",[one]*8,[1]*8),40)
        self.assertEqual(status_of("avx2_f16c",[one]*9,[one]*8+[1]),0)
        self.assertIsNone(status_of("avx512fp16",[one]*32,[one]*32))

    def test_order_and_unmodelled_fold(self):
        data = pack("<32H",0x6800,0x3000,*([0]*6),0xe800,*([0]*7),
                    0x6800,0x3c00,*([0]*6),0x6800,*([0]*7))
        self.assertEqual(flags.finite_fold("FP16.dot_f32","scalar",data),32)
        self.assertEqual(flags.finite_fold("FP16.dot_f32","avx2_f16c",data),0)
        self.assertIsNone(flags.finite_fold("BF16.dot_f32","avx512bf16",data))

    def test_dot_status_vector_and_scalar_subnormal(self):
        for route in ("scalar","sse2","avx2","avx2_fma","avx512bf16"):
            for lane in (0,32):
                row = dict(kind="reduction",op="BF16.dot_f32",fixture=f"subnormal-{lane}")
                self.assertEqual(flags.expected(row,route,0,b""),
                                 0 if lane == 0 and route == "avx512bf16" else 2)

    def test_lane_and_delegated_conversion(self):
        for x, expected in ((0,0),(1,50),(0x33800000,0),(0x33000000,48),(0x3f801000,32),
                            (0x477fe000,0),(0x477ff000,40),(0x7f800000,0),(0x7f800001,1),
                            (0x7fc00000,0)):
            self.assertEqual(flags.narrow(x),expected)
            self.assertEqual(flags.narrow(x | 0x80000000),expected)
        for lane,enabled,disabled in ((0,1,1),(16,1,0),(24,0,0)):
            data = bytes(4*lane)+pack("<I",0x7f800001)+bytes(4*(24-lane))
            for word,expected in ((flags.F16C_AVX2,enabled),(0,disabled)):
                self.assertEqual(flags.conversion("FP16.from_f32","avx512",word,data),expected)
            self.assertEqual(flags.conversion("BF16.from_f32","avx512bf16",0,data), int(lane == 16))

    def test_signaling_widen_and_integer_quiet(self):
        for word,flag in ((0xfc01,1),(0xfe01,0)):
            signal = pack("<H",word)+bytes(30)
            self.assertEqual(flags.conversion("FP16.to_f32","avx512",0,signal),flag)
            self.assertEqual(flags.conversion("FP16.to_f32","scalar",0,signal),0)
        row = dict(kind="reduction",fixture="fp16-dot_f32-signaling-nan",op="FP16.dot_f32")
        self.assertEqual(flags.expected(row,"avx512",0,b""),1)
        self.assertEqual(flags.expected(row,"scalar",0,b""),0)


class Status(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.host = cpu.inventory("GenuineIntel",1,[7,0x38081200,1,0xc0030020,0,0x800000,32,0xe6])
        cls.catalog = numerical_plan.load(baseline_inputs.PATH)
        cls.hash = digest(image("status"))
        cls.plan = status.plan(cls.catalog,cls.host,"S1",cls.hash)

    def synthetic(self,batch,launch,pid=27):
        group = self.plan["batches"][batch]
        data = bytearray(b"W4N3"+wire._header(self.plan,batch,launch,pid,700)[4:])
        for query,route,sticky,want in status._rows(self.catalog,group["active"]):
            data += query
            data += wire.STATUS.pack(route if group["trace"] else 255,wire.CLEAN,wire.CLEAN|sticky)
            data += want
        info = dict(token=wire.token(self.plan,batch,launch),pid=pid,created=700,
                    output=digest(data),error=digest(b""),status=0)
        return data,info

    def test_pretrace_observer_and_lengths(self):
        src = status.source()[status.SOURCE]
        self.assertLess(src.index(b"stmxcsr"),src.index(b"previous_def"))
        self.assertIn(b"CPU.w4_end(outer)",src)
        self.assertNotIn(b"capture_dispatch",src)
        group = self.plan["batches"]["f16c/0"]
        found = set()
        for op,tier,n,data,want in status._vectors(self.catalog,group["active"]):
            if op=="FP16.from_f32" and tier=="AVX512" and data[:4]==pack("<f",1):
                if n%16>=8:
                    j = n-n%16
                    self.assertEqual(len({data[4*k:4*k+4] for k in range(j,j+8)}),8)
                found.add(n)
        self.assertEqual(found,{8,9,16,17,24,25,31,33,527})

    def test_flags_and_identity(self):
        launch = "a"*64
        for trace in (0,1):
            name = "f16c/"+str(trace)
            data,info = self.synthetic(name,launch)
            self.assertTrue(status.grade(self.catalog,self.plan,name,launch,info,data))
            off = data.index(b"\n")+1
            query = next(status._rows(self.catalog,self.plan["batches"][name]["active"]))[0]
            wire_at = off+len(query)
            for i in (3,off,off+10,wire_at,wire_at+1,wire_at+5,wire_at+9):
                changed = data.copy()
                changed[i] ^= 0x3f if i==wire_at+5 else 1
                with self.assertRaises(ValueError):
                    status.grade(self.catalog,self.plan,name,launch,dict(info,output=digest(changed)),changed)

    def test_nonfinite_wrong_class_rejected_and_nan_payload_retained(self):
        launch = "9"*64
        name = "unset/0"
        data,info = self.synthetic(name,launch)
        def read():
            return status.grade(self.catalog,self.plan,name,launch,dict(info,output=digest(data)),data)
        observed = read()
        self.assertEqual(data[-4:],pack("<I",0x7fc00000))
        data[-4:] = pack("<I",0x7fc00001)
        self.assertNotEqual(observed,read())
        data[-4:] = pack("<I",0x7f800000)
        with self.assertRaisesRegex(ValueError,"quiet NaN"):
            read()

    def test_nonfinite_reductions_cover_vector_and_tail(self):
        active = self.plan["batches"]["unset/0"]["active"]
        reductions = [(query,flags) for query,_,flags,_ in status._rows(self.catalog,active)
                      if query[4]%9 in (2,3)]
        self.assertEqual(len(reductions),27)
        for index in (0,15,16):
            self.assertEqual(sum(flags==1 and query[10+2*index:12+2*index] in
                                 (pack("<H",0x7c01),pack("<H",0x7f81))
                                 for query,flags in reductions),3)

    def test_collection_replay_and_commitment(self):
        base = Path(self.enterContext(TemporaryDirectory()))
        prepared = base/"prepared"
        (prepared/"S1").mkdir(parents=True)
        (prepared/"S1"/process.public.EXE).write_bytes(image("status"))
        approved = digest(encode({"S1":self.hash}))
        archive = base/"result"
        commitments = []

        def publish(seal):
            self.assertFalse((archive/"S1").exists())
            commitments.append(seal)
            return seal

        def launch(exe,folder,spec,token,packet,args,var,timeout):
            mask = spec["mask"] or "unset"
            name = mask+"/"+str(int(spec["trace"]))
            self.assertEqual(spec["key"], name)
            self.assertEqual(packet,status.request(self.catalog,self.plan,name))
            self.assertNotIn(b"W4N2",packet[:4])
            data,info = self.synthetic(name,commitments[0],list(self.plan["batches"]).index(name)+1)
            self.assertEqual(token,info["token"])
            folder.mkdir()
            (folder/"process.json").write_bytes(encode(info))
            (folder/"stream.gz").write_bytes(gzip.compress(data))

        self.enterContext(patch.object(process.public,"MODES",{"S1":()}))
        self.enterContext(patch.object(process.public,"plan",return_value=dict(
            modes={"S1":dict(flags=[])},runtime={})))
        self.enterContext(patch.object(process.public,"verify_host"))
        self.enterContext(patch.object(baseline_observe,"launch",launch))
        args = archive,baseline_inputs.PATH,dict(cpu=self.host),approved
        summary = process.run(*args,prepared=prepared,publish=publish)
        self.assertFalse(summary["qualification_credit"])
        self.assertEqual(process.run(*args,commitment=commitments[0]),summary)
        with self.assertRaisesRegex(ValueError,"commitment"):
            process.run(*args,commitment="0"*64)
        with self.assertRaisesRegex(ValueError,"approval"):
            process.run(*args[:3],"0"*64,commitment=commitments[0])


if __name__ == "__main__":
    unittest.main()
