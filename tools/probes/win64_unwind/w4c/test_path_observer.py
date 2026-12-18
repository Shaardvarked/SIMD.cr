"""Small dispatch twins, independent of the private Gate B catalog."""
from collections import Counter
from pathlib import Path
import struct
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parent))
from inventory import digest
import path_observer as obs
import path_plan as work
from public_observer import bits


def kernel(width,entry,**extra):
    return dict(dict(entry=entry,width=width,one=entry+1,residual=entry+2,
                     threshold=None,delegates={},**{"return":entry+3}),**extra)


class Paths(unittest.TestCase):
    def test_different_addresses_in_wide_generated_and_tail_regions(self):
        for op in ("FP16.from_f32","FP16.to_f32"):
            source, want = obs._sample(op,527)
            for raw in (source,want):
                size = len(raw)//527
                self.assertNotEqual(raw[:8*size],raw[512*size:520*size])
                self.assertNotEqual(raw[:7*size],raw[520*size:])
                self.assertEqual(len(set(struct.iter_unpack(f"<{size}s",raw[512*size:]))),15)

    def setUp(self):
        self.active = bits("SSE2 AVX2 F16C FMA AVX512 AVX512FP16")
        self.routes = {"routes":{
            "FP16.from_f32":[["avx512",4,16,bits("AVX512")]],
            "FP16.add":[["avx512fp16",4,32,bits("AVX512 AVX512FP16")]],
            "FP16.div":[["avx512fp16",4,32,bits("AVX512 AVX512FP16")]],
            "FP16.dot_f32":[["avx2_f16c_fma",3,8,bits("AVX2 F16C FMA")],
                            ["avx2_f16c",3,8,bits("AVX2 F16C")]]}}
        self.bound = dict(sites={i:dict(phase="delegate-tails") for i in range(1,120)},
                          kernels={
            "fp16_from_f32_avx512":kernel(16,1,generated=(8,5),delegates={"fp16_from_f32_avx2_f16c":6}),
            "fp16_from_f32_avx2_f16c":kernel(8,10),
            "fp16_dot_f32_avx2_f16c_fma":kernel(8,20,four=24,threshold=64),
            "fp16_dot_f32_avx2_f16c":kernel(8,30,four=34,threshold=512),
            "fp16_div_avx512fp16":kernel(32,40,fast=46,slow=47),
            "fp16_add_avx512fp16":kernel(32,50,delegates={"fp16_add_avx2_f16c":55}),
            "fp16_add_avx2_f16c":kernel(8,60,delegates={"fp16_add_f16c_128":65}),
            "fp16_add_f16c_128":kernel(4,70)})

    def order(self,op,n,mask="",data=None):
        if data is None:
            data = obs._sample(op,n)[0]
        return work.predict(self.bound,self.routes,self.active & ~bits(mask),
                            op,"AVX512",n,data)[1]

    def test_generated_path_and_delegate(self):
        self.assertEqual(self.order("FP16.from_f32",527,"F16C"),[1]+[2]*32+[5]+[3]*7+[4])
        self.assertEqual(self.order("FP16.from_f32",33,"F16C"),[1,2,2,3,4])
        self.assertEqual(self.order("FP16.from_f32",9,"F16C"),[1,5,3,4])
        self.assertEqual(self.order("FP16.from_f32",25),[1,2,6,10,11,12,13])
        self.bound["sites"][6]["phase"]="delegate-calls"
        self.assertEqual(self.order("FP16.from_f32",25),[1,2,6,10,11,12,13,4])

    def test_dot_discriminator(self):
        self.assertEqual(self.order("FP16.dot_f32",64),[20,24,24,23])
        self.assertEqual(self.order("FP16.dot_f32",64,"FMA"),[30]+[31]*8+[33])
        self.assertEqual(self.order("FP16.dot_f32",63),[20]+[21]*7+[22]*7+[23])

    def test_independent_division_blocks(self):
        data = bytearray(obs._sample("FP16.div",64)[0])
        self.assertEqual(self.order("FP16.div",64,data=data),[40,41,46,41,46,43])
        data[62:64] = b"\0\x80"
        self.assertEqual(self.order("FP16.div",64,data=data),[40,41,47,41,46,43])
        data[254:256] = b"\0\0"
        self.assertEqual(self.order("FP16.div",64,data=data),[40,41,47,41,47,43])
        with self.assertRaisesRegex(ValueError,"ineligible"):
            self.order("FP16.div",64,"AVX512FP16")

    def test_chain_and_order(self):
        chain = [50,51,55,60,61,65,70,71,73]
        self.assertEqual(self.order("FP16.add",44),chain)
        def read(actual):
            work.check_events(actual,{str(k):v for k,v in Counter(actual).items()},chain)
        read(chain)
        for bad in (chain[1:],chain[:-1],chain[1::-1]+chain[2:],chain[:7]+chain[8:],
                    [1]*4097,[],[True]):
            with self.assertRaises(ValueError):
                read(bad)

    def test_child_wire_and_identity(self):
        data,want = obs._sample("FP16.from_f32",9)
        t = obs.Trial("trial","FP16.from_f32","AVX512","f16c",True,self.active,
                      self.active & ~bits("F16C"),9,data,want,"avx512",(1,5,3,4))
        children,responses = {},{}
        for i,role in enumerate(("plain","marked")):
            child = dict(image=str(i)*64,launch=str(i+2)*64,pid=7,created=i+1,
                         status=0,stderr=b"",request=digest(t.request()))
            buf = obs._header(t,child,4*i)+b"\n"+data+want
            if i:
                buf += struct.pack("<4I",1,5,3,4)
            responses[role] = buf
            children[role] = dict(child,stdout=digest(buf))
        self.assertFalse(obs.grade(t,children,responses)["qualification_credit"])
        # Decision 109: a valid payload and matching stdout hash cannot make a
        # child-supplied zero or stale creation time match the supervisor.
        for role in ("plain","marked"):
            for wrong in (0,1337):
                response = responses[role].split(b"\t",4)
                response[3] = str(wrong).encode()
                bad = b"\t".join(response)
                refreshed = dict(children[role],stdout=digest(bad))
                with self.subTest(role=role,created=wrong), self.assertRaisesRegex(ValueError,"path header"):
                    obs.grade(t,{**children, role:refreshed},{**responses, role:bad})
        for swap in [dict(created=1),dict(image="0"*64),dict(launch="2"*64),dict(status=1)]:
            with self.assertRaises(ValueError):
                obs.grade(t,dict(children,marked=dict(children["marked"],**swap)),responses)
        buf=responses["marked"]
        for bad in (buf[:-16]+struct.pack("<4I",1,3,5,4),buf.replace(b"f16c",b"avx2"),
                    buf[:-4],buf.replace(data,bytes(len(data))),buf.replace(want,bytes(len(want)))):
            with self.assertRaises(ValueError):
                obs.grade(t,dict(children,marked=dict(children["marked"],stdout=digest(bad))),
                          dict(responses,marked=bad))
