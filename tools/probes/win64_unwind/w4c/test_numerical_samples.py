"""Typed response controls, including wrong native destinations and held hardware."""
from io import BytesIO
from pathlib import Path
from struct import pack
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from inventory import digest, encode
import numerical_plan as planner
import numerical_samples as samples
from numerical_vectors import _conversion, _division


def fixture(enabled=True):
    flags = 0x800008
    root = "probe_fp16_add"
    trace = "*SIMD::FP16::add_traced<Pointer(UInt16)>"
    target = "*SIMD::HalfFloatDetail::fp16_add_avx2_f16c<Pointer(UInt16)>"
    refs = {root:("a",[(0,"tail",trace),(5,"tail",target)]),
            trace:("b",[(0,"call",target)]), target:("c",[])}
    objects = {root:dict(key="a",linked=dict(start=0x100),code=[[0x100,"e9fb000000"],[0x105,"e9f6010000"]]),
               trace:dict(key="b",linked=dict(start=0x200),code=[[0x200,"e8fb000000"]]),
               target:dict(key="c",linked=dict(start=0x300))}
    table = dict(routes={"FP16.add":[["avx2_f16c",3,8,flags]]})
    row = dict(id="one",op="FP16.add",target="fp16_add_avx2_f16c",kind="arithmetic",required=flags,
               mask=None,count=1,n=2,backend="AVX2",route="avx2_f16c",fixture="x",lanes=[[0,1]])
    catalog = dict(refs={"S1":refs},streams={"one":row},table=table,checks=dict(manifest="m"),
                   fixtures=dict(arithmetic={"x":[[1,2,3],[4,5,9]]}),observer="o")
    scope = dict(planner._obligation(catalog,"S1",row,t,False) for t in (False,True))
    mode = dict(assigned={uid:1 for uid in scope} if enabled else {},
                held_host_cap={} if enabled else {uid:["avx2","f16c"] for uid in scope})
    word = flags+1 if enabled else 1
    assignment = dict(modes={"S1":mode},features=[[None,word,word]],obligations=planner.OBLIGATIONS)
    proof = dict(mode="S1",assignment=digest(encode(assignment)),objects=objects,role="startup",image="a"*64)
    return catalog,scope,proof,assignment


class Planning(unittest.TestCase):
    def test_versioned_observer_source(self):
        data = Path(__file__).with_name("numeric_calls.cr").read_bytes().replace(b"\r\n",b"\n")
        self.assertEqual(digest(data),planner.W4N2_OBSERVER)
        self.assertNotEqual(planner.GATE_B_OBSERVER,planner.W4N2_OBSERVER)

    def test_bindings(self):
        args = fixture()
        plan = planner.plan(*args)
        entry = plan["entries"]["fp16_add_avx2_f16c"]
        self.assertEqual(entry["trace"]["sites"],[0x200])
        self.assertEqual(entry["plain"]["sites"],[0x105])
        self.assertEqual(entry["trace"]["rva"],0x300)
        self.assertEqual(plan["held_host_cap"],{})
        # A valid symbol at another RVA cannot repair a misdirected tail site.
        args[2]["objects"]["probe_fp16_add"]["code"][1][1] = "e9f5010000"
        with self.assertRaisesRegex(ValueError,"site"):
            planner.plan(*args)

    def test_missing_capability(self):
        args = fixture(False)
        plan = planner.plan(*args)
        self.assertEqual(len(plan["held_host_cap"]),2)
        self.assertFalse(plan["batches"])
        args[3]["modes"]["S1"]["held_host_cap"].popitem()
        args[2]["assignment"] = digest(encode(args[3]))
        with self.assertRaisesRegex(ValueError,"host assignment"):
            planner.plan(*args)

    def test_missing_or_changed_obligation(self):
        for edit in ("count","expected","hosts","needs","key"):
            args = fixture()
            next(iter(args[1].values()))[edit] = None
            with self.assertRaisesRegex(ValueError,"obligation"):
                planner.plan(*args)

    def test_short_conversion_and_block_predicates(self):
        raw = [pack("<HI",x,x+10) for x in range(5)]
        rotated = b"".join(raw[2:]+raw[:2])
        row = dict(fixture="fp16-widen",kind="conversion",rotation=2,width=3,ordered_sha256=digest(rotated))
        self.assertEqual(list(_conversion(row,dict(count=5),b"".join(raw))),
                         [(3,pack("<3H",2,3,4),pack("<3I",12,13,14)),
                          (2,pack("<2H",0,1),pack("<2I",10,11))])
        data = pack("<130H",*([0]*32+[0x8000]*33+[1]*64+[0]))
        self.assertEqual(list(_division(65,data)),["fast","slow"])


class Samples(unittest.TestCase):
    def setUp(self):
        args = fixture()
        self.catalog, self.plan = args[0], planner.plan(*args)
        self.batch = "unset/1"
        self.options = dict(launch="3"*64,pid=123,created=4294967303,exit_status=0,stderr=b"")
        self.query = pack("<IBBI4H",0,4,3,2,1,4,2,5)
        self.header = (f"W4N2\t{samples.token(self.plan,self.batch,self.options['launch'])}"
                       "\t123\t4294967303\t8388617\t8388617\t-\ttrue\n").encode()
        self.response = self.header + self.query + pack("<BIIHH",5,0x1f80,0x1f81,3,9)

    def read(self, data, **overrides):
        return samples.grade(BytesIO(data),self.catalog,self.plan,self.batch,**(self.options|overrides))

    def test_command_and_reply(self):
        data = BytesIO()
        samples.write(data,self.catalog,self.plan,self.batch)
        self.assertEqual(data.getvalue(),b"W4N2"+pack("<I",1)+self.query)
        records = self.read(self.response, paired=BytesIO(pack("<HH",3,9)))
        self.assertEqual(list(records.values()),[dict(calls=1,raw=digest(pack("<HH",3,9)))])
        self.assertEqual(self.read(self.response.replace(b"\n",b"\r\n",1)),records)
        for message in (self.response[:-1],self.response+b"\0",self.response*2):
            with self.assertRaises(ValueError):
                self.read(message)
        for change in (dict(pid=124),dict(exit_status=False),dict(stderr=b"noise"),dict(launch="2"*64),
                       dict(paired=BytesIO(pack("<HH",3,8))),dict(paired=BytesIO(pack("<HHB",3,9,0)))):
            with self.assertRaises(ValueError):
                self.read(self.response,**change)

    def test_process_birth_and_protocol(self):
        for created in (False,-1,0,2**64):
            with self.subTest(created=created), self.assertRaisesRegex(ValueError,"process identity"):
                self.read(self.response,created=created)
        with self.assertRaisesRegex(ValueError,"header"):
            self.read(self.response,created=7)
        for bad in (self.response.replace(b"W4N2",b"W4N1"),self.response.replace(b"4294967303\t",b"")):
            with self.assertRaisesRegex(ValueError,"header"):
                self.read(bad)

    def test_mutations(self):
        # Flip a control bit, preserving MXCSR exception flags which belong to a separate sweep.
        for offset in range(len(self.response)):
            data = bytearray(self.response)
            data[offset] ^= 0x40
            with self.assertRaises(ValueError,msg=f"byte {offset}"):
                self.read(data)
        self.plan["image"] = "b"*64
        with self.assertRaisesRegex(ValueError,"header"):
            self.read(self.response)

    def test_nan_payloads_and_signed_zero(self):
        for op, inf, quiet, width in (("FP16.mul",0x7c00,0x200,2),("BF16.div",0x7f80,0x40,2),
                                      ("FP16.dot_f32",0x7f800000,0x400000,4)):
            def word(x):
                return x.to_bytes(width,"little")
            want = word(inf|quiet)
            samples._value(dict(op=op),want,word(inf|quiet|1))
            for bad in (0,inf,inf|1):
                with self.assertRaises(ValueError):
                    samples._value(dict(op=op),want,word(bad))
            with self.assertRaises(ValueError):
                samples._value(dict(op=op),word(0),word(1<<(width*8-1)))
            with self.assertRaises(ValueError):
                samples._value(dict(op="FP16.to_f32"),want,word(inf|quiet|1))
        with self.assertRaisesRegex(ValueError,"paired"):
            samples._read(BytesIO(samples.STATUS.pack(0,0x1f80,0x1f81)+b"\x01\x7e"),
                          dict(op="FP16.mul"),b"",0,b"\x00\x7e",BytesIO(b"\x00\x7e"),flags=1)
