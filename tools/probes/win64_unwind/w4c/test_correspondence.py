"""Closed PE triples. The two delegates have the same length but different code."""
from pathlib import Path
from struct import pack
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import correspondence as compare
import correspondence_graph as graph
from w1a_binary import EXECUTE, READ, WRITE, Image, Section


def image(base, *, swapped=False, literal=0x11111111, mid=False, metadata=1):
    first, second = base+32, base+48
    dst = second if swapped else first
    code = (b"\x8b\x05"+pack("<i",0x5000-base-6)+b"\xe8"+pack("<i",dst-base-11+int(mid))
            +b"\xe9"+pack("<i",(first if swapped else second)-base-16))
    text = code.ljust(32,b"\xcc")+b"\x31\xc0\xc3"+13*b"\xcc"+b"\x31\xc9\xc3"
    data = pack("<I",literal)+pack("<II",1,metadata)
    pe = Image.__new__(Image)
    pe.size = 0x7000
    pe.frames = {base:(base+16,0x5004,0x5100), first:(first+3,0x5004,0x510c),
                 second:(second+3,0x5008,0x5118)}
    owner = Path("triple.exe")
    pe.sections = {
        1: Section(owner,1,".text",READ|EXECUTE,len(text),text,base),
        2: Section(owner,2,".rdata",READ,len(data),data,0x5000),
        3: Section(owner,3,".data",READ|WRITE,64,b"",0x6000),
    }
    return pe


class Correspondence(unittest.TestCase):
    def setUp(self):
        self.reference = image(0x1000)
        self.names = ["*SIMD::FP16::convert:backend<Slice>",
                      "*SIMD::HalfFloatDetail::fp16_to_f32_avx512<Args>",
                      "*SIMD::HalfFloatDetail::fp16_to_f32_avx2_f16c<Args>"]
        self.proof = dict(objects={
            name:dict(linked=dict(start=start,end=end),unwind="01000000",code=[])
            for name,(start,(end,_,_)) in zip(self.names,self.reference.frames.items(),strict=True)
        },live=[[0x5000,"literal","11111111"]],runtime={"tables":{}})

    def check(self, **changes):
        with patch.object(compare,"TARGETS",set(self.names[1:])), patch("image_reloc.directory",return_value=b""):
            return compare._compare(self.reference,self.proof,image(0x2000,**changes),"M2","public")

    def test_relocated_wrapper_and_tail(self):
        result = self.check()
        self.assertEqual(result["entries"][self.names[0]],0x2000)
        self.assertEqual(result["counts"]["internal"],2)
        self.assertEqual(result["counts"]["literal"],1)
        self.assertEqual(result["counts"]["incoming_kernel_sites"],2)

    def test_same_size_destinations_and_middle(self):
        self.check()
        for bad in (dict(swapped=True),dict(mid=True)):
            with self.assertRaisesRegex(ValueError,"changed internal destination"):
                self.check(**bad)

    def test_literal_and_unwind(self):
        self.check()
        with self.assertRaisesRegex(ValueError,"immutable destination"):
            self.check(literal=0x11111110)
        with self.assertRaisesRegex(ValueError,"missing public/M2 body"):
            self.check(metadata=2)

    def test_trailing_immediate_and_local_branch(self):
        pe = image(0x1000)
        seq = b"\xf6\x05"+pack("<i",0x5000-0x1007)+b"\x02\x75\x01\x90\xc3"+5*b"\xcc"
        pe.sections[1].data = seq
        body = graph.decode(pe,0x1000,0x1010)
        self.assertEqual(body.sites, (graph.Site(0,0x5000,"data",1),))
        self.assertEqual(body.code[6:],seq[6:])

    def test_switch_entries_in_order(self):
        before,after = pack("<ii",-100,-96),pack("<ii",-200,-196)
        def test(raw):
            return graph.constant(before,raw,"public","S2",1100,2200,1000,2000,{1000,1004})
        self.assertEqual(test(after),"switch")
        self.assertIsNone(test(after[4:]+after[:4]))
        self.assertIsNone(test(before))

    def test_type_changes_are_role_scoped(self):
        def compare_id(role, value):
            return graph.constant(pack("<I",0x469),pack("<I",value),role,"M3",0,0,0,0,set())
        self.assertEqual(compare_id("public",0x489),"class_id")
        self.assertEqual(compare_id("values",0x47a),"class_id")
        self.assertIsNone(compare_id("values",0x489))
        self.assertIsNone(compare_id("startup",0x47a))

    def test_table_alias_and_duplicate_ownership(self):
        original,observer = {},{}
        compare._binding(original,observer,1,2)
        compare._binding(original,observer,1,2)
        with self.assertRaisesRegex(ValueError,"inconsistent linked identity"):
            compare._binding(original,observer,1,4)
        with self.assertRaisesRegex(ValueError,"inconsistent linked identity"):
            compare._binding(original,observer,3,2)

    def test_ambiguous_bodies_remain_unresolved(self):
        a = graph.Body(32,b"\xc3",(),b"")
        b = graph.Body(48,b"\xc3",(),b"")
        self.assertEqual(graph.constrain({32:{32:a,48:b}},{32:a}),{})

    def test_identical_signatures_bound_by_callees(self):
        def caller(at, dest):
            return graph.Body(at,b"\xe8"+bytes(4),(graph.Site(0,dest,"call"),),b"")
        def leaf(at, code):
            return graph.Body(at,code,(),b"")
        source = {1:caller(1,3),2:caller(2,4),3:leaf(3,b"a"),4:leaf(4,b"b")}
        def options(target):
            wrappers = {16:caller(16,64),32:caller(32,target)}
            return {1:dict(wrappers),2:dict(wrappers),3:{48:leaf(48,b"a")},4:{64:leaf(64,b"b")}}
        solved = graph.constrain(options(48),source)
        self.assertEqual([solved[k].start for k in (1,2)],[32,16])
        with self.assertRaisesRegex(ValueError,"changed internal destination"):
            graph.constrain(options(64),source)

    def test_leaf_rejects_a_frame_interior_or_overlap(self):
        pe = image(0x1000)
        frames = sorted(pe.frames)
        self.assertTrue(graph.leaf(pe,frames,0x1010,16))
        self.assertFalse(graph.leaf(pe,frames,0x1010,17))
        self.assertFalse(graph.leaf(pe,frames,0x1011,8))
        self.assertFalse(graph.leaf(pe,frames,0x1020,3))

    def test_disappearing_inbound_caller(self):
        orig = {1:graph.Body(1,b"",(graph.Site(0,2,"call"),),b"")}
        targets = {2:graph.Body(8,b"",(),b"")}
        with patch.object(compare,"TARGETS",set(self.names[1:])):
            self.assertEqual(compare._census({2:self.names[1]},orig,targets,{4:[(1,8)]}),1)
            with self.assertRaisesRegex(ValueError,"inbound kernel calls"):
                compare._census({2:self.names[1]},orig,targets,{4:[(1,9)]})

    def test_swapped_inlined_operations(self):
        ops = ("to_f32","from_f32")
        names = {i:f"*SIMD::HalfFloatDetail::fp16_{ops[i//3]}_avx{i%3}" for i in range(6)}
        ordinary = {base:graph.Body(base,b"",tuple(graph.Site(j,base+j,"call")
                    for j in range(3)),b"") for base in (0,3)}
        targets = {s:graph.Body(s+10,b"",(),b"") for s in names}
        def check(order):
            return compare._census(names,ordinary,targets,{40:list(enumerate(order))},fused=ops)
        with patch.object(compare,"TARGETS",set(names.values())):
            self.assertEqual(check([10,13,11,12,14,15]),6)
            with self.assertRaisesRegex(ValueError,"inbound kernel calls"):
                check([13,10,11,12,14,15])


if __name__ == "__main__":
    unittest.main()
