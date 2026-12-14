"""Positive fixtures paired with failures at the graph, frame and case layers."""
from pathlib import Path
import json
import struct
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from w1a_binary import READ, EXECUTE, Section, Symbol
from w1b_graph import Graph, catalog
from w1b_frame import analyze, call_region, check_access, Frame
from w1b_calls import Calls, incoming
from w1b_image import Linked
from w1b_receipts import check_graph, verify_matrix
from w1b import root_set, seal


def section(code, name=".text", index=1):
    return Section(Path("fixture.obj"), index, name, READ | (EXECUTE if index == 1 else 0),
                   len(code), code)


def body(hexcode, info="", reloc=None, name="fixture"):
    sec = section(bytes.fromhex(hexcode))
    sym = Symbol(name, sec, 0, 2, True)
    sec.symbols.append(sym)
    if info:
        sec.frames[0] = (sec.size, section(bytes.fromhex(info), ".xdata", 2), 0)
    for pc, target in (reloc or {}).items():
        sec.relocs[pc+1] = (4, Symbol(target, None, 0, 2, False))
    return Graph(sym)


def table(external=False, second=24, cold="c3", ja=16):
    # mov ecx,ecx / cmp ecx,1 / ja default / lea / movsxd / add / jmp
    code = bytes.fromhex(f"89c9 83f901 77{ja:02x} 488d15") + struct.pack("<i", 0 if external else 14)
    code += bytes.fromhex("4863048a 4801d0 ffe0 c3 " + cold).ljust(14,b"\xcc")
    entries = (23, second)
    if external:
        sec = section(code)
        data = section(struct.pack("<ii",23+4,second+8), ".rdata", 3)
        sec.relocs[10] = (4, Symbol(".rdata",data,0,3,False))
        for j in range(2):
            data.relocs[j*4] = (4, Symbol(".text",sec,0,3,False))
    else:
        sec = section(code + b"".join(struct.pack("<i",x-28) for x in entries))
    return Graph(Symbol("root",sec,0,2,True))


PUSH = "01010100 01300000"
ALLOC = "01040100 04420000"
SAVE = "010a0400 0a680100 0532 0160"
START = "56 4883ec20 0f29742410"
END = "0f28742410 4883c420 5e c3"
CALL = "4883ec28 e800000000"
RET = "4883c428 c3"


class GraphTests(unittest.TestCase):
    def test_offset_zero_and_duplicate(self):
        for tier in ("avx2","avx512"):
            a,b = [section(b"\xc3") for _ in range(2)]
            name = "*SIMD::X86::Distances::hamming_bits_" + tier
            for sec in (a,b):
                sec.symbols = [Symbol(".text",sec,0,3,False), Symbol(name,sec,0,3,True)]
            with patch("w1b_graph.read_coff", return_value=[a]):
                self.assertEqual(Graph(catalog(["test"])[0][name]).start,0)
            with patch("w1b_graph.read_coff", return_value=[a,b]):
                self.assertRaisesRegex(ValueError,"duplicate function",catalog,["test"])

    def test_both_table_formats_and_hidden_exit(self):
        for external in (True,False):
            g = table(external)
            self.assertEqual(g.exits, {23,24})
            self.assertEqual(g.code_end,28)
            self.assertEqual(table(external,23,"cc").tables[21].targets, (23,23))
            self.assertRaisesRegex(ValueError,"unsaved register write r12",analyze,
                                   table(external,cold="49ffc4c3"),{})

    def test_bad_destinations(self):
        for bad in (15,25,28,100):
            self.assertRaisesRegex(ValueError,"bad table destination",table,False,bad)
        self.assertRaisesRegex(ValueError,"branch into padding",table,ja=18)
        self.assertRaisesRegex(ValueError,"unknown successor",table,ja=21)
        self.assertRaisesRegex(ValueError,"truncated table",body,"ffe0")
        self.assertRaisesRegex(ValueError,"unexplained bytes",body,"c3 31c0 c3")
        self.assertRaisesRegex(ValueError,"unknown successor",body,"7501")

    def test_table_needs_full_index(self):
        g = table()
        # A comparison of ECX alone says nothing about bits 32..63.
        g.section.data = bytes.fromhex("89d2") + g.section.data[2:]
        self.assertRaisesRegex(ValueError,"invalid table size",Graph,g.sym)

    def test_effective_address_includes_trailing_immediate(self):
        from unittest.mock import Mock
        g = body("f605 ffffffff 01 c3")  # test byte ptr [rip],1 before relocation
        g.section.relocs[2] = (4,Symbol("features",None,0,2,False))
        g = Graph(g.sym)
        linked = Linked.__new__(Linked)
        linked.address = lambda _: 0x1000
        linked.image = Mock(frames={})
        linked.image.read.return_value = bytes.fromhex("f605 20000000 01 c3")
        linked.seen = {}
        linked.data_ref = Mock(return_value=(1,True))
        result = linked.verify(g,Frame(g))
        self.assertEqual(linked.data_ref.call_args.args[2:],(0,0x1027))
        self.assertEqual(result["references"][0][-1],0x1027)

    def test_forwarded_helper(self):
        first = "*Slice(Int32)#first"
        last = "*Pointer(Int32)#read"
        calls = Calls({first:body("e900000000",reloc={0:last},name=first).sym,
                       last:body("c3",name=last).sym})
        calls.checked[first] = "reviewed"
        self.assertEqual(set(calls.forwarded()),{first,last})

    def test_roots(self):
        for probe,count in (("codegen",176),("distances",17),("adjacent",14)):
            from w1b_calls import contracts
            names = contracts()["roots"][probe]
            self.assertEqual(len(root_set(probe,names)),count)
            self.assertRaisesRegex(ValueError,"root set",root_set,probe,names[:-1])
        self.assertRaisesRegex(ValueError,"unknown selector",root_set,"typo",[])


class FrameTests(unittest.TestCase):
    def test_leaf_and_push(self):
        self.assertFalse(analyze(body("c3"),{})["bad"])
        self.assertFalse(analyze(body("53 5b c3",PUSH),{})["bad"])
        self.assertRaisesRegex(ValueError,"unexpected stack",analyze,body("53 5b c3"),{})

    def test_order_slots_flags(self):
        Frame(body(START+END,SAVE))
        for bad,msg in (("010a0400 0532 0a680100 0160","operation"),
                        ("010a0100 0a680100","slot count"),
                        (SAVE.replace("0a6801","0a6802"),"save offset"),
                        ("09"+SAVE[2:],"flags")):
            self.assertRaisesRegex(ValueError,msg,Frame,body(START+END,bad))

    def test_partial_and_implicit(self):
        for op in ("49ffc4","88c3","0fa2","62f17d49ef f0"):
            self.assertRaisesRegex(ValueError,"unsaved register",analyze,body(op+" c3"),{})
        self.assertRaisesRegex(ValueError,"unexpected stack",analyze,body("4088c4 c3"),{})

    def test_local_spill(self):
        good = START+" c5fa1144240c c5fa1044240c "+END
        self.assertFalse(analyze(body(good,SAVE),{})["bad"])
        self.assertRaisesRegex(ValueError,"save overwrite",analyze,body(good.replace("44240c","44240d"),SAVE),{})
        bad = START+" 0f28742410 88442410 4883c420 5e c3"
        self.assertRaisesRegex(ValueError,"save overwrite",analyze,body(bad,SAVE),{})
        self.assertRaisesRegex(ValueError,"mismatched reload",analyze,
                               body(START+END.replace("742410","742411"),SAVE),{})

    def test_rsp_copy(self):
        self.assertFalse(analyze(body(START+"4889e0 89480c"+END,SAVE),{})["bad"])
        self.assertRaisesRegex(ValueError,"save overwrite",analyze,
                               body(START+"4889e0 89480d"+END,SAVE),{})
        self.assertRaisesRegex(ValueError,"unbounded stack escape",analyze,
                               body("4883ec28 488d4c2420 e800000000"+RET,ALLOC,{9:"unknown"}),{})
        frame = Frame(body(START+END,SAVE))
        check_access(frame,40,-40,16,"helper")
        self.assertRaisesRegex(ValueError,"save overwrite",check_access,frame,40,-40,17,"helper")

    def test_partial_alias(self):
        analyze(body(START+"4889e0 b001 31c0"+END,SAVE),{})
        for bad in ("4889e0 b001 8908", "4889e0 4801c8 8908"):
            self.assertRaisesRegex(ValueError,"stack alias",analyze,body(START+bad+END,SAVE),{})

    def test_incoming_stack_copy(self):
        for helper in ("4889442428 c3", "4989e3 49894328 c3"):
            g = body(helper,name="helper")
            self.assertEqual(incoming(g),40)
            caller = body("4883ec38 48895c2420 e800000000 488b5c2420 4883c438 c3",
                          "01090300 09340400 04620000", {9:"helper"})
            self.assertRaisesRegex(ValueError,"live rbx save",analyze,caller,{},calls=Calls({"helper":g.sym}))
        self.assertEqual(incoming(body("4989e3 49894320 c3")),32)

    def test_x87(self):
        self.assertRaisesRegex(ValueError,"unsupported x87",analyze,body("d9e8 c3"),{})
        self.assertFalse(analyze(body(START+"dd01 dd5c2408"+END,SAVE),{})["bad"])
        self.assertRaisesRegex(ValueError,"save overwrite",analyze,
                               body(START+"dd01 dd5c2410"+END,SAVE),{})
        callee = "cosine:Tuple(Float64, Float64, Float64)"
        calls = Calls({callee:body("dd01 c3",name=callee).sym})
        good = body(CALL+"ddd8"+RET,ALLOC,{4:callee})
        self.assertFalse(analyze(good,{},calls=calls)["bad"])
        for bad in (body(CALL+RET,ALLOC,{4:callee}),body("e900000000",reloc={0:callee})):
            self.assertRaisesRegex(ValueError,"x87 return ownership",analyze,bad,{},calls=calls)

    def test_home_and_fifth_arg(self):
        for pos,size in ((16,32),(32,40),(40,40)):
            # sub rsp,56 / save rbx / restore / add / ret
            h = f"4883ec38 48895c24{pos:02x} 488b5c24{pos:02x} 4883c438 c3"
            frame = Frame(body(h, f"01090300 0934{pos//8:02x}00 04620000"))
            if pos < size:
                self.assertRaisesRegex(ValueError,"live rbx save",call_region,frame,56,size,9)
            else:
                call_region(frame,56,size,9)

    def test_post_call(self):
        for dest,tail,kind in (("normal",RET,"post_call"),("__crystal_raise_overflow","cc","noreturn")):
            g = body(CALL+tail,ALLOC,{4:dest})
            rows = seal(g,analyze(g,{}),0x1000)["cases"]
            post, = [row for row in rows if row[1] == kind]
            self.assertEqual((post[0],post[4]),(0x1009,32))
            self.assertIsNotNone(post[3])
        self.assertRaisesRegex(ValueError,"return PC outside",body,CALL,ALLOC,{4:"__crystal_raise_overflow"})
        self.assertRaisesRegex(ValueError,"false epilog",analyze,
                               body("4883ec28 7405 e800000000 c3",ALLOC,{6:"__crystal_raise_overflow"}),{})

    def test_shared_start(self):
        self.assertFalse(analyze(body(START+"7403 31c0 90"+END,SAVE),{})["bad"])
        self.assertRaisesRegex(ValueError,"false epilog",analyze,
                               body(START+"7403 0f57f6 4883c420 5e c3",SAVE),{})

    def test_teardown_and_tail(self):
        g = body("53 5b c5f877 c3",PUSH)
        result = analyze(g,{})
        self.assertEqual(result["issues"],[2])
        self.assertEqual(result["bad"],{2:("rip","rsp","rbx")})
        for bad in ("90","eb00"):
            self.assertRaisesRegex(ValueError,"illegal teardown",analyze,body("53 5b "+bad+" c3",PUSH),{})
        self.assertFalse(analyze(body("53 5b e900000000",PUSH,{2:"next"}),{})["bad"])
        self.assertRaisesRegex(ValueError,"addend",body,"e901000000","",{0:"next"})
        self.assertRaisesRegex(ValueError,"false epilog",analyze,body("53 e900000000",PUSH,{1:"next"}),{})

    def test_duplicate_case(self):
        g = body("c3")
        result = analyze(g,{})
        result["cases"] *= 2
        self.assertRaisesRegex(ValueError,"duplicate case",seal,g,result,0)

    def test_case_graph(self):
        g = body(CALL+RET,ALLOC,{4:"normal"})
        b = dict(linked=None,start=0,end=g.end,call_lengths={4:5},calls=g.calls,
                 exits=list(g.exits),noreturn=[],depth=40,saves={},**seal(g,analyze(g,{}),0))
        def fresh():
            return json.loads(json.dumps(b))
        self.assertEqual(check_graph(fresh()),(set(),1,4))
        for mutate in (lambda x:x["cases"].pop(),lambda x:x["cases"].append(x["cases"][-1]),
                       lambda x:x["cases"][2].__setitem__(0,8),
                       lambda x:x["cases"][2].__setitem__(1,"instruction"),
                       lambda x:x["states"][0].__setitem__(0,8),
                       lambda x:x["successors"][1].clear()):
            copy = fresh()
            mutate(copy)
            self.assertRaises(ValueError,check_graph,copy)
        self.assertRaisesRegex(ValueError,"incomplete matrix",verify_matrix,Path("."),
                               {"errors":{},"rows":{}},["S1"],["distances"])
