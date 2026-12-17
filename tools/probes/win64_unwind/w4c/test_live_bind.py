"""Small COFF/PE twins for table stores and register-indirect trace calls."""
from pathlib import Path
import struct
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import live_bind
from live_callbacks import callbacks
from w1a_binary import EXECUTE, READ, WRITE, Image, PublicMap, Section, Symbol


class LiveBindings(unittest.TestCase):
    def setUp(self):
        owner = Path("_main.o3.obj")
        self.text = Section(owner, 1, ".text", READ|EXECUTE, 0, b"")
        self.zero = Section(owner, 2, ".bss", READ|WRITE, 32, b"")
        self.slot = Symbol(live_bind.SINK, self.zero, 0, 2, False)
        self.zero.symbols = [self.slot]
        self.image = Image.__new__(Image)
        self.public = PublicMap.__new__(PublicMap)
        self.public.rows = {}
        self.public.image = self.image
        self.image.sections = {
            1: Section(None, 1, ".text", READ|EXECUTE, 1024, b"", 0x1000),
            2: Section(None, 2, ".data", READ|WRITE, 32, b"", 0x2000),
        }

    def link(self, name, code, refs):
        text = self.text
        text.data, text.size = code, len(code)
        fn = Symbol(name, text, 0, 2, True)
        text.symbols = [fn]
        self.public.rows[name] = [(1,0,0x1000,"f _main.o3.obj")]
        self.public.rows[self.slot.name] = [(2,0,0x2000,"_main.o3.obj")]
        linked = bytearray(code)
        text.relocs.clear()
        for off, sym, target in refs:
            text.relocs[off] = (4, sym)
            struct.pack_into("<i", linked, off, target-0x1000-off-4)
        self.image.sections[1].data = linked
        return fn

    def test_storage(self):
        self.link("main", b"\xc3", [])
        row = live_bind._storage(self.public, self.slot, 16)
        self.assertEqual(row["rva"], 0x2000)
        self.image.sections[2].data = bytes(16)
        with self.assertRaisesRegex(ValueError, "zero fill"):
            live_bind._storage(self.public, self.slot, 16)
        self.image.sections[2].data = b""
        self.zero.symbols.append(Symbol("next", self.zero, 8, 2, False))
        with self.assertRaisesRegex(ValueError, "COFF storage"):
            live_bind._storage(self.public, self.slot, 16)

    def test_initializer_operands(self):
        proc = Symbol("callback", self.text, 256, 2, True)
        # REL32 for the context store has addend +4 and a four-byte zero
        # immediate, so the actual target is the second word at offset +8.
        code = bytes.fromhex("488d05 00000000 488905 00000000 48c705 04000000 00000000 c3")
        fn = self.link("main", code, [(3,proc,0x1100),(10,self.slot,0x2000),(17,self.slot,0x2004)])
        self.public.rows[proc.name] = [(1,256,0x1100,"f _main.o3.obj")]
        def evaluate():
            slots = {self.slot.name:dict(rva=0x2000,size=16)}
            live_bind._stores(self.public,[fn], slots, proc, [])
            return slots[self.slot.name]["stores"]
        self.assertEqual(evaluate(), [["main",0x1007,0,8],["main",0x100e,8,8]])
        for pos, reason in ((3,"destination"),(10,"destination"),(17,"destination"),(21,"instruction")):
            raw = self.image.sections[1].data
            raw[pos] ^= 1
            with self.subTest(pos=pos), self.assertRaisesRegex(ValueError, reason):
                evaluate()
            raw[pos] ^= 1
        # Move the second store to offset zero in both files. The target
        # and instruction checks agree, but coverage of the context is lost.
        self.text.data = code[:17]+struct.pack("<i",-4)+code[21:]
        self.image.sections[1].data[17] -= 8
        with self.assertRaisesRegex(ValueError, "coverage"):
            evaluate()

    def trace(self, prefix="", between=""):
        code = bytes.fromhex(prefix+" 488b05 00000000 "+between+" ffd0 c3")
        field = len(bytes.fromhex(prefix))+3
        name = "*SIMD::CPU::trace_dispatch<Test>"
        fn = self.link(name, code, [(field,self.slot,0x2000)])
        site = dict(symbol=self.slot.name, field=field, kind="mutable_data", rva=0x2000)
        body = dict(start=0x1000, sites=[site])
        return callbacks(self.image, {name:fn}, {name:body}, self.slot.name, 0x2000, 16)

    def test_callback_must_come_from_sink_on_every_path(self):
        self.assertEqual(self.trace()[0]["loads"], [0x1000])
        self.assertEqual(self.trace("7400")[0]["loads"], [0x1002])
        for prefix, changed in (("7407",""), ("","31c0"), ("","b001"), ("","488bc1")):
            with self.subTest(prefix=prefix, changed=changed), self.assertRaisesRegex(ValueError,"callback"):
                self.trace(prefix,changed)

    def test_callback_spill(self):
        def trace(mid):
            return self.trace(between="4889442440 "+mid+" 488b442440")
        self.assertEqual(trace("c644244800")[0]["loads"], [0x1000])
        self.assertEqual(trace("4989e2 49897220")[0]["loads"], [0x1000])
        for write in ("c644244700", "4989e2 4989723c"):
            with self.subTest(write=write), self.assertRaisesRegex(ValueError, "spill overwrite"):
                trace(write)
