"""Linked state cases from in-memory PE/COFF pairs without Gate A artifacts."""
from copy import deepcopy
from pathlib import Path
import struct
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import state_walk as walk
from w1a_binary import EXECUTE, READ, Image, Section, Symbol


class Fixture:
    def __init__(self, code, unwind="", name="run"):
        raw = bytes.fromhex(code)
        path = Path("trial.obj")
        self.text = Section(path, 1, ".text", READ|EXECUTE, len(raw), raw)
        self.text.symbols = [Symbol(name, self.text, 0, 2, True)]
        self.symbols = {name:self.text.symbols[0]}
        self.name = name
        self.row = dict(start=0x1000, length=len(raw), sites=[])
        self.image = Image.__new__(Image)
        self.image.frames = {}
        self.image.sections = {
            1: Section(path, 1, ".text", READ|EXECUTE, len(raw), bytearray(raw), 0x1000)}
        if unwind:
            record = bytes.fromhex(unwind)
            end = 0x1000+len(raw)
            self.text.frames[0] = (len(raw), Section(path, 2, ".xdata", READ, len(record), record), 0)
            self.image.frames[0x1000] = (end, 0x2000, 0x3000)
            pdata = struct.pack("<III", 0x1000, end, 0x2000)
            self.image.sections[2] = Section(path, 2, ".rdata", READ, len(record), bytearray(record), 0x2000)
            self.image.sections[3] = Section(path, 3, ".pdata", READ, 12, bytearray(pdata), 0x3000)

    def call(self, field, name, helper="c3"):
        raw = bytes.fromhex(helper)
        sec = Section(Path("other.obj"), 1, ".text", READ|EXECUTE, len(raw), raw)
        sec.symbols = [Symbol(name, sec, 0, 2, True)]
        self.text.relocs[field] = (4, Symbol(name, None, 0, 2, True))
        self.row["sites"].append(dict(field=field, rva=0x1400, kind="external_code"))
        struct.pack_into("<i", self.image.sections[1].data, field, 0x400-field-4)
        self.exports = {name: sec.symbols}

    def derive(self):
        return walk.derive(self.image, self.symbols, {self.name:self.row},
                           getattr(self, "exports", {}))[self.name]


class StateWalk(unittest.TestCase):
    def test_leaf_and_edges(self):
        f = Fixture("85c9 7402 31c0 c3")
        with patch("w1b_frame.analyze", side_effect=AssertionError):
            obj = f.derive()
        self.assertIsNone(obj["linked"]["unwind"])
        self.assertEqual(walk.projection(obj)["predecessors"], [[], [0], [1,3], [1]])
        f.image.sections[1].data[3] -= 1
        with self.assertRaisesRegex(ValueError, "linked edge mismatch"):
            f.derive()

    def test_partial_teardown(self):
        # push rbx, sub rsp,32, xor ebx,ebx, add rsp,32, pop rbx, vzeroupper, ret
        f = Fixture("53 4883ec20 31db 4883c420 5b c5f877 c3", "01050200 0532 0130")
        pred = f.derive()
        self.assertEqual(pred["saves"], {"rbx":-8})
        self.assertEqual(pred["save_offsets"], {"rbx":1})
        self.assertEqual(pred["late"], [0x100c])
        self.assertEqual([(pc, wrong) for pc,*_,wrong in pred["cases"] if wrong],
                         [(pc, ["rip","rsp","rbx"]) for pc in (0x100b,0x100c)])
        f = Fixture("53 4883ec20 31db c5f877 4883c420 5b c3", "01050200 0532 0130")
        self.assertEqual(walk.projection(f.derive())["mismatches"], [])

    def test_linked_unwind_bytes(self):
        for section in (2,3):
            f = Fixture("53 5b c3", "01010100 01300000")
            f.derive()
            f.image.sections[section].data[5] ^= 1
            with self.assertRaisesRegex(ValueError, "linked recovery program|linked runtime record"):
                f.derive()

    def test_cold_return_pc_in_padding(self):
        f = Fixture("4883ec28 e800000000 cc", "01040100 04420000")
        f.call(5, "__crystal_raise_overflow")
        pred = f.derive()
        self.assertEqual(pred["cases"][-1], [0x1009,"noreturn",1,1,32,[]])
        self.assertEqual(pred["code"][-1], [0x1009,"cc"])
        self.assertEqual(pred["successors"][-1], [])
        f.image.sections[1].data[5] ^= 1
        with self.assertRaisesRegex(ValueError, "linked call or tail"):
            f.derive()

    def test_distinct_incoming_states_and_fifth_argument(self):
        f = Fixture("4883ec28 85c9 7403 4889e0 e800000000 4883c428 c3", "01040100 04420000")
        f.call(12, "helper", "488b442428 c3")
        pred = f.derive()
        rows = [r for r in pred["cases"] if r[0] == 0x1010]
        self.assertEqual(len(rows), 3)
        posts = [r for r in rows if r[1] == "post_call"]
        self.assertEqual([r[4] for r in posts], [40,40])
        self.assertEqual(len({r[2] for r in rows}), 1)
        self.assertEqual(len({r[3] for r in posts}), 2)
        self.assertEqual(len(walk.projection(pred)["observations"]), 2)
        for key in ("states", "cases", "successors", "saves"):
            bad = deepcopy(pred)
            if key == "cases":
                # A change to one origin does not alter the mismatch totals.
                next(r for r in bad[key] if r[1] == "post_call")[3] = None
            elif key == "saves":
                bad[key]["rbx"] = -8
            else:
                bad[key].pop()
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key+" mismatch"):
                walk.compare(pred, bad, 0x1000, "trial")

    def test_callback_footprints(self):
        for store, extent in (("4889442428",48), ("4889442430",56)):
            f = Fixture("4883ec38 "+store+" 488b05 00000000 ffd0 4883c438 c3",
                        "01040100 04620000", "*SIMD::CPU::trace_dispatch<TEST>")
            f.text.relocs[12] = (4, Symbol("SIMD::CPU::dispatch_sink.0", None, 0, 2, False))
            row, = [r for r in f.derive()["cases"] if r[1] == "post_call"]
            self.assertEqual(row[4], extent)

    def test_unverified_forwarded_receiver(self):
        # RCX aliases caller stack storage. The immediate helper ignores it.
        caller = "4883ec38 488d4c2420 e800000000 4883c438 c3", "01040100 04620000"
        fixture = Fixture(*caller)
        fixture.call(10, "helper")
        fixture.derive()
        # Computing the same answer through a second helper would rely on
        # a COFF graph outside the verified direct destinations.
        fixture = Fixture(*caller)
        fixture.call(10, "helper", "4883ec28 e800000000 4883c428 c3")
        sec = fixture.exports["helper"][0].section
        info = bytes.fromhex("01040100 04420000")
        sec.frames[0] = (sec.size, Section(sec.path, 2, ".xdata", READ, len(info), info), 0)
        sec.relocs[5] = (4, Symbol("receiver", None, 0, 2, True))
        other = Section(Path("receiver.obj"), 1, ".text", EXECUTE|READ, 1, b"\xc3")
        other.symbols = [Symbol("receiver", other, 0, 2, True)]
        fixture.exports["receiver"] = other.symbols
        with self.assertRaisesRegex(ValueError, "unverified recovery callees.*receiver"):
            fixture.derive()
