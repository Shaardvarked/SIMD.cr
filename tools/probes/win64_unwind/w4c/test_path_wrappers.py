"""Paired controls for the linked path observer. Never load or execute an image."""
from pathlib import Path
from struct import pack
import sys
import unittest

import iced_x86 as ix

sys.path.insert(0,str(Path(__file__).resolve().parent))
import path_wrappers as wrappers
from w1a_binary import EXECUTE, READ, Image, Section


def image(raw, data, rva=8192):
    pe = Image.__new__(Image)
    pe.base = 0x140000000
    pe.sections = {1:Section(Path(),1,".text",READ|EXECUTE,len(raw),raw,4096),
                   2:Section(Path(),2,".rdata",READ,len(data),data,rva)}
    return pe


def pair(marked, *, extra=0, landing=0, constant=b"abcd", opcode=0x8b, literal=0):
    # Growth in the first kernel moves the helper and second kernel together.
    growth = 32 if marked else 0
    rdata = 12288 if marked else 8192
    call = b"\xe8"+pack("<i",48+growth-5+landing)
    load = bytes([opcode,5])+pack("<i",rdata-4096-11+literal)
    raw = (call+load).ljust(16,b"\x90")+bytes(16+growth)+b"\xc3"+b"\x90"*(15+extra)+bytes(16)
    kernels = dict(a=dict(start=4112,end=4128+growth),b=dict(start=4144+growth,end=4160+growth))
    return image(raw,constant*2,rdata),dict(kernels=kernels)


class Wrappers(unittest.TestCase):
    def test_address_only_crystal_string(self):
        literal = pack("<III",1,22,22)+b"GetProcessTimes failed\0"
        def project(left,right):
            a,l = pair(False,opcode=0x8d,constant=left)
            b,r = pair(True,opcode=0x8d,constant=right)
            move = wrappers._Projection(a,b,dict(plain=l,companion=r))
            return wrappers._project_code(a,b,move,{},{})
        self.assertEqual(project(literal,literal)["string_addresses"],1)
        for index in (0,4,8,12,len(literal)-1):
            other = bytearray(literal)
            other[index] ^= 1
            for left,right in ((literal,other),(other,literal)):
                with self.subTest(index=index),self.assertRaisesRegex(ValueError,"observer string"):
                    project(left,right)

    def test_relocated_callees_and_literal(self):
        def verify(**changes):
            a,l = pair(False)
            b,r = pair(True,**changes)
            move = wrappers._Projection(a,b,dict(plain=l,companion=r))
            return wrappers._project_code(a,b,move,{},{})
        self.assertEqual(verify()["literal_reads"],1)
        for change,reason in ((dict(landing=1),"code or destination"),(dict(opcode=3),"code or destination"),
                              (dict(literal=4),"code or destination"),(dict(constant=b"efgh"),"literal"),
                              (dict(extra=1),"unexpected code growth")):
            with self.subTest(change=change),self.assertRaisesRegex(ValueError,reason):
                verify(**change)

    def test_switch_keeps_each_ordered_label(self):
        raw = bytes.fromhex("83fb07 770f 89d8 488d0d")+pack("<i",4096-14)+bytes.fromhex("48630481 4801c8 ffe0")
        ops = list(ix.Decoder(64,raw,ip=4096))
        labels = (4,4,6,9,11,0,1,2)
        def table(entries):
            return image(raw,pack("<8i",*(i-4096 for i in entries)))
        def check(entries):
            return wrappers._switch(table(labels),table(entries),lambda x:x,ops,6)
        self.assertEqual(check(labels),[4096+i for i in labels])
        with self.assertRaisesRegex(ValueError,"changed path dispatch table"):
            check((4,6,4,*labels[3:]))

    def test_logger_follows_jump_and_rejects_crossed_path(self):
        # Two distinct begin/invoke calls, with the first end after the second.
        def call(pc,at):
            return b"\xe8"+pack("<i",at-pc-5)
        def bracket(jump):
            raw = (call(0,100)+call(5,200)+bytes((0xeb,jump))+call(12,100)+
                   call(17,200)+call(22,300)+call(27,300))
            wrappers._bracket({i.ip:i for i in ix.Decoder(64,raw)},100,200,300)
        bracket(15)
        for offset in (0,5,10):
            with self.subTest(offset=offset),self.assertRaisesRegex(ValueError,"call order"):
                bracket(offset)

    def test_wrapper_requires_reachable_landing(self):
        # A call physically present in a dead block cannot supply a site.
        def reach(offset):
            pe = image(bytes((0xeb,offset))+b"\xe8"+bytes(4)+b"\xc3",b"")
            pe.frames = {4096:(4104,0,0)}
            return set(wrappers._reachable(pe,pe,lambda x:x,4096)[0])
        self.assertEqual(reach(5),{4096,4103})
        self.assertEqual(reach(0),{4096,4098,4103})
        with self.assertRaisesRegex(ValueError,"off instruction boundary"):
            reach(1)
