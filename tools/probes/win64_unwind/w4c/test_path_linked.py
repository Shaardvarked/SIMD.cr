"""Offline PE mutations. The paired COFF reader has its own emission tests."""
from pathlib import Path
from struct import pack, pack_into
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parent))
import path_instrument as probe
import path_linked as linked
from w1a_binary import EXECUTE, READ, WRITE, Section, Symbol, i32


def fixture(folder, role):
    """Two private kernels, a call and a return. No static MAP entries."""
    obj = folder/(role+".obj")
    marked = role=="companion"
    def marker(i):
        return probe.HIT+pack("<I",i)+probe.RESTORE if marked else b""

    first = probe.LOG.ljust(64,b"\x90")+marker(1)
    call = first+b"\xe8"+bytes(4)+b"\xc3"
    code = call+marker(2)+b"\xc3"
    obj.write_bytes(code)
    text = Section(obj,1,".text",EXECUTE|READ,len(code),code)
    bss = Section(obj,2,".bss",WRITE|READ,28,b"")
    xdata = Section(obj,3,".xdata",READ,4,bytes.fromhex("01000000"))
    kernels = {"a":Symbol("a",text,64,3,True),"b":Symbol("b",text,len(call),3,True)}
    points = {1:Symbol("p",text,len(first),3,False),2:Symbol("q",text,len(code)-1,3,False)}
    text.symbols = [Symbol("w4_path_begin",text,0,2,False),Symbol("w4_path_end",text,29,2,False),
                    *kernels.values(),*points.values()]
    text.frames = {64:(len(call),xdata,0),len(call):(len(code),xdata,0)}
    storage = Symbol(".bss",bss,0,3,False)
    fields = [3,10,20,36,42,49]
    if marked:
        fields += [start+i for start in (64,len(call)) for i in (3,10,23,30,47,55,66)]
    data = bytearray(code)
    for at in fields:
        text.relocs[at] = (4,storage)
        pack_into("<i",data,at,0x3000-0x1000-at-4+i32(code,at))
    text.relocs[len(first)+1] = (4,kernels["b"])
    pack_into("<i",data,len(first)+1,1)

    image = bytearray(2048)
    image[:2] = b"MZ"
    pack_into("<I",image,60,64)
    pack_into("<4sHH12xH",image,64,b"PE\0\0",0x8664,3,240)
    pack_into("<H",image,88,0x20b)
    pack_into("<Q",image,88+24,0x140000000)
    pack_into("<I",image,88+56,0x4000)
    pack_into("<I",image,88+108,16)
    pack_into("<II",image,88+136,0x2000,24)
    for i,(name,flags) in enumerate(((b".text",EXECUTE),(b".rdata",0),(b".data",WRITE)),1):
        pack_into("<8sIIII12xI",image,328+40*(i-1),name,512,i*4096,512,i*512,flags|READ)
    image[512:512+len(data)] = data
    pack_into("<6I4s",image,1024,4160,4096+len(call),8216,4096+len(call),4096+len(code),8216,xdata.data)
    obj.with_suffix(".exe").write_bytes(image)
    obj.with_suffix(".map").write_text("Preferred load address is 140000000\n"
                                      " 0003:00000000 0000001cH .bss DATA\n"
                                      f" 0001:00000000 w4_path_begin 140001000 {obj.name}\n"
                                      f" 0001:0000001d w4_path_end 14000101d {obj.name}\n")
    return kernels,points,bss


class Linked(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.objects = {role:fixture(self.folder,role) for role in ("plain","companion")}
        markers = {str(i):dict(name=name,ordinary=0,instruction=70) for i,name in enumerate("ab",1)}
        self.mapping = dict(mode="S1",markers=markers,qualification_credit=False)
        for role in self.objects:
            self.mapping[role] = linked.digest((self.folder/(role+".obj")).read_bytes())

    def verify(self):
        with patch.object(probe,"_map",side_effect=lambda p,names:self.objects[p.stem]):
            return linked.verify(self.folder,self.mapping)

    def test_private_targets_and_mutations(self):
        report = self.verify()
        self.assertFalse(report["qualification_credit"])
        self.assertFalse(report["executed"])
        for role in report["roles"].values():
            self.assertEqual((role["delegates"],role["storage"]),(1,0x3000))
        self.assertEqual(report["roles"]["plain"]["kernels"]["b"]["markers"],0)
        self.assertEqual(report["roles"]["companion"]["kernels"]["b"]["markers"],1)
        for role,offset,reason in (
            ("plain",512,"linked path code"),("plain",512+65,"code relocation"),
            ("companion",512+64+3,"data relocation"),("companion",512+64+36,"linked path code"),
            ("companion",512+64+70+1,"code relocation"),("companion",512+3,"PE bounds"),
            ("companion",1024,"linked unwind"),("plain",1049,"linked unwind"),
            ("plain",1536,"buffer placement"),
        ):
            path = self.folder/(role+".exe")
            data = path.read_bytes()
            with self.subTest(role=role,offset=offset),self.assertRaisesRegex(ValueError,reason):
                path.write_bytes(data[:offset]+bytes([data[offset]^1])+data[offset+1:])
                self.verify()
            path.write_bytes(data)

    def test_stale_binding(self):
        path = self.folder/"plain.map"
        with patch.dict(self.mapping,plain="0"*64),self.assertRaisesRegex(ValueError,"stale path object"):
            self.verify()
        with patch.dict(self.mapping["markers"]["1"],instruction=71),self.assertRaisesRegex(ValueError,"path site"):
            self.verify()
        data = path.read_text()
        path.write_text(data.replace("0000001cH","0000001bH"))
        with self.assertRaisesRegex(ValueError,"BSS extent"):
            self.verify()
        path.write_text(data.replace("plain.obj","companion.obj"))
        with self.assertRaisesRegex(ValueError,"map owner"):
            self.verify()

    def test_missing_externals_require_explicit_forced_link(self):
        text = self.objects["plain"][0]["a"].section
        text.relocs[65] = (4,Symbol("missing",None,0,2,True))
        public = linked.PublicMap.__new__(linked.PublicMap)
        public.rows = {}
        raw = " 0000:00000000 missing 0000000000000000 <absolute>\r\n"
        self.assertEqual(linked._unresolved(raw,text,public,True),{"missing"})
        for data,allow in ((raw,False),("",True),("",False)):
            with self.assertRaisesRegex(ValueError,"unresolved"):
                linked._unresolved(data,text,public,allow)
