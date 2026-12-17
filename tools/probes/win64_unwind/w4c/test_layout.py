"""Small paired controls for Linux layout replay. No compiler or PE execution."""
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parent))
import layout
from w1a_binary import COMDAT, EXECUTE, READ, WRITE, Image, PublicMap, Section, Symbol


class Mapping(unittest.TestCase):
    def setUp(self):
        # push rbx; call sibling; pop rbx; ret. The input REL32 addend is zero.
        path = Path("0000.obj")
        self.code = Section(path,1,".text",EXECUTE|READ,9,b"\x53\xe8"+bytes(4)+b"\x5b\xc3\xc3")
        self.frame = Section(path,2,".xdata",READ,8,bytes.fromhex("0101010001300000"))
        self.main = Symbol("probe",self.code,0,2,True)
        self.sibling = Symbol("internal",self.code,8,3,True)
        self.code.symbols = [self.main,self.sibling]
        self.code.frames[0] = (8,self.frame,0)
        self.code.relocs[2] = (4,self.sibling)
        self.image = Image.__new__(Image)
        self.image.frames = {4096:(4104,8192,12288)}
        self.text = Section(path,1,".text",EXECUTE|READ,9,
                            b"\x53\xe8"+struct.pack("<i",2)+b"\x5b\xc3\xc3",4096)
        self.image.sections = {1:self.text,2:Section(path,2,".rdata",READ,8,self.frame.data,8192)}
        self.public = PublicMap.__new__(PublicMap)
        self.public.image = self.image
        self.public.rows = {"probe":[(1,0,4096,"f   _main.o3.obj")]}
        self.assertEqual(self.bind()["relocations"],1)

    def bind(self):
        base = layout._placed(self.image,self.public,self.code,"_main.o3.obj")
        return layout._body(self.public,{self.code:base},self.main)

    def test_stale_or_redirected_code(self):
        for pos,why in ((0,"changed linked code"),(2,"code relocation")):
            raw = bytearray(self.text.data)
            raw[pos] ^= 1
            with patch.object(self.text,"data",bytes(raw)),self.assertRaisesRegex(ValueError,why):
                self.bind()
        self.public.rows["probe"] = [(1,0,4096,"f   other.obj")]
        with self.assertRaisesRegex(ValueError,"map owner"):
            self.bind()

    def test_unwind_and_runtime_extents(self):
        self.image.frames = {4096:(4103,8192,12288)}
        with self.assertRaisesRegex(ValueError,"linked unwind"):
            self.bind()
        self.image.frames = {4096:(4104,8192,12288)}
        self.image.sections[2].data = self.frame.data[:5]+b"\x50\0\0"
        with self.assertRaisesRegex(ValueError,"linked unwind"):
            self.bind()

    def test_private_data_consistency(self):
        sec = Section(Path("0000.obj"),3,".rdata",READ,4,self.frame.data[:4])
        symbol = Symbol("constant",sec,0,3,False)
        bases = {}
        layout._reference(self.public,bases,symbol,8192)
        with self.assertRaisesRegex(ValueError,"inconsistent data"):
            layout._reference(self.public,bases,symbol,8196)
        with self.assertRaisesRegex(ValueError,"changed literal"):
            layout._reference(self.public,{},symbol,8196)


class ConsumerTargets(unittest.TestCase):
    def mapped(self, before, after, offset, source, linked, relocs):
        p = Path("0000.obj")
        field = len(before)
        body = before + struct.pack("<i", offset) + after
        code = Section(p,1,".text",READ|EXECUTE,len(body),body)
        table = Section(p,2,".rdata",READ,len(source),source)
        sym = Symbol("probe_fp16_to_f32",code,0,2,True)
        code.symbols = [sym]
        code.relocs[field] = (4,Symbol(".rdata",table,0,3,False))
        table.relocs = {at:(4,sym) for at in relocs}
        image = Image.__new__(Image)
        image.frames = {}
        text = before + struct.pack("<i", 4096+offset-field-4) + after
        image.sections = {1:Section(p,1,".text",READ|EXECUTE,len(text),text,4096),
                          2:Section(p,2,".rdata",READ,len(linked),linked,8192)}
        public = PublicMap.__new__(PublicMap)
        public.image = image
        return layout._body(public,{code:4096},sym)

    def switch(self, *, offset=0, targets=(23,24), observed=None):
        # cmp ecx,1; ja default; mov eax,ecx; lea r10,[rip+table];
        # movsxd rax,[r10+4*rax]; add rax,r10; jmp rax; three ret sites.
        before = bytes.fromhex("83f901 7714 89c8 4c8d15")
        after = bytes.fromhex("49630482 4c01d0 ffe0 c3 c3 c3")
        source = bytes(offset)+struct.pack("<ii",targets[0]+4,targets[1]+8)
        actual = observed or targets
        linked = bytes(offset)+struct.pack("<ii",*(x-4096-offset for x in actual))
        return self.mapped(before,after,offset,source,linked,[offset,offset+4])

    def test_moved_and_redirected_dispatch_table(self):
        original = self.switch()
        self.assertEqual(original["data"][0]["targets"],[23,24])
        self.assertEqual(original["shape"],self.switch(offset=4)["shape"])
        self.assertNotEqual(original["shape"],self.switch(targets=(24,23))["shape"])
        with self.assertRaisesRegex(ValueError,"linked table destination"):
            self.switch(observed=(24,23))

    def test_literal_next_to_relocations(self):
        # movzx eax,word ptr [rip+literal]; ret. The section also has a REL32.
        def read(offset, word, actual=None):
            return self.mapped(bytes.fromhex("0fb705"),b"\xc3",offset,bytes(offset)+word,
                               bytes(offset)+(actual or word),[0])
        baseline = read(4,b"ab")["shape"]
        self.assertEqual(baseline,read(8,b"ab")["shape"])
        self.assertNotEqual(baseline,read(8,b"cd")["shape"])
        with self.assertRaisesRegex(ValueError,"changed linked literal"):
            read(4,b"ab",b"cd")
        with self.assertRaisesRegex(ValueError,"relocated literal"):
            read(3,b"ab")

    def test_only_reviewed_stdio_comdats(self):
        p = Path("w1a_check.obj")
        names = ("w1a_start","fprintf","__local_stdio_printf_options")
        code = [Section(p,i,".text",READ|EXECUTE,16,bytes(16)) for i in (1,2,3)]
        for sec,name in zip(code,names):
            sec.symbols = [Symbol(name,sec,0,2,True)]
            if sec.index > 1:
                sec.flags |= COMDAT
                sec.selection = 2
        data = Section(p,4,".bss",READ|WRITE,8,b"")
        code[0].relocs[1] = (4,code[1].symbols[0])
        code[1].relocs[1] = (4,code[2].symbols[0])
        code[1].relocs[9] = (4,Symbol("__imp___stdio_common_vfprintf",None,0,2,False))
        code[2].relocs[3] = (4,Symbol(names[2]+"._OptionsStorage",data,0,3,False))
        self.assertEqual(layout.stdio_sections(code),dict(zip(names,code)))
        with patch.object(code[1],"selection",1),self.assertRaisesRegex(ValueError,"COMDAT"):
            layout.stdio_sections(code)
        with patch.object(code[1].symbols[0],"section",code[2]),self.assertRaisesRegex(ValueError,"owner"):
            layout.stdio_sections(code)
        del code[1].relocs[9]
        with self.assertRaisesRegex(ValueError,"stdio references"):
            layout.stdio_sections(code)


class Replay(unittest.TestCase):
    def test_actual_response_bytes_and_driver(self):
        with tempfile.TemporaryDirectory() as tmp:
            rsp = Path(tmp)/"0000.rsp"
            link = dict(driver=r"C:\VS Tools\cl.exe",cwd=r"D:\build",
                        responses=[dict(path=r"D:\build\linker_args.txt")],
                        args=["/nologo","_main.o3.obj","/link","/MAP:file path"])
            line = '"'+link["driver"]+'" /nologo @linker_args.txt'
            rsp.write_bytes('_main.o3.obj /link "/MAP:file path"'.encode("utf-16"))
            layout._driver(line,link,[rsp])
            for bad in (line+"\n"+line,line.replace("args","bad"),line+" /FORCE"):
                with self.assertRaises(ValueError):
                    layout._driver(bad,link,[rsp])
            rsp.write_bytes(b"other.obj /link /MAP:other")
            with self.assertRaisesRegex(ValueError,"verbose link order"):
                layout._driver(line,link,[rsp])

    def test_complete_matrix_and_consumer_correspondence(self):
        self.assertEqual(len(layout.TARGETS),67)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for mode in layout.MODES:
                for role in layout.ROLES:
                    (root/role/mode).mkdir(parents=True)

            def fixture(folder,role,mode,stack,*,baseline):
                self.assertIs(baseline,False)
                bodies = {k:dict(shape=k) for k in layout.TARGETS}
                if role=="startup" and mode=="M3" and stack.get("changed"):
                    bodies["probe_fp16_add"]["shape"]="different"
                cwd = "D:/"+(role if not stack.get("shared") else "")+"/"+mode+"/cache/probe"
                return dict(cwd=cwd,library_files=[]),dict(bodies=bodies)

            with patch.object(layout,"_capture",side_effect=fixture):
                results = layout.verify(root,stack={})
                self.assertEqual(len(results["images"]),14)
                self.assertIs(results["executed"],False)
                with self.assertRaisesRegex(ValueError,"consumer difference"):
                    layout.verify(root,stack={"changed":True})
                with self.assertRaisesRegex(ValueError,"reused Crystal cache"):
                    layout.verify(root,stack={"shared":True})
            (root/"startup"/"M3").rmdir()
            with self.assertRaisesRegex(ValueError,"seven modes"):
                layout.verify(root,stack={})
