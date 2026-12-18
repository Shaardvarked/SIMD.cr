"""Guard replay controls with synthetic process records. No images are launched."""
from pathlib import Path
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parent))
import cpu
import guards as g
from test_cpu import FULL


class GuardReplay(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.cpu = cpu.inventory("GenuineIntel",12,FULL.copy())
        self.image = r"D:\work\guards.exe"
        cmd = [r"C:\bin\crystal.exe","build","tools/probes/win64_unwind/w4c/guards.cr",
               "--release","--no-debug","--link-flags","/Brepro","-o",self.image]
        self.launches = ["a"*64,"b"*64]
        fake = self.root/"guards.exe"
        fake.write_bytes(b"fixture")
        self.enterContext(patch.object(g,"Image",side_effect=lambda p:SimpleNamespace(data=p.read_bytes())))
        self.manifest = g._identity(cmd,g.digest(fake.read_bytes()),self.launches,self.cpu)
        self.write("manifest",self.manifest)
        self.start = self.child("start",23,101)
        self.write("start",self.start)
        self.write("end",self.child("end",24,102))
        results = g.verify(self.root,self.cpu)
        self.assertEqual([r["fault"] for r in results["calibrations"]],[4095,8192])

    def write(self, name, value):
        (self.root/(name+".json")).write_bytes(g.encode(value))

    def child(self, direction, pid, creation):
        start = direction=="start"
        eol = "\r\n" if start else "\n"
        token = self.launches[0 if start else 1]
        raw = "1970169159,1231384169,1818588270,12,"+",".join(map(str,FULL))
        content = f"W4GUARD1\t{raw}\t-\tfalse\t{pid}\t{creation}\twin32\t{token}"+eol
        address = "4096\t4095" if start else "8192\t8192"
        content += f"CALIBRATE\t{direction}\tread\t{address}"+eol
        return dict(command=[self.image,"--calibrate-"+direction],pid=pid,creation=creation,
                    exit=86,timeout=False,stdout=content.encode().hex(),stderr="")

    def test_commission_checks_runtime_without_launch_or_publication_of_dlls(self):
        def build(image,sources):
            self.assertEqual(sources,g._sources())
            image.write_bytes(b"guard-only")
            (image.parent/"gc.dll").write_bytes(b"private")
        with patch.object(g,"_build",side_effect=build), patch.object(g,"_runtime") as runtime, \
                patch.object(g,"_launch",side_effect=AssertionError("guard execution")):
            dest = self.root/"commission"
            g.commission(dest)
            runtime.assert_called_once()
            self.assertEqual(list(dest.iterdir()),[dest/g.BINARY])
            self.assertEqual((dest/g.BINARY).read_bytes(),b"guard-only")
            runtime.side_effect = ValueError("runtime drift")
            with self.assertRaisesRegex(ValueError,"runtime drift"):
                g.commission(self.root/"other")
            self.assertEqual(list((self.root/"other").iterdir()),[])

    def test_guard_runtime(self):
        image = self.root/"runtime"/g.BINARY
        image.parent.mkdir()
        image.write_bytes(b"observer")
        runtime = {name:g.digest(name.encode()) for name in ("gc.dll","iconv-2.dll")}
        for name in runtime:
            (image.parent/name).write_bytes(name.encode())
        with patch.object(g.json, "loads", return_value={"guard_runtime":runtime}):
            self.assertEqual(g._runtime(image),runtime)
            (image.parent/"gc.dll").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "guard runtime drift"):
                g._runtime(image)
            (image.parent/"unexpected").touch()
            with self.assertRaisesRegex(ValueError, "guard runtime file set"):
                g._runtime(image)

    def test_nonmatching_read_violations(self):
        raw = bytes.fromhex(self.start["stdout"])
        for a,b in [(b"start",b"end"),(b"read",b"write"),(b"4095",b"4096"),
                    (b"4096\t4095",b"4097\t4096"),(b"win32",b"linux"),
                    (b"false",b"true"),(b",12,",b",13,"),(b"1970169159",b"0"),
                    (b"a"*64,b"b"*64),(b"\t23\t",b"\t24\t"),(b"\t101\t",b"\t102\t"),
                    (b"4095\r\n",b"4095\r\nother\r\n")]:
            self.assertIn(a,raw)
            self.write("start",dict(self.start,stdout=raw.replace(a,b).hex()))
            with self.assertRaises(ValueError):
                g.verify(self.root,self.cpu)

    def test_supervisor(self):
        for change in (dict(exit=0),dict(exit=0xc0000005),dict(exit=86.0),dict(stderr="00"),
                       dict(timeout=True),dict(pid=24),dict(creation=102),dict(command=[self.image])):
            self.write("start",dict(self.start,**change))
            with self.assertRaises(ValueError):
                g.verify(self.root,self.cpu)
        self.write("start",self.start)
        self.write("end",self.child("end",23,102))
        g.verify(self.root,self.cpu)  # PID reuse in a later allocation
        for older in (101,100):
            self.write("end",self.child("end",23,older))
            with self.assertRaisesRegex(ValueError,"reused guard process"):
                g.verify(self.root,self.cpu)

    def test_build_and_assignment(self):
        for change in (dict(compiler="c"*64),dict(sources={}),dict(trace=True),
                       dict(launches=["a"*64]*2),dict(boundaries=["start","start"]),
                       dict(command=self.manifest["command"][:-1]+["other.exe"])):
            self.write("manifest",dict(self.manifest,**change))
            with self.assertRaises(ValueError):
                g.verify(self.root,self.cpu)
        self.write("manifest",self.manifest)
        with self.assertRaisesRegex(ValueError,"build identity"):
            g.verify(self.root,cpu.inventory("GenuineIntel",13,FULL.copy()))
        (self.root/"guards.exe").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError,"build identity"):
            g.verify(self.root,self.cpu)
        (self.root/"extra").write_bytes(b"unexpected")
        with self.assertRaisesRegex(ValueError,"file set"):
            g.verify(self.root,self.cpu)
