"""Portable controls for the baseline Slice, guard and trace supervisor."""
import gzip
from pathlib import Path, PureWindowsPath
from tempfile import TemporaryDirectory
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import public_process as process
import public_capture as capture
import public_observer as observer
from inventory import cpu, digest, encode
from test_cpu import FULL


CPU = cpu.inventory("GenuineIntel", 12, FULL)
TABLE = {"routes": {op: [] for op in observer.OPS}}
TABLE["routes"]["FP16.add"] = [["avx512fp16",4,32,observer.bits("AVX2 AVX512 AVX512FP16")]]
TOKEN = "9"*64


def header(mask=None, trace=False, token=TOKEN):
    hardware, live = observer.features(CPU,mask)
    raw = ",".join(map(str,[0x756e6547,0x49656e69,0x6c65746e,12,*FULL]))
    return f"W4PUBLIC2\t{raw}\t{hardware}\t{live}\t{mask or '-'}\t{str(trace).lower()}\t7\t234\twin32\t{token}\n"


def grade(kind, data, *, mask=None, trace=False, status=0, err="", cases=()):
    return observer.evaluate(TABLE, cases, (kind,mask,trace), data, err,
                             pid=7, creation=234, cpu=CPU, launch=TOKEN, status=status)


class PublicTests(unittest.TestCase):
    def test_full_assignment_and_selection(self):
        runs = list(observer.assigned_runs())
        self.assertEqual(len(set(runs)),68)
        self.assertEqual(len(process._cases()),32976)
        self.assertEqual(len(process._input().splitlines()),32976)
        self.assertEqual(sum(len(r) for r in observer.validation_ids().values()),644)
        routes = process._intervals(TABLE,CPU)
        self.assertIn(("FP16.add","Auto",32,229,"avx512fp16"),routes[None,False])
        self.assertIn(("FP16.add","Auto",32,229,"scalar"),routes["avx512fp16",False])
        with self.assertRaisesRegex(ValueError,"incomplete public schedule"):
            process._schedule({},routes)

    def test_calibration_direction_exit_and_identity(self):
        good = header()+"CALIBRATE\tstart\tread\t4096\t4095\n"
        self.assertEqual(grade("calibrate-start",good,status=86)["fault"],4095)
        for bad in (good.replace("4095","4096"),good.replace("start","end"),good.replace("read","write"),
                    good.replace(TOKEN,"a"*64),good.replace("234\twin32","235\twin32"),
                    good.replace("win32","linux"),good.replace("\t7\t","\t8\t")):
            with self.assertRaises(ValueError):
                grade("calibrate-start",bad,status=86)
        with self.assertRaises(ValueError):
            grade("calibrate-start",good)

    def test_guard_mask_and_expected_calls(self):
        good = header("all")+"PASS end 8208 guarded calls\n"
        self.assertEqual(grade("guard-end",good,mask="all")["records"],8208)
        for bad in (good.replace("8208","8207"),good.replace("end","start"),good.replace("all","avx2")):
            with self.assertRaises(ValueError):
                grade("guard-end",bad,mask="all")

    def test_validation_alias_bytes(self):
        rows = list(observer.validation_rows())
        data = header()+"\n".join(rows)+"\nPASS 18 roots 644 slice checks\n"
        self.assertEqual(grade("validation-list",data)["records"],644)
        aliases = [line for line in rows if line.count("\t") == 3]
        self.assertEqual(len(aliases),24)
        for line in aliases:
            op,key,before,after = line.split("\t")
            n = int(key.split(":",1)[0])
            self.assertIn(n,(8,44))
            self.assertEqual(before,"0040"*n)
            want = {"FP16.mul":"0044","BF16.mul":"8040","FP16.div":"003c","BF16.div":"803f"}
            self.assertEqual(after,want[op]*n)
            # Skip one store, even if the event and all 644 IDs remain intact.
            changed = line[:-4]+before[-4:]
            with self.subTest(op=op,key=key), self.assertRaisesRegex(ValueError,"validation observer"):
                grade("validation-list",data.replace(line,changed))
        with self.assertRaisesRegex(ValueError,"observer header"):
            grade("validation-list",data.replace("W4PUBLIC2","W4PUBLIC1"))

    def test_trace_sink_and_matrix(self):
        data = header(trace=True)
        line = "simd: FP16.add n=44 backend=Auto ran=avx512fp16 done=-"
        grade("stderr", data+"END\n", trace=True, err=line+"\n")
        with self.assertRaises(ValueError):
            grade("stderr", data+"END\n", trace=True, err="")
        cases = [("FP16.add","Auto",44),("FP16.add","SVE",0)]
        good = data+f"FP16.add\tAuto\t44\tok\t{line}\nFP16.add\tSVE\t0\treject\t-\nEND\n"
        self.assertEqual(grade("matrix",good,trace=True,cases=cases)["records"],2)
        for bad in (good.replace("avx512fp16","scalar"), good.replace("reject","empty"),
                    good.replace("END\n",""), good.replace("44","45")):
            with self.assertRaises(ValueError):
                grade("matrix",bad,trace=True,cases=cases)

    def test_review_pins_and_missing_authorization(self):
        assignment = dict(role="public")
        layout = dict(assignment=digest(encode(assignment)),images={"S1":"1"*64})
        pins = dict(prepared="path",assignment=layout["assignment"],seal=digest(encode(layout)))
        with patch.object(process,"observer_layout",return_value=layout):
            self.assertEqual(process._admit(None,assignment,pins),layout)
            for bad in (None, {}, dict(pins,seal="a"*64), dict(pins,assignment="b"*64)):
                with self.assertRaises(ValueError):
                    process._admit(None,assignment,bad)
        with patch.object(process,"_assignment",return_value=(assignment,TABLE)):
            with self.assertRaisesRegex(ValueError,"missing reviewed"):
                process.collect(None,None,None)

    def test_portable_capture_replay_and_restamped_fault(self):
        # Synthetic transport. The native child is replaced only in this test.
        def launch(exe,spec,token,packet):
            raw = (header(token=token)+"CALIBRATE\tend\tread\t4096\t4096\n").encode()
            return dict(command=[str(exe),"--calibrate-end"],stdin=digest(packet),pid=7,creation=234,
                        status=86,timeout=False,stdout=digest(raw),stderr=""),raw
        spec = dict(kind="calibrate-end",arguments=["--calibrate-end"],mask=None,trace=False,
                    records=1,expected={"uid":"abc"})
        assignment = dict(modes={"M2":dict(launches=[spec])},stdin=digest(b""),held=["work"])
        layout = dict(images={"M2":"2"*64},assignment=digest(encode(assignment)))
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            (out/"layouts").mkdir()
            args = out,layout,assignment,TABLE,CPU,[],b""
            with patch.object(capture,"_launch",side_effect=launch), patch.object(capture,"_matches",return_value=True):
                summary = capture.execute(*args,prepared=PureWindowsPath("C:/observer"))
            self.assertEqual(summary,capture.execute(*args))
            self.assertFalse(summary["qualification_credit"])
            prefix = out/"M2/00-calibrate-end"
            receipt = capture.decode(prefix.with_suffix(".json").read_bytes())
            data = prefix.with_suffix(".gz")
            raw = gzip.decompress(data.read_bytes()).replace(b"\t4096\n",b"\t4095\n")
            data.write_bytes(gzip.compress(raw))
            prefix.with_suffix(".json").write_bytes(encode(dict(receipt,stdout=digest(raw))))
            with self.assertRaisesRegex(ValueError,"guard calibration address"):
                capture.execute(*args)

    def test_image_checked_around_each_launch(self):
        spec = dict(kind="calibrate-end",arguments=["--calibrate-end"],mask=None,trace=False,
                    records=1,expected={"uid":"abc"})
        assignment = dict(modes={"M2":dict(launches=[spec])},stdin=digest(b""),held=[])
        layout = dict(images={"M2":digest(b"reviewed")},assignment=digest(encode(assignment)))
        for when in ("before","during"):
            with self.subTest(when=when), TemporaryDirectory() as tmp:
                root = Path(tmp)
                exe = root/"M2/public.exe"
                exe.parent.mkdir()
                exe.write_bytes(b"reviewed" if when == "during" else b"changed")
                out = root/"out"
                out.mkdir()
                def change(path,spec,token,packet):
                    self.assertEqual(path,exe)
                    raw = (header(token=token)+"CALIBRATE\tend\tread\t4096\t4096\n").encode()
                    path.write_bytes(b"changed")
                    return dict(command=[str(path),"--calibrate-end"],stdin=digest(packet),pid=7,creation=234,
                                status=86,timeout=False,stdout=digest(raw),stderr=""),raw
                with patch.object(capture,"_seal",return_value=("1"*64,root)), \
                     patch.object(capture,"_launch",side_effect=change) as run, \
                     self.assertRaisesRegex(ValueError,"public image changed "+when):
                    capture.execute(out,layout,assignment,TABLE,CPU,[],b"",prepared=root)
                self.assertEqual(run.call_count,int(when=="during"))
                self.assertEqual((out/"M2/00-calibrate-end.gz").exists(),when=="during")
