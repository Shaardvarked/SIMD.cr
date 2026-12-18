"""Exercise the collecting branch and replay using synthetic seals and inert child processes."""
import os
from pathlib import Path
import struct
from subprocess import TimeoutExpired
import sys
import tempfile
import unittest
from unittest.mock import call, patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import baseline_observe as supervisor
import baseline_abi as abi
import direct
import live_image
import recovery_plan
from inventory import decode, digest, encode
from prerequisites import _seal
from recovery_wire import header, wire
from test_live_image import fixture
from test_state_walk import Fixture
from w1c_frames import RESPONSE


class Collection(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = root = Path(tmp.name)
        self.prepared, self.runtime = root/"sealed", root/"run"
        folder = self.prepared/"S1"
        folder.mkdir(parents=True)
        self.runtime.mkdir()
        image = root/"startup/S1/probe.exe"
        image.parent.mkdir(parents=True)
        image.write_bytes(b"inert test image")
        self.sha = digest(image.read_bytes())
        self.enterContext(patch.dict(os.environ, GITHUB_OUTPUT=str(root/"outputs")))

        # One object, one ABI case with all four seed/rounding combinations.
        key = "a"*64
        self.case = case = dict(op="bf16_mul", name="mul", fixture="unit", length=8,
                                alias=1, mask=None, host="wide", target=None, rem=0)
        target = dict(op=case["op"], name=case["name"], args=[0]*4, driver_widths=[2,2,2,0],
                      symbol="body", required=1, cases=[list(case.values())[2:]])
        data = dict(identity="baseline/H1/23/S1", targets={key:target}, case_fields=list(case)[2:])
        self.enterContext(patch.object(abi,"inputs",return_value=data))
        scope = {}
        for seed in (0,1):
            for csr in abi.CSRS:
                coords = dict(object=key, indices=[0], repetitions=16, seed=[seed,csr],
                              delegate=None, layouts=_seal([_seal(abi.layout(case))]))
                scope[f"direct-{seed}-{csr}"] = dict(
                    key=["baseline","H1","S1","half_float","mul","wide","direct_abi","unit"],
                    mask=None, needs=[], count=1, coordinates=coords)
        self.scopes = {"S1":scope}
        self.assignment = dict(features=[[None,9,9],["all",9,0]], modes={"S1":dict(assigned=list(scope))})
        obj = dict(Fixture("c3").derive(),key=key)
        proof = dict(runtime=dict(fixture(),image=self.sha), image=self.sha, mode="S1",
                     assignment=digest(encode(self.assignment)), objects={"body":obj},live=[[4096,"code","c3"]])
        batches = {k:recovery_plan.requests(proof["objects"],digest(k.encode()))
                   for k in ("calibration","legacy","recovery")}
        self.enterContext(patch.object(supervisor,"load_batches",return_value=(proof,batches)))
        for k,batch in batches.items():
            (folder/(k+".bin")).write_bytes(wire(proof,batch))
        row = dict(image=self.sha,seal="b"*64)
        programs = supervisor.prepare(self.prepared,{"S1":row},root,self.scopes,self.assignment)
        self.plan = dict(programs=programs,images=dict(modes={"S1":row}),public=dict(runtime={}))
        self.requests = list(supervisor.program(folder,"S1",row,root,scope,self.assignment))
        self.calls = []
        self.fail = None

    def _direct(self,detail):
        cases,(index,csr) = detail
        self.assertEqual(cases,[(0,self.case)])
        scheme = abi.layout(self.case)
        result = bytearray(struct.pack("<II",0,0))
        for i in range(32):
            raw = direct.expected("base",index,csr,i//2,i%2)
            struct.pack_into("<Q",raw,576,0x2000)
            result += raw
        for i in range(16):
            ptrs = [0x200000+i*65536+k*8192+(i%2)*2 for k in scheme["alias_ids"]]
            result += struct.pack("<4Q",*ptrs,0)
            for cell in scheme["cells"].values():
                result += bytes.fromhex(cell["after"])
        return result

    def _child(self,argv,*,cwd,env,**pipes):
        child,request,proof,detail = self.requests[len(self.calls)]
        phase = child["phase"]
        self.assertEqual(Path(argv[0]),(self.runtime/"S1.exe").resolve())
        flag = ("","--check-controls","--check-frames","--check-initialization","--check-direct")[phase]
        self.assertEqual(argv[1:], [flag]+([self.sha] if phase>=3 else []))
        self.assertEqual(env.get("SIMD_DISABLE_FEATURES"),child["mask"])
        self.assertEqual(env.get("SIMD_TRACE_DISPATCH"),"1" if child["trace"] else None)
        self.calls.append(child["key"])
        token = env["W4_BASELINE_LAUNCH"]
        base = 0x140000000
        pid = 30+len(self.calls)
        raw = supervisor.IDENTITY.pack(pid,phase,45,base,token.encode())
        if phase <= 2:
            raw += header(proof,detail)
            raw += b"".join(RESPONSE.pack(k,v,v) for k,v in detail.expected.items())
        else:
            def live(at):
                words = struct.unpack_from("<9I",request)
                target = base+words[6] if child["trace"] else 0
                return live_image.REPLY.pack(words[0],at,9,9,*words[1:7],base,target,0,
                                             request[36:68],request[68:228],request[228:292])
            raw += live(1)+(self._direct(detail) if phase==4 else b"")+live(2)
        fail = self.fail == child["key"]
        class Child:
            returncode = 46 if fail else 0
            def __enter__(proc):
                proc.pid = pid
                return proc
            def __exit__(proc,*args):
                pass
            def communicate(proc,packet,timeout):
                self.assertEqual(packet,request)
                return raw,b""
        return Child()

    def observe(self,collect):
        args = dict(runtime=self.runtime,layouts=self.base) if collect else {}
        with patch.object(supervisor.sys,"platform","win32"), \
             patch.object(supervisor,"creation_time",return_value=45), \
             patch.object(supervisor.subprocess,"Popen",side_effect=self._child):
            return supervisor.observe(self.base/"results",self.prepared,self.plan,self.base,
                                      self.scopes,self.assignment,host_mask=0,**args)

    def test_all_phases_collect_then_replay(self):
        result = self.observe(True)
        self.assertEqual(result["modes"]["S1"]["calls"],64)
        self.assertEqual(result["modes"]["S1"]["launches"],11)
        self.assertEqual(result,self.observe(False))
        self.assertEqual(self.calls,[row[0]["key"] for row in self.requests])
        path = self.base/"results/S1/recovery/stream.gz"
        path.write_bytes(path.read_bytes()[:-1])
        with self.assertRaisesRegex(ValueError,"short stream"):
            self.observe(False)

    def test_preserve_first_native_error(self):
        self.fail = "plain"
        with self.assertRaisesRegex(ValueError,"plain failed, exit 46"):
            self.observe(True)
        self.assertEqual(self.calls,["legacy","legacy-masked","calibration","calibration-masked","plain"])
        receipt = decode((self.base/"results/S1/plain/process.json").read_bytes())
        self.assertEqual(receipt["status"],46)

    def _failing_first_child(self):
        popen = self.enterContext(patch.object(self,"_child"))
        self.addCleanup(popen.assert_called_once)
        proc = popen.return_value.__enter__.return_value
        proc.pid, proc.returncode = 31, 0
        return proc, self.base/"results/S1/legacy"

    def test_timeout_kills_drains_and_preserves_diagnostics(self):
        proc, folder = self._failing_first_child()
        expired = TimeoutExpired("S1.exe",180)
        proc.communicate.side_effect = [expired,(b"partial output",b"partial error")]
        with self.assertRaises(TimeoutExpired) as caught:
            self.observe(True)
        self.assertIs(caught.exception,expired)
        self.assertEqual(proc.method_calls,[
            call.communicate(self.requests[0][1],timeout=180),call.kill(),call.communicate()])
        self.assertEqual({p.name for p in folder.iterdir()},{"timeout.bin","error.bin"})
        self.assertEqual((folder/"timeout.bin").read_bytes(),b"partial output")
        self.assertEqual((folder/"error.bin").read_bytes(),b"partial error")

    def test_stderr_with_zero_exit_stops_collection(self):
        proc, folder = self._failing_first_child()
        proc.communicate.return_value = b"output",b"warning"
        with self.assertRaisesRegex(ValueError,"legacy failed, exit 0"):
            self.observe(True)
        receipt = decode((folder/"process.json").read_bytes())
        self.assertEqual(receipt["status"],0)
        self.assertEqual(receipt["error"],digest(b"warning"))
        self.assertEqual((folder/"error.bin").read_bytes(),b"warning")

    def test_truncated_child_reply_rejected_even_with_intact_archive(self):
        proc, folder = self._failing_first_child()
        short = bytes(supervisor.IDENTITY.size-1)
        proc.communicate.return_value = short,b""
        with self.assertRaisesRegex(ValueError,"short process record"):
            self.observe(True)
        receipt, raw = supervisor.read(folder)
        self.assertEqual(raw,short)
        self.assertEqual(receipt["output"],digest(short))
