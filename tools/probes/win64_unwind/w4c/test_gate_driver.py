"""Negative twins for the Gate C supervision and admission boundaries."""
from pathlib import Path
import json
import struct
import sys
import tempfile
import unittest
from zipfile import ZipFile

sys.path.insert(0,str(Path(__file__).resolve().parent))
import baseline_abi as abi
import baseline_observe as observer
import baseline_plan as plan
import capture
import controls
import direct
import gate_archive
import gate_driver
from inventory import digest, encode
import recovery_plan as recovery
from recovery_wire import header
from test_state_walk import Fixture
from w1c_frames import REQUEST, RESPONSE


class Gate(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_baseline_source_is_opt_in(self):
        for role in ("startup","ordinary"):
            args = self.root,"M3",role,"crystal","clang"
            old,commands = capture.commands(*args)
            current,native = capture.commands(*args,baseline=True)
            self.assertEqual(old,current)
            self.assertEqual([Path(n[3]).name for n,c in zip(native,commands,strict=True) if n != c],
                             ["baseline_early.c","baseline_startup.c"] if role=="startup" else [])

    def test_inventory_masks_and_hardware(self):
        case = dict(needs=["f16c"],without=["fma"],hardware=["avx2"],mask="fma")
        self.assertEqual(plan.eligibility(case,{"fma":(8,1<<23)}),[])
        self.assertEqual(plan.eligibility(case,{"fma":(0,512)}),["f16c","hardware-avx2","without-fma"])

    def test_cold_and_multiple_post_call_states(self):
        fixture = Fixture("4883ec28 85c9 7403 4889e0 e800000000 4883c428 c3","01040100 04420000")
        fixture.call(12,"helper","488b442428 c3")
        obj = dict(fixture.derive(),key="a"*64)
        batch = recovery.requests({"helper":obj},"b"*64)
        rows = list(REQUEST.iter_unpack(batch.rows))
        at = [r for r in rows if r[5] == 0x1010]
        self.assertEqual(len({r[0] for r in at}),3)
        self.assertEqual(sorted(r[8] for r in at),[0,40,40])
        obj["cases"][next(i for i,r in enumerate(obj["cases"]) if r[1]=="post_call")][4] = 48
        with self.assertRaisesRegex(ValueError,"outgoing"):
            recovery.requests({"helper":obj},"b"*64)

    def test_response_identity_and_exact_fields(self):
        fixture = Fixture("53 4883ec20 31db 4883c420 5b c5f877 c3","01050200 0532 0130")
        obj = dict(fixture.derive(),key="a"*64)
        batch = recovery.requests({"body":obj},"e"*64)
        self.assertEqual(batch.counts["adversarial"],1)
        proof = dict(live=[1],runtime=dict(size=4096))
        ids = list(batch.expected.items())
        token = "f"*64
        def grade(entries, pid=5, phase=2, nonce=token):
            prefix = observer.IDENTITY.pack(pid,phase,37,65536,nonce.encode())
            raw = prefix+header(proof,batch)+b"".join(RESPONSE.pack(*v) for v in entries)
            receipt = dict(pid=5,created=37,status=0,token=token,output=digest(raw),error=digest(b""))
            return observer.grade(dict(phase=2),token,receipt,raw,proof,batch)
        rows = [[uid,v,v] for uid,v in ids]
        self.assertEqual(grade(list(reversed(rows)))["wrong"],2)
        for kwargs in (dict(pid=6),dict(phase=1),dict(nonce="b"*64)):
            with self.assertRaisesRegex(ValueError,"binding"):
                grade(rows,**kwargs)
        for bad in (rows[:-1],rows[:-1]+rows[:1]):
            with self.assertRaises(ValueError):
                grade(bad)
        wrong = next(row for row in rows if row[1])
        clean = next(row for row in rows if not row[1])
        wrong[1:],clean[1:] = clean[1:],wrong[1:]
        with self.assertRaisesRegex(ValueError,"wrong native fields"):
            grade(rows)

    def test_sequence_canary_rsp_result_and_alias(self):
        for op,alias in (("fp16_l2_squared_f32",0),("bf16_mul",1)):
            case = dict(op=op,length=19,fixture="unit",alias=alias)
            scheme = abi.layout(case)
            data = bytearray(struct.pack("<II",0,7))
            for j in range(32):
                raw = bytearray(direct.expected("base",0,0x1f80,j//2,j%2))
                struct.pack_into("<Q",raw,576,0x2000)
                if j%2 and scheme["result"]:
                    struct.pack_into("<I",raw,160,scheme["result"])
                data += raw
            arg = len(data)
            for i in range(16):
                addresses = [0x200000+i*65536+k*8192+(i%2)*2 for k in scheme["alias_ids"]]
                data += struct.pack("<4Q",*addresses,*([0]*(4-len(addresses))))
                for cell in scheme["cells"].values():
                    data += bytes.fromhex(cell["after"])
            cases = [(7,case)]
            def check(stream, mask=0):
                return abi.grade(stream,cases,(0,0x1f80),host_mask=mask)
            observed = check(data)
            self.assertEqual(observed["calls"],16)
            changed = data.copy()
            struct.pack_into("<I", changed, 0, 0xffff)
            for i in range(32):
                struct.pack_into("<I", changed, 8 + i*abi.SNAP + 28, 0xffff)
            self.assertEqual(check(changed,0xffff), observed)
            with self.assertRaisesRegex(ValueError,"standalone MXCSR"):
                check(changed)
            wrong = data.copy()
            wrong[8+abi.SNAP+2] = 1
            with self.assertRaisesRegex(ValueError,"x87 status"):
                check(wrong)
            # A disjoint cell can move by 64 bytes. Explicitly create or break an alias.
            wrong = data.copy()
            wrong[arg+8:arg+16] = data[arg:arg+8] if not alias else data[arg+16:arg+24]
            with self.assertRaisesRegex(ValueError,"overlap|pointer"):
                check(wrong)
            for off in (-1,8+abi.SNAP+576,arg,8+abi.SNAP+160 if scheme["result"] else arg+48):
                damaged = data.copy()
                damaged[off] ^= 1
                with self.assertRaises(ValueError):
                    check(damaged)

    def test_zip_and_listing(self):
        def check(key, content, listing=None):
            path = self.root/"job.zip"
            data = encode({key:digest(b"ok")})
            with ZipFile(path,"w") as z:
                z.writestr("files.json",data)
                z.writestr(key,content)
            with tempfile.TemporaryDirectory() as tmp:
                gate_archive.extract(path,Path(tmp)/"result",digest(path.read_bytes()),listing or digest(data))
        check("dir/summary.json",b"ok")
        for key,v,listing in (("dir/result",b"no",None),("../other",b"ok",None),
                              ("dir/result",b"ok","a"*64)):
            with self.assertRaises(ValueError):
                check(key,v,listing)

    def test_value_companion_replay_binds_process_and_build(self):
        import gzip
        from unittest.mock import patch
        import test_numerical_samples
        import value_process as value
        catalog,scope,proof,assignment = test_numerical_samples.fixture()
        prepared = self.root/"private"
        (prepared/"S1").mkdir(parents=True)
        (prepared/"S1"/value.public.EXE).write_bytes(b"test-only image")
        row = value.numerical_plan.plan(catalog,scope,proof,assignment)
        row["observer_source"] = digest((value.ROOT/value.SOURCE).read_bytes().replace(b"\r\n",b"\n"))
        plans = dict(public=dict(modes={"S1":dict(flags=[])}),numerical={"S1":row})
        out = self.root/"observed"
        binding = dict(images={"S1":"a"*64})
        def twin(exe,folder,child,token,packet,args,variable,timeout):
            folder.mkdir()
            trace = child["trace"]
            pid = 70+int(trace)
            header = f"W4N2\t{token}\t{pid}\t777\t8388617\t8388617\t-\t{str(trace).lower()}\n"
            self.assertEqual(variable,"W4_NUMERIC_LAUNCH")
            self.assertEqual(packet[:8],b"W4N2"+struct.pack("<I",1))
            raw = header.encode()+packet[8:]+struct.pack("<BIIHH",5 if trace else 255,0x1f80,0x1f80,3,9)
            info = dict(token=token,pid=pid,created=777,status=0,output=digest(raw),error=digest(b""))
            (folder/"process.json").write_bytes(encode(info))
            (folder/"stream.gz").write_bytes(gzip.compress(raw))
        with patch.object(value.numerical_plan,"load",return_value=catalog), \
             patch.object(value.public,"observer_layout",return_value=binding), \
             patch.object(value.supervisor,"launch",side_effect=twin) as launch:
            result = value.run(out,plans,self.root,binding,prepared=prepared)
            self.assertEqual(launch.call_count,2)
            self.assertEqual(value.run(out,plans,self.root,binding),result)
            self.assertEqual(launch.call_count,2)
            with self.assertRaisesRegex(ValueError,"unreviewed"):
                value.run(out,plans,self.root,dict(images={"S1":"b"*64}))
            process = next(out.glob("*/process.json"))
            info = json.loads(process.read_bytes())
            for creation in (778, 1<<64):
                process.write_bytes(encode(dict(info,created=creation)))
                with self.assertRaises(ValueError):
                    value.run(out,plans,self.root,binding)
            process.write_bytes(encode(dict(info,pid=444)))
            with self.assertRaisesRegex(ValueError,"header"):
                value.run(out,plans,self.root,binding)

    def test_collector_uses_only_reviewed_stage(self):
        import os
        from unittest.mock import patch
        public = gate_driver.public_process
        values = gate_driver.value_process
        root = self.root
        staged, runtime = root/"stage", root/"runtime"
        runtime.mkdir()
        record = {"job":"first"}
        spec = dict(runtime={},modes={"S1":{"flags":[]}})
        schedule = dict(public=spec,numerical={"S1":{"observer_source":values.numerical_plan.W4N2_OBSERVER}})
        def build(folder, inventory, assignment, sources, entry):
            (folder/"S1").mkdir(parents=True)
            (folder/"S1"/public.EXE).write_bytes(entry.encode())
        for obj, name, config in (
                (public,"verify_host",{}),(gate_driver.inv,"actions_context",{}),
                (controls,"admit",{}),(public,"plan",dict(return_value=spec)),
                (public,"Image",{}),(public,"build_observers",dict(side_effect=build)),
                (gate_driver.layout,"MODES",dict(new=["S1"])),(public,"MODES",dict(new=["S1"])),
                (plan,"seal",{}),(plan,"preflight",dict(return_value=schedule)),
                (gate_driver,"helper_fingerprint",dict(return_value="e"*64))):
            self.enterContext(patch.object(obj,name,**config))
        self.enterContext(patch.dict(os.environ,GITHUB_OUTPUT=str(root/"outputs"),GITHUB_JOB="first"))
        with patch.object(sys,"platform","win32"):
            receipt = gate_driver.stage(staged,record,"first",root)
        self.assertEqual(public.build_observers.call_count,2)
        approval = dict(helpers="e"*64,public_images=receipt["public_images"],value_images=receipt["value_images"])
        def run(name,approved):
            dest = root/name
            dest.mkdir()
            gate_driver._baseline(dest,{},None,{},record,approved,None,None,runtime,staged,host_mask=0)
        with patch.object(observer,"observe",side_effect=RuntimeError("boundary")) as observe:
            with self.assertRaisesRegex(ValueError,"unreviewed"):
                run("bad-review",dict(approval,value_images="c"*64))
            self.assertEqual(len(list((root/"bad-review/unreviewed").rglob("*.exe"))),2)
            observe.assert_not_called()
            with self.assertRaisesRegex(RuntimeError,"boundary"):
                run("matched",approval)
            self.assertTrue((root/"matched/preflight.json").is_file())
            observe.assert_called_once()
            for label in ("values","public"):
                path = staged/label/"S1"/public.EXE
                old = path.read_bytes()
                path.write_bytes(old+b"changed")
                with self.assertRaisesRegex(ValueError,"changed staged"):
                    run("changed-"+label,approval)
                path.write_bytes(old)
            observe.assert_called_once()
            self.assertEqual(public.build_observers.call_count,2)
