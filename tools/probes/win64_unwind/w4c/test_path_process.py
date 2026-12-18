"""Simulated process envelopes only. Exercise real wire grading and replay."""
from collections import Counter
from dataclasses import replace
import gzip
from pathlib import Path
from struct import pack
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parent))
import baseline_observe
import cpu
from inventory import decode, digest, encode
import path_process as process
from public_observer import bits


class Projection(unittest.TestCase):
    def test_all_modes_and_capability_holds(self):
        import baseline_inputs
        import baseline_plan
        import numerical_plan
        import supplement_inputs

        scopes = baseline_plan.manifest(baseline_inputs.PATH)
        catalog = numerical_plan.load(baseline_inputs.PATH)
        reference,bounds = supplement_inputs.load()
        # Decision 104 inventory, then an artificial AVX512FP16 positive twin.
        for d7 in (16,16 | (1<<23)):
            regs = [13,4275712515,1,4055828393,4218822,d7,32,231]
            inventory = cpu.inventory("AuthenticAMD",0xa10f11,regs)
            counts = Counter()
            for mode,bound in bounds.items():
                pair = reference["path_pairs"][mode]
                plan = process.plan(bound,catalog,scopes[mode],inventory,pair)
                seal = plan.seal
                counts.update({k:len(seal[k]) for k in ("assigned","held","grid","trials")})
                for t in plan.trials:
                    phases = [bound["sites"][i]["phase"] for i in t.events]
                    if t.op=="FP16.div":
                        counts.update(phases)
                    if t.op=="FP16.from_f32" and t.mask=="f16c" and t.n==527:
                        generated = int(mode in ("S1","S2"))
                        self.assertEqual(phases.count("generated"),generated)
                        self.assertEqual(phases.count("scalar"),15-8*generated)
                        if t.key not in seal["grid"]:
                            counts["frozen_generated"] += generated
            # Include n=8 narrowing, both masks and traces, across seven modes.
            self.assertEqual((counts["grid"],counts["frozen_generated"]),(980,8))
            totals = counts["assigned"],counts["held"],counts["trials"]
            self.assertEqual(totals,(260,175,1240) if d7==16 else (435,0,1849))
            for path in ("fast","slow"):
                self.assertEqual(counts[path]>0,d7!=16)


class PathProcess(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name)
        self.root = self.base/"children"
        self.files = {role:self.base/role for role in process.ROLES}
        for role,file in self.files.items():
            file.write_bytes(role.encode())
        self.approved = {k:digest(k.encode()) for k in ("plain","marked","mapping")}
        self.challenge = digest(b"fresh application preflight")
        host = cpu.inventory("AuthenticAMD",42,[7,0x38001000,0,0xc0030020,0,0,0,0xe6])
        target = "fp16_from_f32_avx512"
        kernel = dict(entry=1,width=16,one=2,residual=3,threshold=None,
                      delegates={},generated=(8,5),**{"return":4})
        bound = dict(mode="S1",source_image="d"*64,kernels={target:kernel},
                     sites={i:{} for i in range(1,6)})
        table = {"routes":{"FP16.from_f32":[["avx512",4,16,bits("AVX512")]]}}
        catalog = dict(table=table,checks={"manifest":"e"*64})
        def row(key,trace):
            return dict(key=["baseline","H1","S1","half_float",target,"generated","witness",key],
                        mask="f16c",route="avx512",count=1,needs=["avx512"],hardware=[],
                        without=[],coordinates=dict(backend="AVX512",n=527,trace=trace))
        scope = {"b":row("b",True),"a":row("a",False),
                 "c":dict(row("c",True),needs=["avx512fp16"])}
        self.args = (bound,catalog,scope,host,self.approved)
        ready,_ = process.observer.plan(*self.args[:-1])
        self.grid = replace(ready["a"][0],key="grid/S1/probe")
        self.plan = self.schedule()
        self.trials = {t.key:t for t in self.plan.trials}
        self.ids = iter((7,i) for i in range(1,7))

    def schedule(self):
        with patch.object(process.observer,"pilot_grid",return_value=[self.grid]):
            return process.plan(*self.args)

    def simulate(self,exe,folder,child,token,packet,args,variable,timeout):
        trial = self.trials[child["key"]]
        self.assertEqual(exe,self.files[child["role"]])
        self.assertEqual((args,variable),([],"W4_PATH_LAUNCH"))
        self.assertEqual(packet,pack("<4sBBI",b"PTH1",1,2,527)+trial.data)
        pid,created = next(self.ids)
        order = trial.events if child["role"]=="marked" else ()
        header = process.observer._header(trial,dict(pid=pid,created=created,launch=token),len(order))
        response = header+b"\r\n"+trial.data+trial.want+pack(f"<{len(order)}I",*order)
        folder.mkdir()
        self.write(folder,response,dict(pid=pid,created=created,token=token,status=0,error=digest(b"")))

    def write(self,folder,raw,record):
        (folder/"process.json").write_bytes(encode(dict(record,output=digest(raw))))
        (folder/"stream.gz").write_bytes(gzip.compress(raw,mtime=0))

    def collect(self,**kw):
        with patch.object(baseline_observe,"launch",self.simulate):
            return process.observe(self.plan,self.root,self.challenge,executables=self.files,**kw)

    def replay(self,**kw):
        with patch.object(baseline_observe,"launch",side_effect=AssertionError("launch in replay")):
            return process.observe(self.plan,self.root,self.challenge,**kw)

    def test_seal_replay_and_no_credit(self):
        seal = self.plan.seal
        self.assertEqual(decode(encode(seal)),self.schedule().seal)
        self.assertEqual(seal["assigned"],{"a":["a"],"b":["b"]})
        self.assertEqual(seal["held"],{"c":["avx512fp16"]})
        self.assertEqual(seal["grid"],[self.grid.key])
        self.assertEqual(seal["trials"][0]["events"],[1]+[2]*32+[5]+[3]*7+[4])
        pids = {}
        result = self.collect(pids=pids)
        self.assertEqual(pids,{7:6})
        self.assertEqual(result,self.replay())
        self.assertFalse(result["qualification_credit"])
        self.assertEqual(result["plan"],digest(encode(seal)))
        self.assertEqual(result["results"].keys(),self.trials.keys())
        tokens = {c["token"] for row in result["results"].values() for c in row["children"].values()}
        self.assertEqual(len(tokens),6)
        with self.assertRaisesRegex(ValueError,"identity or reuse"):
            self.replay(pids=pids)

    def test_challenge_mapping_or_trial_change(self):
        self.collect()
        with self.assertRaisesRegex(ValueError,"supervisor seal"):
            process.observe(self.plan,self.root,"f"*64)
        self.approved["mapping"] = "9"*64
        with self.assertRaisesRegex(ValueError,"supervisor seal"):
            process.observe(self.schedule(),self.root,self.challenge)
        with self.assertRaisesRegex(ValueError,"trial drift"):
            process.observe(replace(self.plan,trials=self.plan.trials[:-1]),self.root,self.challenge)
        self.assertEqual(self.replay()["results"]["a"]["key"],"a")

    def test_process_reuse_and_field_ranges(self):
        for pid,created in ((7,1),(1<<32,3),(7,1<<64)):
            self.ids = iter([(7,1),(7,2),(pid,created),(11,9)])
            self.root = self.base/f"bad-{pid}-{created}"
            with self.assertRaisesRegex(ValueError,"identity or reuse"):
                self.collect()

    def test_reordered_stream_rehashed_and_roster(self):
        self.collect()
        root = self.root/"0001"/"marked"
        record,raw = baseline_observe.read(root)
        self.write(root,raw[:-8]+raw[-4:]+raw[-8:-4],record)
        with self.assertRaisesRegex(ValueError,"ordered path events"):
            self.replay()
        self.write(root,raw,record)
        self.replay()
        (self.root/"0001"/"extra").mkdir()
        with self.assertRaisesRegex(ValueError,"trial roles"):
            self.replay()
        (self.root/"0001").rename(self.root/"other")
        with self.assertRaisesRegex(ValueError,"trial directories"):
            self.replay()

    def test_reject_before_first_launch(self):
        self.files["marked"].write_bytes(b"other")
        with self.assertRaisesRegex(ValueError,"executable identity"):
            self.collect()
        self.assertFalse(self.root.exists())
        self.grid = replace(self.grid,key="a")
        with self.assertRaisesRegex(ValueError,"trial roster"):
            self.schedule()
        self.approved["mapping"] = self.approved["plain"]
        with self.assertRaisesRegex(ValueError,"artifact identities"):
            self.schedule()
