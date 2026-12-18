"""Smallest generated path, independent tail checks and W4N3 admission twins."""
import gzip
from io import BytesIO
from pathlib import Path
from struct import iter_unpack, unpack
import sys
from tempfile import TemporaryDirectory
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parent))
import baseline_inputs
import baseline_plan
import cpu
from inventory import LANES, decode, digest, encode
import numerical_plan
import numerical_samples as wire
import numerical_status as status
import path_observer as paths
import path_process
import supplement_compare as compare
import supplement_inputs


class PilotCoverage(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog = numerical_plan.load(baseline_inputs.PATH)
        cls.host = cpu.inventory("AuthenticAMD",0xa10f11,[13,4275712515,1,4055828393,4218822,16,32,231])
        cls.reference,cls.bounds = supplement_inputs.load()

    def test_grid_labels_the_generated_or_delegated_eight(self):
        trials = [t for t in paths.pilot_grid(self.bounds["S1"],self.catalog,self.host)
                  if t.op=="FP16.from_f32" and t.n%16>=8]
        self.assertEqual({(t.n,t.mask,t.trace) for t in trials},
                         {(n,mask,trace) for n in (8,9,24,25,31,527)
                          for mask in (None,"f16c") for trace in (False,True)})
        for trial in trials:
            start = trial.n-trial.n%16
            words = unpack(f"<{trial.n}H",trial.want)
            self.assertEqual(words[start:start+8],(0x3c01,0xbc02,1,0,0x8000,0x7c00,0xfc00,0x7e00))
            self.assertEqual(len(set(words)),trial.n)
            self.assertEqual(len(set(iter_unpack("<I",trial.data))),trial.n)
            self.assertNotEqual(trial.data,paths._sample(trial.op,trial.n)[0])

    def test_equal_swap_and_block_copy_are_visible_for_add(self):
        data,want = paths._sample("FP16.add",64)
        for block in (data[:128],data[128:],want):
            self.assertEqual(len(set(iter_unpack("<H",block))),64)
        for bad in (want[2:4]+want[:2]+want[4:],want[:64]*2):
            with self.assertRaisesRegex(ValueError,"wrong numerical result"):
                wire._value(dict(op="FP16.add"),want,bad)

    def test_comparison_checks_the_remainder_even_if_both_predictions_regress(self):
        scope = baseline_plan.manifest(baseline_inputs.PATH)
        key = b"k"*32
        batch = dict(mask=None,count=1,queries="same",occurrences=status.occurrence_digest({key:1}))
        observed = dict.fromkeys(LANES,{"unset":{key:[1]}})
        for mode,bound in self.bounds.items():
            schedule = path_process.plan(bound,self.catalog,scope[mode],self.host,
                                         self.reference["path_pairs"][mode]).seal
            plan = dict(paths={mode:schedule},status={mode:dict(batches={"unset/0":batch})})
            results = {t["key"]:dict(order=t["events"],route=t["route"],output=t["expected"])
                       for t in schedule["trials"]}
            outcome = dict(paths=dict(schedule,results=results),status=dict(values={"unset":"same"}))
            def check():
                compare._mode(bound,dict.fromkeys(LANES,plan),dict.fromkeys(LANES,outcome),observed)
            check()
            kernel = bound["kernels"]["fp16_from_f32_avx512"]
            for trial in schedule["trials"]:
                if trial["op"]!="FP16.from_f32" or trial["mask"]!="f16c" or trial["trace"]:
                    continue
                # Replace a generated eight by scalar work, or inject spurious
                # scalar work where fewer than eight remain or no loop exists.
                events = trial["events"]
                saved = events.copy()
                if mode in ("S1","S2") and trial["n"]%16>=8:
                    i = events.index(kernel["generated"][1])
                    events[i:i+1] = [kernel["residual"]]*8
                else:
                    events.insert(-1,kernel["residual"])
                with self.subTest(mode=mode,n=trial["n"]),self.assertRaisesRegex(ValueError,"remainder"):
                    check()
                events[:] = saved

    def test_shared_occurrences_cannot_disappear_into_a_private_key(self):
        a,b,c = b"a"*32,b"b"*32,b"c"*32
        first = dict(count=4,occurrences=status.occurrence_digest({a:2,b:1,c:1}))
        repeat = dict(count=3,occurrences=status.occurrence_digest({a:2,b:1}))
        left = {a:[1,2],b:[3],c:[4]}
        self.assertEqual(compare.shared_rows(left,{a:[1,2],b:[3]},first,repeat),3)
        for wrong in ({a:[1],b:[3,3]},{a:[1,2],c:[4]},{a:[1,2]}):
            with self.assertRaisesRegex(ValueError,"occurrences"):
                compare.shared_rows(left,wrong,first,repeat)

    def test_exact_status_cannot_fall_back_to_legacy_controls(self):
        def read(after,flags):
            return wire._read(BytesIO(wire.STATUS.pack(255,wire.CLEAN,after)+b"ok"),
                              dict(op="FP16.from_f32"),b"",255,b"ok",None,flags=flags)
        self.assertEqual(read(0x1f81,1),(b"ok",None))
        for invalid in (None,True,0x1fbf):
            with self.assertRaisesRegex(ValueError,"sticky flags"):
                read(0x1fbf,invalid)
        for bit in range(6):
            with self.assertRaisesRegex(ValueError,"sticky flags"):
                read(0x1f81^(1<<bit),1)

    def test_sorted_preflight_preserves_recycled_pid_chronology(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        plan = status.plan(self.catalog,self.host,"S1","a"*64)
        launch = "c"*64
        for created,(key,group) in enumerate(plan["batches"].items(),start=10):
            buf = bytearray(b"W4N3"+wire._header(plan,key,launch,7,created)[4:])
            for query,route,flags,want in status._rows(self.catalog,group["active"]):
                buf += query+wire.STATUS.pack(route if group["trace"] else 255,0x1f80,0x1f80|flags)+want
            record = dict(token=wire.token(plan,key,launch),pid=7,created=created,
                          output=digest(buf),error=digest(b""),status=0)
            folder = root/key.replace("/","-")
            folder.mkdir()
            (folder/"process.json").write_bytes(encode(record))
            (folder/"stream.gz").write_bytes(gzip.compress(buf))
        replay = decode(encode(plan))
        self.assertNotEqual(list(replay["batches"]),list(plan["batches"]))
        pids = {}
        status.observe(self.catalog,replay,launch,root,pids)
        self.assertEqual(pids,{7:15})
        with self.assertRaisesRegex(ValueError,"process reuse"):
            status.observe(self.catalog,replay,launch,root,pids)


if __name__=="__main__":
    unittest.main()
