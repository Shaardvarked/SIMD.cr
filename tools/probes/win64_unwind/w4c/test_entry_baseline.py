"""Offline entry accounting, launch binding and native/leaf separation."""
from copy import deepcopy
from pathlib import Path, PureWindowsPath
import sys
from tempfile import TemporaryDirectory
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parent))
import entry_baseline as entry
from inventory import digest, encode
import public_capture
from test_cpu import FULL


class Launches(unittest.TestCase):
    def test_challenge_reconstructed_from_publication_for_each_observer(self):
        programs = {"S1":[{"key":"plain"},{"key":"recovery"}]}
        plan = dict(numerical={"S1":dict(batches={"fma/1":{}})})
        original, swapped = "1"*64, "2"*64
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            launches = entry.baseline_observe._launches
            args = folder/"launches.json",programs,digest(encode(plan))
            seal = launches(*args,True,original)
            self.assertEqual(launches(*args,False,original),seal)
            self.assertEqual(len(set(seal[1]["S1"])),2)
            with self.assertRaisesRegex(ValueError,"changed sealed"):
                launches(*args,False,swapped)
            values = folder/"values"
            values.mkdir()
            packets = entry.value_process._program
            expected = list(packets(values,plan,{},True,original))
            self.assertEqual(list(packets(values,plan,{},False,original)),expected)
            with self.assertRaisesRegex(ValueError,"changed sealed"):
                list(packets(values,plan,{},False,swapped))
            public = public_capture._seal(folder,{},PureWindowsPath("C:/public"),original)
            self.assertEqual(public_capture._seal(folder,{},None,original),public)
            with self.assertRaisesRegex(ValueError,"prelaunch seal"):
                public_capture._seal(folder,{},None,swapped)

    def test_nonempty_pilot_on_affected_mode_and_leaf_split(self):
        recovery = entry._Recovery()
        body = dict(linked=dict(start=0x1000,unwind=0x8000),cases=[[0x100d],[0x1010]],
                    saves={"rbx":8},successors=[[1],[]],exits=[0x1010],late=[0x100d])
        leaf = dict(body,linked=dict(start=0x1000,unwind=None),saves={},late=[])
        counts = {}
        for mode in entry.MODES:
            for name in entry.path_plan.PILOTS:
                recovery.body(mode,"*SIMD::HalfFloatDetail::"+name+"<X>",body,[[0,0x100d]])
            recovery.body(mode,"helper",leaf,[])
            counts[mode] = dict(rows=14,wrong=4)
        summary = recovery.finish(counts)["counts"]["S1"]
        self.assertEqual((summary["os_requests"],summary["simulated"]),(12,2))
        with self.assertRaisesRegex(ValueError,"unframed"):
            recovery.body("S1","helper",leaf,[[0,0x100b]])
        with self.assertRaisesRegex(ValueError,"does not reproduce"):
            entry._Recovery().body("S1",entry.path_plan.PILOTS[0],body,[])
        self.assertEqual(entry._exits(body,[[0,0x100d]]),[[13,16,[0]]])
        for edges in ([[0],[]],[[0,1],[]],[[2],[]]):
            with self.assertRaises(ValueError):
                entry._exits(dict(body,successors=edges),[[0,0x100d]])
        with self.assertRaisesRegex(ValueError,"does not reproduce"):
            entry._Recovery().body("S1",entry.path_plan.PILOTS[0],dict(body,late=[0x1000,0x100d]),[[0,0x100d]])
        for mode in entry.MODES:
            recovery.pilots[mode][entry.path_plan.PILOTS[1]]["wrong_states"] = 0
        with self.assertRaisesRegex(ValueError,"no native reproduction"):
            recovery.finish(counts)


class Accounting(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scopes = entry.entry_scope.scopes()
        cls.rows = {u:r for group in cls.scopes.values() for u,r in group.items()}
        cls.manifest,cls.table = entry.public_process._frozen(entry.INPUT)
        cls.first = cls.fixture(False)
        cls.repeat = cls.fixture(True)

    @classmethod
    def fixture(cls, bf16):
        """Exercise the evidence callbacks with synthetic graded rows, never native credit."""
        regs = FULL.copy()
        regs[5] = 0
        if not bf16:
            regs[6] = 0
        host = entry.cpu.inventory("AuthenticAMD",1,regs)
        source = dict(profile="x",stack="x",job="first",context={})
        assigned = entry.baseline_plan.assign(cls.scopes,dict(cpu=host,allocation="A"),source)
        sink = entry._Evidence(cls.scopes,host)
        intervals = entry.public_process._intervals(cls.table,host)
        for mode,scope in cls.scopes.items():
            for key in ("plain","trace"):
                sink.child(mode,dict(phase=3,key=key),dict(initialization=key))
            for uid,row in scope.items():
                path,kind = row["key"][5:7]
                count = row["count"]
                if kind == "direct_abi":
                    sink.child(mode,dict(phase=4,key=uid),dict(path_witness=False,observed=uid,
                        calls=count*row["coordinates"]["repetitions"],sequences=count))
                if kind == "numerical" or (path=="vdp" and bf16):
                    state = dict(calls=count,flag_checks=count,raw=uid,status=uid,delegation=None)
                    if path=="vdp":
                        state.update(held=True,hypothesis="high-first")
                    sink.numerical[uid] = state
            full = cls.manifest["scopes"]["baseline/23/"+mode]
            for spec in entry.public_process._schedule(full,intervals):
                kind = spec["kind"]
                edge = kind.split("-")[-1]
                result = dict(live=entry.public_observer.features(host,spec["mask"])[1],
                    records=spec["records"],stderr="trace",guard=edge,access="read",fault=4096,edge=4096)
                content = f"PASS {edge} {spec['records']} guarded calls\n"
                if kind == "matrix":
                    content = "row\n"*spec["records"]+"END\n"
                if kind == "validation-list":
                    content = "\n".join(entry.public_observer.validation_rows())+"\nPASS\n"
                sink.public(mode,spec,result,content,cls.table)
        images = {m:dict(positions={}) for m in entry.MODES}
        direct = dict(sequences=104,calls=1664,echoes=64,aliases=32,status=1)
        direct.update(challenge=digest(encode(["challenge",bf16])),
                      process={"result":digest(encode(["stream",bf16]))})
        result = entry._account(sink,assigned,images,direct,cls.rows)
        return dict(result,launches=dict(seal=str(int(bf16))*64),recovery={})

    def test_eligible_support_and_target_ownership(self):
        result = entry.compare(dict(first=self.first,repeat=self.repeat))
        self.assertEqual(result["numerical_calls"],1292354)
        self.assertEqual(len(self.first["intervals"]),224)
        self.assertEqual(len(self.first["public_extra"]),231)
        self.assertEqual(len(self.repeat["vdp"]),14)
        self.assertEqual([len(result["held"][k]) for k in entry.LANES],[21,7])
        self.assertEqual(len(self.first["values"])+224+21,4140-260)
        self.assertFalse(result["qualification_credit"])

    def test_ineligible_or_missing_is_not_an_observation(self):
        with self.assertRaisesRegex(ValueError,"ineligible entry"):
            entry._held(self.rows,entry.cpu.inventory("GenuineIntel",1,[1,0,0,0,0,0,0,0]))
        for key in ("held","numerical","intervals","vdp","values","statuses"):
            wrong = dict(self.repeat)
            wrong[key] = dict(wrong[key])
            wrong[key].popitem()
            with self.subTest(key=key),self.assertRaisesRegex(ValueError,"incomplete"):
                entry._validate(wrong,self.rows)
        extra = deepcopy(self.first)
        next(iter(extra["intervals"].values()))["records"] -= 1
        with self.assertRaisesRegex(ValueError,"public interval"):
            entry._validate(extra,self.rows)
        inconsistent = deepcopy(self.repeat)
        next(iter(inconsistent["vdp"].values()))["hypothesis"] = "low-first"
        with self.assertRaisesRegex(ValueError,"inconsistent VDP"):
            entry._validate(inconsistent,self.rows)

    def test_common_abi_and_trigger_disagreement(self):
        key = next(k for k,r in self.rows.items() if r["key"][6]=="direct_abi")
        wrong = deepcopy(self.repeat)
        wrong["values"][key] = "a"*64
        with self.assertRaisesRegex(ValueError,"baseline disagreement"):
            entry.compare(dict(first=self.first,repeat=wrong))
        wrong = dict(self.repeat,launches=self.first["launches"])
        with self.assertRaisesRegex(ValueError,"shared baseline challenge"):
            entry.compare(dict(first=self.first,repeat=wrong))

    def test_same_routes_with_different_bf16_availability(self):
        result = entry.compare(dict(first=self.first,repeat=self.repeat))
        counts = result["public_overlap"]
        matrix = counts["matrix"]
        self.assertEqual(matrix["shared_in_mixed"],2512020)
        self.assertEqual(matrix["different"],257964)
        self.assertEqual(matrix["shared"]+matrix["different"],224*32976)
        for boundary in ("guard-start","guard-end"):
            scheduled = counts[boundary]
            self.assertEqual(scheduled["shared_in_mixed"],847770)
            self.assertEqual(scheduled["different"],128982)
            self.assertEqual(scheduled["first_total"],scheduled["shared"]+scheduled["different"])
            self.assertEqual(scheduled["repeat_total"],scheduled["first_total"])

    def test_changed_shared_matrix_range_in_a_mixed_group(self):
        left = [("op","Auto",0,2,"avx2"),("op","Auto",2,3,"avx512")]
        right = [left[0],("op","Auto",2,3,"avx512bf16")]
        split = entry.entry_public.matrix_hashes
        same = split(b"a\nb\nc\nEND\n",left)
        other = split(b"a\nb\nd\nEND\n",right)
        def check(items):
            return entry.entry_public.compare({"uid":("matrix",left,same)},
                                              {"uid":("matrix",right,items)})
        self.assertEqual(check(other)["matrix"]["shared_in_mixed"],2)
        with self.assertRaisesRegex(ValueError,"common matrix"):
            check(split(b"a\nchanged\nd\nEND\n",right))
        with self.assertRaises(ValueError):
            split(b"a\nb\nEND\n",left)

    def test_inner_standalone_identity_is_distinct_on_both_jobs(self):
        for key in ("challenge","stream"):
            wrong = deepcopy(self.repeat)
            wrong["standalone"][key] = self.first["standalone"][key]
            with self.subTest(key=key),self.assertRaisesRegex(ValueError,"reused standalone"):
                entry.compare(dict(first=self.first,repeat=wrong))
