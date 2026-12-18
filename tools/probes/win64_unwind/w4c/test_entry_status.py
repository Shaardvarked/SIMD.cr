"""Prospective five-target status controls on the original Gate B streams. No PE execution."""
from copy import deepcopy
from io import BytesIO
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parent))
import baseline_inputs
import cpu
import entry_scope
import entry_status as status
from inventory import LANES, decode, digest, encode
import numerical_flags
import numerical_plan
import numerical_samples as wire
import numerical_status as grid


class EntryStatus(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog = numerical_plan.load(baseline_inputs.PATH)
        cls.host = cpu.inventory("AuthenticAMD",0xa10f11,[13,4275712515,1,4055828393,4218822,16,32,231])
        cls.scopes = entry_scope.scopes()
        cls.scope = cls.scopes["S1"]
        cls.targets = {u:r for u,r in cls.scope.items() if r["key"][4] in entry_scope.TARGETS}
        cls.selected = numerical_plan.subset(cls.catalog,cls.targets,"S1")
        cls.schedule = decode(encode(status.plan(cls.catalog,cls.scope,cls.host,"S1","1"*64)))
        cls.frozen = cls.schedule["frozen"]
        cls.launch = "a"*64

    def test_scope_and_support_are_distinct(self):
        full = numerical_plan.subset(self.catalog,self.scope,"S1")
        self.assertEqual(len(full["streams"]),41)
        self.assertEqual(len(self.selected["streams"]),40)
        self.assertEqual(set(self.frozen["expected"]),
                         {u for u,v in self.targets.items() if v["key"][6]=="numerical"})
        for mask,count in (("unset",73027),("avx2",18511),("fma",773)):
            for trace in (0,1):
                self.assertEqual(self.frozen["batches"][f"{mask}/{trace}"]["count"],count)
        uid = self.frozen["batches"]["fma/1"]["streams"][0][0]
        bad = self.targets.copy()
        row = bad.pop(uid)
        for scope in (bad, bad|{uid:dict(row,count=row["count"]+1)}):
            with self.assertRaisesRegex(ValueError,"scope"):
                numerical_plan.subset(self.catalog,scope,"S1")
        host = cpu.inventory("AuthenticAMD",1,[1,0,0,0,0,0,0,0])
        with self.assertRaisesRegex(ValueError,"host"):
            status.plan(self.catalog,self.scope,host,"S1","1"*64)

    def response(self, key, pid, extra=False):
        plan = self.schedule["grid"] if extra else self.frozen
        b = plan["batches"][key]
        raw = bytearray(b"W4N3"+wire._header(plan,key,self.launch,pid,700)[4:])
        if extra:
            for query,route,flags,want in grid._rows(self.catalog,b["active"]):
                raw += query+wire.STATUS.pack(route if b["trace"] else 255,wire.CLEAN,wire.CLEAN|flags)+want
        else:
            for _,row,query,route,want in wire._requests(self.selected,plan,key):
                n = wire.COMMAND.unpack_from(query)[3]
                suffix = row["last_route"] if row.get("last_n")==n else row["route"]
                flags = numerical_flags.expected(row,suffix,b["active"],query)
                raw += query+wire.STATUS.pack(route,wire.CLEAN,wire.CLEAN|flags)+want
        record = dict(token=wire.token(plan,key,self.launch),pid=pid,created=700,status=0,
                      output=digest(raw),error=digest(b""))
        return record,raw

    def test_non_fma_response_rejects_unmodelled_or_corrupt_calls(self):
        key = "fma/1"
        packet = BytesIO()
        wire.write(packet,self.selected,self.frozen,key,pre_trace=True)
        self.assertEqual(packet.getvalue()[:8],b"W4N3"+(773).to_bytes(4,"little"))
        _,raw = self.response(key,9)
        off = raw.index(b"\n")+1
        query = next(wire._requests(self.selected,self.frozen,key))[2]
        self.assertEqual(wire.COMMAND.unpack_from(query)[3],64)
        at = off+len(query)
        self.assertEqual(raw[at],wire.ROUTES.index("avx2_f16c"))

        def read(data):
            return wire.grade(BytesIO(data),self.selected,self.frozen,key,launch=self.launch,
                              pid=9,created=700,exit_status=0,stderr=b"",pre_trace=True)

        self.assertEqual(len(read(raw)),11)
        for pos in (3,off,off+10,at,at+1,at+5,at+9):
            wrong = raw.copy()
            wrong[pos] ^= 1
            with self.assertRaises(ValueError):
                read(wrong)
        with patch.object(numerical_flags,"expected",return_value=None):
            with self.assertRaisesRegex(ValueError,"sticky"):
                read(raw)
            with self.assertRaisesRegex(ValueError,"sticky"):
                status.plan(self.catalog,self.scope,self.host,"S1","1"*64)

    def test_full_mode_replay_and_per_id_cross_host_checks(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        (root/"grid").mkdir()
        for section,folder in (("grid",root/"grid"),("frozen",root)):
            for key in self.schedule[section]["batches"]:
                (folder/key.replace("/","-")).mkdir()
        pids,observed = {},{}

        def child(folder):
            return self.response(folder.name.replace("-","/"),len(pids)+1,folder.parent==root/"grid")

        with patch.object(status.supervisor,"read",side_effect=child):
            result = status.observe(self.catalog,self.schedule,self.launch,root,pids,observed=observed)
        self.assertEqual(len(pids),12)
        self.assertEqual(sum(v["flag_checks"] for v in result["frozen"].values()),184622)
        self.assertEqual(len(result["frozen"]),80)
        self.assertEqual(set(observed),{"unset","avx2","f16c"})
        plans = dict.fromkeys(LANES,self.schedule)
        results = {lane:deepcopy(result) for lane in LANES}
        inputs = dict.fromkeys(LANES,observed)
        self.assertEqual(status.compare(plans,results,inputs)["calls"],184622)
        repeat = results["repeat"]["frozen"]
        a,b = [self.frozen["batches"][f"fma/{t}"]["streams"][0][0] for t in (0,1)]
        for field in ("flag_checks","routes","status","raw","operands"):
            row = repeat[a]
            repeat[a] = dict(row,**{field:"b"*64})
            with self.assertRaises(ValueError):
                status.compare(plans,results,inputs)
            repeat[a] = row
        # Changing both trace states can satisfy trace parity but must fail across hosts.
        for uid in (a,b):
            repeat[uid]["raw"] = "e"*64
        with self.assertRaisesRegex(ValueError,"cross-host"):
            status.compare(plans,results,inputs)
        repeat.pop(a)
        with self.assertRaisesRegex(ValueError,"incomplete"):
            status.compare(plans,results,inputs)

    def test_all_560_receipts_must_also_match_the_value_observer(self):
        # A digest-only parity test. The full-mode replay above checks the actual reader.
        plans,results,other = {},{},{}
        for mode,scope in self.scopes.items():
            scheduled = plans[mode] = status.plan(self.catalog,scope,self.host,mode,digest(mode.encode()))
            rows = {uid:dict(seal,delegation=None)
                    for uid,seal in scheduled["frozen"]["expected"].items()}
            for batch in scheduled["frozen"]["batches"].values():
                for uid,ident in batch["streams"]:
                    rows[uid]["raw"] = digest(ident.encode())
            extra = dict(plan=digest(encode(scheduled["grid"])),qualification_credit=False)
            results[mode] = dict(plan=digest(encode(scheduled)),grid=extra,frozen=rows,qualification_credit=False)
            other.update(rows)
        self.assertEqual(status.parity(plans,results,other)["calls"],1292354)
        uid = next(iter(other))
        row = other.pop(uid)
        with self.assertRaisesRegex(ValueError,"W4N2/W4N3"):
            status.parity(plans,results,other)
        for field in ("raw","operands","routes","status"):
            other[uid] = dict(row,**{field:"0"*64})
            with self.assertRaisesRegex(ValueError,"W4N2/W4N3"):
                status.parity(plans,results,other)


if __name__=="__main__":
    unittest.main()
