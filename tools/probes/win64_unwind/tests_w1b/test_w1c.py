"""W1c case, execution, archive and cross-host obligation controls."""
import copy
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

HERE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(HERE))
import w1c, w1c_frames as frames, w1c_public as public
from validate import index, unpack, digest, inventory, paired, public_inventory, direct_inventory, execution_binding


class Controls(unittest.TestCase):
    def test_routine_and_commission_without_pair_workflows(self):
        # A later src tree and removal of the historical qualification files
        # must not break the two current-checkout gates or their replays.
        def git(*args):
            return {"HEAD":"revision","HEAD:src":"later-tree"}.get(args[-1],"")
        def normalized(path):
            if path.name in ("win64-w3.yml","action.yml"):
                raise FileNotFoundError(path)
            return path.name
        with patch.dict(w1c.os.environ,GITHUB_SHA="revision",W3_SIDE=""), \
             patch.object(w1c,"git",git),patch.object(w1c,"normalized",normalized):
            one=w1c.binding("strict")
            all_modes=w1c.binding("commission")
            self.assertEqual(one["tree"],"later-tree")
            self.assertEqual(all_modes["tree"],"later-tree")
            self.assertNotEqual(one["overlay_sha256"],all_modes["overlay_sha256"])
            self.assertRaises(FileNotFoundError,w1c.fingerprint,"strict",paired=True)

    def test_execution_attempt(self):
        bind=dict(run_id="31",attempt="2",job_id="windows",pair_id="pair",role="commission")
        item=dict(binding=bind,compiler="crystal")
        execution_binding(bind,"crystal",item,item)
        for key in bind:
            stale=dict(item,binding={**bind,key:"old"})
            self.assertRaisesRegex(ValueError,"mixed execution",execution_binding,bind,"crystal",item,stale)
            self.assertRaisesRegex(ValueError,"mixed execution",execution_binding,bind,"crystal",stale,stale)

    def test_independent_inputs(self):
        schema,_=w1c.requirements("commission")
        spec=schema["public_cases"]
        for mask in public.MASKS:
            public_inventory(spec,public,public.enabled(public.KNOWN,mask))
        for drop in (lambda row:row[2]==281,lambda row:row[1]==5,lambda row:row[3]==2):
            reduced=[row for row in public.cases(public.KNOWN) if not drop(row)]
            with patch.object(public,"cases",return_value=reduced):
                self.assertRaisesRegex(ValueError,"input inventory",public_inventory,spec,public,public.KNOWN)

    def test_independent_sequences(self):
        import w1c_abi as abi
        schema,_=w1c.requirements("commission")
        spec=schema["direct_abi"]
        direct_inventory(spec,abi)
        for remove in ("cosine_parts_f32_avx2","unbalanced_cosine_parts_f32_avx2_part0","fault_fcw"):
            altered=copy.deepcopy(abi.SEQUENCES)
            if remove.startswith("cosine"):
                altered[remove]=altered[remove][:-2]
            else:
                del altered[remove]
            with patch.object(abi,"SEQUENCES",altered):
                self.assertRaisesRegex(ValueError,"sequence inventory",direct_inventory,spec,abi)

    def test_declarations(self):
        manifest,keys=w1c.requirements("strict")
        self.assertEqual(keys,["S1/codegen","S1/adjacent","S1/distances"])
        self.assertEqual(len(w1c.requirements("commission")[1]),21)
        self.assertEqual(manifest["controls"]["late.exit"],19)
        self.assertEqual([manifest["controls"]["delta."+n] for n in frames.FIELDS],
                         [1<<i for i in range(20)])

    def test_reordered_observations(self):
        batch=frames.Batch("test")
        batch.expected={15:1,33:8,101:0}
        good=[(101,0,0),(33,8,8),(15,1,1)]
        batch.check(good)
        for bad,reason in ((good[:-1],"missing"), (good+[good[0]],"extra"),
                           (good[:2]+[good[0]],"duplicate"), (good[:2]+[(12,1,1)],"unknown"),
                           ([(101,1,1),(33,8,8),(15,0,0)],"wrong native fields"),
                           (good[:2]+[(15,1,2)],"wrong native fields")):
            self.assertRaisesRegex(ValueError,reason,batch.check,bad)

    def test_prologue_and_release(self):
        loc={"start":100,"end":111,"unwind":20,"pdata":40}
        b=dict(linked=loc,frame={"prologue":1,"operations":[dict(op=0,info=3,offset=1)]},
               saves={"rbx":-8},states=[(0,[],[],[],0),(8,[],[],[],0)],
               cases=[(100,"instruction",0,None,0,[]),(101,"instruction",1,None,0,[]),
                      (103,"instruction",0,None,0,[])])
        r={"bodies":{"test":b},"fixtures":{n:{**loc,"end":500} for n in frames.FIXTURES}}
        cases,controls=frames.batches(r,"a")
        rows=list(frames.REQUEST.iter_unpack(cases.rows))
        self.assertEqual([row[11] for row in rows],[0,8,8,0])
        self.assertEqual([row[7] for row in rows],[0,0,1,0])
        self.assertEqual(len(controls.expected),41)
        self.assertEqual(len(cases.expected),4)
        second,_=frames.batches(r,"b")
        self.assertFalse(set(cases.expected)&set(second.expected))
        b["states"][0]=(0,["rbx"],[],[],0)
        self.assertRaisesRegex(ValueError,"dirty or released",frames.batches,r,"a")

    def test_argument_filter(self):
        with tempfile.TemporaryDirectory() as tmp:
            f=Path(tmp)/"missing"
            for arg in ("--report-only","--probe=distances"):
                proc=subprocess.run([sys.executable,"-I","-B",HERE.parents[1]/"elementwise/check_win64_unwind.py",
                                     f,"--ci-default-gate","--native",arg],text=True,capture_output=True)
                self.assertEqual(proc.returncode,2,proc.stderr)
                self.assertIn("unrecognized arguments",proc.stderr)
                self.assertFalse(f.exists())

    def test_stale_or_held_summary(self):
        _,keys=w1c.requirements("strict")
        obj=dict(role="strict",invocation=["--native","--ci-default-gate","out"],native=True,
                 status="complete",errors={},expected=keys,rows={
                     k:dict(mode="S1",probe=k.split("/")[1],defects={},holds={}) for k in keys})
        args=("strict",keys,{"role":"strict"})
        inventory(obj,*args)
        for field,value in (("invocation",obj["invocation"]+["--report-only"]),("role","baseline"),
                            ("rows",{}),("errors",{"held":1}),("status","held")):
            self.assertRaises(ValueError,inventory,{**obj,field:value},*args)
        obj["rows"][keys[0]]["holds"]={"one":"unsupported"}
        self.assertRaisesRegex(ValueError,"held",inventory,obj,*args)

    def test_archive(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            raw=root/"raw"
            raw.mkdir()
            self.assertRaisesRegex(ValueError,"empty",index,raw)
            (raw/"validation_receipt.json").write_text("{}")
            (raw/"summary.json").write_text("{}")
            index(raw)
            archive=root/"run.zip"
            for bad in ("","extra","drop","alter"):
                with ZipFile(archive,"w") as z:
                    for p in raw.iterdir():
                        if bad=="drop" and p.name=="validation_receipt.json":continue
                        if bad=="alter" and p.name=="summary.json":
                            z.writestr(p.name,"other")
                        else:z.write(p,p.name)
                    if bad=="extra":z.writestr("another.json","{}")
                args=(archive,root/("out"+bad),digest(archive),digest(raw/"files.json"))
                if not bad:unpack(*args)
                else:self.assertRaisesRegex(ValueError,"payload paths|file hash",unpack,*args)
            self.assertRaisesRegex(ValueError,"archive digest",unpack,archive,root/"end","0","0")

    def test_pair_identity(self):
        required={}
        hosts=[]
        for kind in ("unwind","direct_abi"):
            host=dict(pair_id="pair-"+kind,assigned=[],rows=[])
            for role in ("baseline","candidate"):
                key=(role,"S1","distances","dot_avx512",kind,"n257")
                required[key]=("expected_fail",3) if role=="baseline" and kind=="unwind" else ("pass",0)
                host["assigned"].append(key)
                row=dict(zip(("role","mode","probe","target","check_kind","case_id"),key))
                row.update(pair_id=host["pair_id"],status=required[key][0],bits=required[key][1])
                host["rows"].append(row)
            hosts.append(host)
        paired(required,hosts)
        self.assertRaisesRegex(ValueError,"missing required",paired,required,hosts[:1])
        self.assertRaisesRegex(ValueError,"duplicate",paired,required,hosts+[hosts[0]])
        for field,value in (("role","candidate"),("status","held_host_cap"),("bits",4),("pair_id","other")):
            copy_hosts=copy.deepcopy(hosts)
            copy_hosts[0]["rows"][0][field]=value
            self.assertRaises(ValueError,paired,required,copy_hosts)
        hosts[1]["assigned"].pop()
        self.assertRaises(ValueError,paired,required,hosts)

    def test_public_obligations(self):
        full=public.KNOWN
        self.assertEqual(public.suffix(0,0,full),"avx512")
        self.assertEqual(public.suffix(0,0,public.enabled(full,"vpopcnt")),"avx2")
        self.assertEqual(public.suffix(1,3,public.enabled(full,"popcnt")),"avx2_swar")
        self.assertEqual(public.suffix(7,0,public.enabled(full,"fma")),"avx2")
        self.assertEqual(public.suffix(7,0,public.enabled(full,"all")),"scalar")
        self.assertIsNone(public.event(7,3,0,"avx2"))
        self.assertEqual(public.oracle(7,3,24,1,"avx2_fma"),2**-24)
        self.assertEqual([public.oracle(7,3,24,2,k) for k in ("avx2","sse2","scalar")],[1,3,2])
        self.assertRaisesRegex(ValueError,"missing or extra public",public.validate_sample,
                               {"header":[full,full,1,0],"results":[[0,0,0,7,0,0,None]]},"clear",True,{},full)
