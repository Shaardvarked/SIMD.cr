"""Offline controls. Never depend on a Windows installation, live service or reviewed approval."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

sys.path.insert(0,str(Path(__file__).resolve().parent))
import baseline_inputs
import controls
import cpu
import gate_jobs
import gate_policy
import inventory as inv
from inventory import digest, encode
import numerical_plan
import numerical_samples as wire
import numerical_status as status
import supplement_admission as admission
import supplement_build as images
import supplement_campaign as campaign
import supplement_compare as comparison
import supplement_inputs


class Admission(unittest.TestCase):
    def setUp(self):
        self.ctx = dict(run=41,attempt=1,head="b"*40,event="push",tree="1"*40,workflow="2"*64,
                        branch=inv.BRANCH,repository=inv.REPOSITORY,source=inv.SOURCE)
        self.registration = admission.registration(self.ctx)
        self.root = Path(self.enterContext(TemporaryDirectory()))

    def test_one_reviewed_push(self):
        policy = self.registration["policy"]
        prior = "a"*40
        message = "[w4-diagnostic] "+gate_policy.seal(dict(policy,checkout=dict(policy["checkout"],head=prior)))
        admission.marker(policy,message,prior,self.ctx["tree"])
        for msg,parent,tree in [(message+" ",prior,self.ctx["tree"]),(message,"3"*40,self.ctx["tree"]),
                                (message,prior,"2"*40),(message,prior+" "+prior,self.ctx["tree"])]:
            with self.assertRaises(ValueError):
                admission.marker(policy,msg,parent,tree)
        for changes in (dict(attempt=True),dict(attempt=2),dict(event="workflow_dispatch")):
            with self.assertRaises(ValueError):
                admission.registration(dict(self.ctx,**changes))

    def test_fresh_projection(self):
        ref,bounds = supplement_inputs.load()
        original = encode(bounds)
        bounds["S1"]["kernels"].clear()
        self.assertEqual(original,encode(supplement_inputs.load()[1]))
        self.assertEqual(gate_policy.seal(ref),supplement_inputs.CANDIDATES)
        with self.assertRaises(ValueError):
            supplement_inputs._checked(supplement_inputs.PATH.read_bytes()+b"x")

    def test_published_bytes_and_identity(self):
        data = dict(inventory=dict(context=self.ctx,job="first"),nonce="a"*64)
        path = self.root/"preflight.zip"
        with ZipFile(path,"x") as z:
            z.writestr("preflight.json",encode(data))
        meta = dict(id=17,run=41,attempt=1,job="first",name="w4-preflight-first-1",
                    head=self.ctx["head"],repository=inv.REPOSITORY,sha256=controls.sha(path))
        prove = admission.publication
        token = prove(path,meta,data)
        self.assertNotEqual(token,prove(path,dict(meta,id=18),data))
        for change in (dict(head="0"*40),dict(id=True),dict(attempt=2),dict(run=42),
                       dict(job="repeat"),dict(sha256="f"*64),dict(name="other")):
            with self.assertRaises(ValueError):
                prove(path,dict(meta,**change),data)
        with self.assertRaises(ValueError):
            prove(path,meta,dict(data,nonce="0"*64))
        with ZipFile(path,"a") as z:
            z.writestr("another.json",encode(data))
        with self.assertRaises(ValueError):
            prove(path,dict(meta,sha256=controls.sha(path)),data)

    def test_prior_outputs(self):
        folder = self.root
        (folder/"direct").mkdir()
        (folder/"files.json").write_bytes(b"files")
        (folder/"direct/plan.json").write_bytes(b"plan")
        original = dict(one=1)
        output = dict(direct_plan=digest(b"plan"),controls_listing=digest(b"files"),
                      assignment=gate_policy.seal(original))
        with patch.object(campaign.gate_driver,"_strict",return_value={}) as check, \
             patch.object(campaign.layout,"verify",return_value={"libraries":{}}):
            args = folder,dict(stack={}),original,{}
            self.assertEqual(campaign._checks(*args,output)["direct_plan"],output["direct_plan"])
            for name in output:
                with self.assertRaisesRegex(ValueError,"step outputs"):
                    campaign._checks(*args,dict(output,**{name:"f"*64}))
            self.assertEqual(check.call_count,1)

    def test_external_artifacts_and_job_order(self):
        ctx = self.ctx
        phase = ["Run diagnostic controls and build","Seal diagnostic preflight","Publish diagnostic preflight",
                 "Retrieve diagnostic preflight","Run diagnostic observers","Publish diagnostic results"]
        steps = [dict(number=i+1,name=name,conclusion="success") for i,name in enumerate(phase)]
        steps[4].update(started_at="2026-12-18T16:14:37Z",completed_at="2026-12-18T16:16:41Z")
        job = dict(id=101,conclusion="success",runner_id=42,steps=steps)
        run = dict(id=41,repository_id=7,head_repository_id=7,head_sha=ctx["head"],head_branch=inv.BRANCH)
        def upload(role,n):
            return dict(id=n,name=f"w4-{role}-first-1",digest="sha256:"+str(n)*64,expired=False,
                        created_at=steps[4]["started_at" if role=="preflight" else "completed_at"],
                        workflow_run=run)
        # Both actual D113 preflight IDs are higher than their results IDs.
        receipts = {"artifacts/3":upload("preflight",3),"artifacts/2":upload("diagnostic",2)}
        before = dict(id="3",digest="3"*64)
        after = dict(id="2",digest="2"*64)
        call = lambda:gate_jobs.diagnostic_uploads(ctx,"first",*gate_jobs.diagnostic_job(ctx,"first"),before,after)
        with patch.object(gate_jobs,"_find",return_value=(job,7)), \
             patch.object(gate_jobs,"_attempt",return_value=("url",7)), \
             patch.object(gate_jobs,"_get",side_effect=receipts.__getitem__):
            metadata,seat = call()
            self.assertEqual(gate_jobs.published(ctx,"first","3","3"*64),metadata)
            self.assertEqual(seat["artifact_id"],3)
            for target,mutation in [(job,dict(conclusion="failure")),(steps[0],dict(number=3)),
                                    (steps[1],dict(conclusion="skipped")),(before,dict(digest="2"*64)),
                                    (after,dict(id="3")),(run,dict(id=40)),
                                    (receipts["artifacts/2"],dict(expired=True))]:
                with patch.dict(target,mutation), self.assertRaises(ValueError):
                    call()

    def test_distinct_remote_producers(self):
        seats = {lane:dict(job=lane,runner_id=i,job_id=i+2,artifact_id=i+4,context=self.ctx,
                           allocation=str(i)*32,challenge=str(i)*64,nonce=str(i+2)*64,conclusion="success")
                 for i,lane in enumerate(inv.LANES,1)}
        admission.pair(self.registration,seats)
        for name in ("runner_id","job_id","artifact_id","allocation","challenge","nonce"):
            with patch.dict(seats["repeat"],{name:seats["first"][name]}), self.assertRaises(ValueError):
                admission.pair(self.registration,seats)
        with self.assertRaises(ValueError):
            admission.pair(self.registration,{"first":seats["first"]})

    def test_dll_set_per_mode(self):
        digest_a,digest_b = digest(b"A"),digest(b"B")
        ref = dict(path_pairs={"M2":dict(plain=digest_a,marked=digest_b)},status_images={"M2":digest_a})
        pins = dict(guard_runtime={"gc.dll":digest_b})
        folder = self.root/"M2"
        for role,exe in images.FILES.items():
            dest = folder/role
            dest.mkdir(parents=True)
            (dest/exe).write_bytes(b"B" if role=="marked" else b"A")
            (dest/"gc.dll").write_bytes(b"B")
            if role!="status":
                (dest/"pcre2-8.dll").write_bytes(b"C")
        with patch.object(images,"PCRE",digest(b"C")):
            check = lambda:images.check_mode(self.root,"M2",ref,pins)
            check()
            (folder/"plain/pcre2-8.dll").write_bytes(b"D")
            with self.assertRaises(ValueError):
                check()
            (folder/"plain/pcre2-8.dll").write_bytes(b"C")
            (folder/"status/extra.dll").write_bytes(b"C")
            with self.assertRaises(ValueError):
                check()


class Comparison(unittest.TestCase):
    def test_common_payloads_different_hardware(self):
        catalog = numerical_plan.load(baseline_inputs.PATH)
        def samples(bf16):
            regs = [13,4275712515,1,4055828393,4218822,16,bf16,231]
            host = cpu.inventory("AuthenticAMD",0xa10f11,regs)
            plan = status.plan(catalog,host,"S1","a"*64)
            rows = {}
            for key in ("unset/0","f16c/0"):
                batch = plan["batches"][key]
                launch = "c"*64
                data = bytearray(b"W4N3"+wire._header(plan,key,launch,1,5)[4:])
                for query,_,sticky,want in status._rows(catalog,batch["active"]):
                    data += query+wire.STATUS.pack(255,0x1f80,0x1f80|sticky)+want
                info = dict(token=wire.token(plan,key,launch),pid=1,created=5,
                            output=digest(data),error=digest(b""),status=0)
                rows[key] = {}
                status.grade(catalog,plan,key,launch,info,data,rows=rows[key])
            return rows,plan["batches"]
        (first,a),(repeat,b) = samples(32),samples(0)
        # n=8 adds one untouched vector and 19 edge words in each lane.
        for k,n in [("unset/0",2750),("f16c/0",2334)]:
            self.assertEqual(sum(map(len,first[k].values())),n+128)
            self.assertEqual(comparison.shared_rows(first[k],repeat[k],a[k],b[k]),n)
            common = next(reversed(repeat[k]))
            repeat[k][common][-1] = b"changed"
            with self.assertRaisesRegex(ValueError,"payload disagreement"):
                comparison.shared_rows(first[k],repeat[k],a[k],b[k])

    def test_no_lost_duplicate(self):
        a,b,c = b"a"*32,b"b"*32,b"c"*32
        left,right = {a:[1,2],b:[3]},{a:[1,2],c:[4]}
        first = dict(count=3,occurrences=status.occurrence_digest({a:2,b:1}))
        repeat = dict(count=3,occurrences=status.occurrence_digest({a:2,c:1}))
        self.assertEqual(comparison.shared_rows(left,right,first,repeat),2)
        with self.assertRaises(ValueError):
            comparison.shared_rows(left,{a:[1,3],c:[4]},first,repeat)
        with self.assertRaises(ValueError):
            comparison.shared_rows(left,{c:[2]},first,dict(count=1,occurrences=status.occurrence_digest({c:1})))


if __name__=="__main__":
    unittest.main()
