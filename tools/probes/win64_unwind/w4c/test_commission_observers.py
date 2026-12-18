"""Offline controls for a build-only campaign. Never start a probe."""
from copy import deepcopy
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parent))
import commission
import commission_observers as build
from inventory import encode
import path_sites as sites
from test_gate_policy import Campaign
from w1a_binary import READ, Section, Symbol


def points(data, offsets, fields=None):
    section = Section(Path("probe.obj"),1,".text",0,len(data),data,relocs=fields or {})
    return sites.fingerprints({i:"kernel" for i in offsets},
                              {i:Symbol("",section,i,3,False) for i in offsets})


class Projection(unittest.TestCase):
    def test_bound_manifest(self):
        plans = sites.manifest()
        self.assertEqual(sum(len(p["sites"]) for p in plans.values()),450)
        for mode,plan in plans.items():
            self.assertEqual(len(plan["kernels"]),13)
            self.assertEqual(sum("delegate" in s for s in plan["sites"].values()),8)
            self.assertEqual("module" in plan,mode.startswith("M"))
            if "module" in plan:
                self.assertNotRegex(plan["module"],r'/(Users|private|tmp|var|home|opt)/|\.local-elementwise')
        with patch.object(sites,"sources",return_value={}):
            with self.assertRaisesRegex(ValueError,"path source"):
                sites.manifest()

    def test_ordinal_is_stable_across_labels_and_branch_growth(self):
        plan = {"sites":{"23":{"name":"kernel","ordinal":1}}}
        self.assertEqual(sites._sites(plan,{42:"kernel",7:"kernel"}),{42:23})
        short = points(bytes.fromhex("75 01 90 c3"),[0,2,3])
        self.assertEqual(short,points(bytes.fromhex("0f85 01000000 90 c3"),[0,6,7]))
        for changed in ("75 00 90 c3","74 01 90 c3","75 01 90 cc"):
            self.assertNotEqual(short,points(bytes.fromhex(changed),[0,2,3]))
        with self.assertRaisesRegex(ValueError,"unmapped"):
            points(bytes.fromhex("75 ff 90 c3"),[0,2,3])

    def test_moving_a_literal_preserves_identity_but_changing_it_fails(self):
        def load(n, value, name="Float32.class:type_id"):
            raw = bytes(n)+value.to_bytes(4,"little")
            rdata = Section(Path("probe.obj"),3,".rdata",READ,len(raw),raw)
            sym = Symbol(name,rdata,n,3,False)
            return points(bytes.fromhex("8b15 00000000"),[0],{2:(4,sym)})
        self.assertEqual(load(4,17),load(52,17))
        self.assertNotEqual(load(4,17),load(52,18))
        self.assertNotEqual(load(4,17),load(4,17,"other"))

    def test_only_incompatible_directives_are_omitted(self):
        base = ".seh_proc x\n.seh_endprologue\n.cv_def_range .L1 .L2, reg, 1\nretq\n.seh_endproc\n"
        test = base.replace("retq",".cv_def_range .L1 .L2, reg_rel_indir, 1\n"
                            ".seh_startepilogue\nretq\n.seh_endepilogue")
        self.assertEqual(sites.compatible(test),base)

    def test_relink_retains_the_other_modules_and_order(self):
        root = Path("sample")
        first = ["_main.obj","target.obj","last.obj","/Fe"+str(root/"probe.exe"),"/link",
                 str(root/"logger.obj"),"/Brepro","/MAP:"+str(root/"probe.map"),"a.lib"]
        obj = root/"cache"/"target.obj"
        self.assertEqual(build._relink(first,root,obj,"plain"),
                         ["_main.obj",str(root/"plain.obj"),"last.obj","/Fe"+str(root/"plain.exe"),
                          "/link","/Brepro","/MAP:"+str(root/"plain.map"),"a.lib"])
        for bad in (first[2:],first+[obj.name],first[:-2],first+[first[5]]):
            with self.assertRaisesRegex(ValueError,"ambiguous"):
                build._relink(bad,root,obj,"plain")

    def test_status_sites_require_outer_sequence_and_shared_storage(self):
        class Status:
            data = b"W4N3"

            def __init__(self, count):
                outer = bytes.fromhex("0fae18 0fae10 0fae18 0fae18 0fae10 c3")
                self.bodies = {0:outer}
                for i in range(1,count+1):
                    start = i*32
                    delta = (1024-start-7).to_bytes(4,"little")
                    self.bodies[start] = b"\x48\x8d\x05"+delta+b"\x0f\xae\x18\xc3"
                self.frames = {k:(k+len(v),0,0) for k,v in self.bodies.items()}

            def read(self, start, size, *, code):
                return self.bodies[start][:size]

            def section(self, at, size, *, writable):
                if not (writable and 1024<=at<1032 and size==4):
                    raise ValueError("bad destination")

        self.assertEqual(build._status_sites(Status(1),"M1")["storage"],1024)
        self.assertEqual(len(build._status_sites(Status(18),"S2")["samples"]),18)
        for start,idx in ((0,2),(32,3),(32,9)):
            image = Status(18)
            body = bytearray(image.bodies[start])
            body[idx] += -8 if start==0 else 1
            image.bodies[start] = bytes(body)
            with self.assertRaisesRegex(ValueError,"status sites"):
                build._status_sites(image,"S1")
        with self.assertRaisesRegex(ValueError,"status sites"):
            build._status_sites(Status(1),"S2")

    def test_dedicated_build_only_selector(self):
        msg = "[w4-build-only] [w4-observers]"
        self.assertTrue(commission.observer_campaign(msg))
        self.assertFalse(commission.observer_campaign("[w4-build-only]"))
        for wrong in ("[w4-observers]",msg+" [w4-pair]",msg+" [W4-BASELINE]",msg+" [w4-diagnostic]"):
            with self.assertRaisesRegex(ValueError,"dedicated"):
                commission.observer_campaign(wrong)


class ObserverBuild(Campaign):
    def test_extended_readback_checks_each_clock_and_isolates_guard(self):
        roles = ("plain","companion","status")
        hashes = {role+"/"+m:role+"-"+m for role in roles for m in build.capture.MODES}
        def original(out):
            return dict(observer_images=hashes.copy(),process_times=dict.fromkeys(hashes,dict(offsets=[0,8,16,24])))
        extra = {family+"_images":{m:family+"-"+m for m in build.capture.MODES}
                 for family in ("public","value")}
        guard = self.root/"guard"
        guard.mkdir()
        (guard/"guards.exe").write_bytes(b"fixture")
        with patch.object(build,"inspect",side_effect=original), \
                patch.object(build.public_process,"review_builds",return_value=extra), \
                patch.object(build,"Image") as image, patch.object(build.process_times,"verify") as check:
            image.return_value.data = b"guard"
            check.return_value = dict(offsets=[-8,0,8,16])
            result = build.inspect_build(self.root)
            self.assertEqual(set(result["process_times"]),set(result["observer_images"]))
            self.assertEqual(len(result["observer_images"]),36)
            self.assertEqual(check.call_count,15)
            check.side_effect = ValueError("bad clock")
            with self.assertRaisesRegex(ValueError,"bad clock"):
                build.inspect_build(self.root)
            check.side_effect = None
            check.return_value = dict(offsets=[0,8,24,16])
            with self.assertRaisesRegex(ValueError,"unexpected FILETIME array"):
                build.inspect_build(self.root)
            extra["value_images"]["M3"] = hashes["status/M3"]
            with self.assertRaisesRegex(ValueError,"shared observer set"):
                build.inspect_build(self.root)
            (guard/"extra.dll").touch()
            with self.assertRaisesRegex(ValueError,"guard build members"):
                build.inspect_build(self.root)

    def test_approved_build_family_cannot_fall_through_on_failure(self):
        def inventory(out):
            out.mkdir()
            (out/"inventory.json").write_bytes(encode(self.inventory("first")))
        out = self.root/"out"
        with patch.dict(os.environ,GITHUB_JOB="first",GITHUB_OUTPUT=str(self.root/"env")), \
                patch.object(commission.inv,"actions_context",return_value=self.ctx), \
                patch.object(commission.inv,"collect",side_effect=inventory), \
                patch.object(build,"build",side_effect=ValueError("bad observer")), \
                patch.object(commission.public_process,"commission") as other, \
                patch.object(commission.gate_driver,"collect") as measure:
            with self.assertRaisesRegex(ValueError,"bad observer"):
                commission.build(out,observers=True)
            other.assert_not_called()
            measure.assert_not_called()
            self.assertFalse((out/"files.json").exists())

    def test_readback_requires_every_role_and_mode_on_both_allocations(self):
        reviews = {lane:dict(inventory=self.inventory(lane),status_source="a",path_fixture="b",
                             products={"paths/S1/plain.map":"hash"},
                             observer_images={k:k for k in ("plain/S1","companion/S1","status/M2")})
                   for lane in ("first","repeat")}
        self.assertEqual(commission.compare(reviews),[])
        rows = deepcopy(reviews)
        rows["repeat"]["products"]["paths/S1/plain.map"] = "different"
        self.assertEqual(commission.compare(rows),["products"])
        for field in reviews["first"]["observer_images"]:
            rows = deepcopy(reviews)
            rows["repeat"]["observer_images"][field] = "other"
            self.assertEqual(commission.compare(rows),[field])
            del rows["repeat"]["observer_images"][field]
            self.assertEqual(commission.compare(rows),[field])
        with self.assertRaisesRegex(ValueError,"build members"):
            commission.inspect(self.root,{},observers=True)
