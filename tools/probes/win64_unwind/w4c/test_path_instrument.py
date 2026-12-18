"""Machine-code controls for the pre-link path companion."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parent))
import path_instrument as probe
from w1a_binary import Section, Symbol


def point(data, relocs=None):
    section = Section(Path("test.obj"),1,".text",0,len(data),data,relocs=relocs or {})
    section.frames[0] = (len(data),)
    return Symbol("body",section,0,3,True)


class Companion(unittest.TestCase):
    def test_paired_branch_hits_event_and_preserves_log(self):
        bss = Section(Path("test.obj"),2,".bss",0,28,b"")
        storage = Symbol(".bss",bss,0,3,False)
        plain = point(bytes.fromhex("75 00 c3"))
        # llvm-mc expansion of W4_HIT 23 between a branch and its target.
        hit = bytes.fromhex("48890d10000000488b0d00000000e325488d49ff48890d00000000"
                            "488b0d08000000c70117000000488d490448890d08000000eb0a"
                            "c70514000000ffffffff488b0d10000000")
        relocs = {i+2:(4,storage) for i in (3,10,23,30,47,55,66)}

        def check(marker=hit, site=23, fixups=relocs, jump=0):
            marked = point(bytes([0x75,jump])+marker+b"\xc3",fixups)
            def locations(s):
                return {1:s,2:Symbol("return",s.section,len(s.section.data)-1,3,False)}
            probe._paired({"k":plain},{"k":marked},locations(plain),locations(marked),
                          bss,{1:"k",2:"k"},{2:site})

        check()
        for changes,reason in [({"site":22},"ordinal"),({"marker":b"\x90"+hit[1:]},"log bytes"),
                               ({"jump":len(hit)},"bypasses"),({"jump":3},"bypasses"),
                               ({"fixups":{**relocs,5:(4,plain)}},"storage"),
                               ({"fixups":{**relocs,6:(4,storage)}},"unexpected path log")]:
            with self.subTest(reason=reason), self.assertRaisesRegex(ValueError,reason):
                check(**changes)

    def test_work_relocation_and_exact_delegate(self):
        dest = point(b"\xc3")
        twin = point(b"\xc3")
        twin.name = "other"
        call = point(bytes.fromhex("e8 00000000"),{1:(4,dest)})
        body = dict(linked=dict(start=1024,end=1029),code=[(1024,"e811223344")])
        probe._verify(call,body)
        with self.assertRaisesRegex(ValueError,"missing work relocation"):
            probe._verify(point(call.section.data),body)
        probe._compare(call,call,{})
        probe._delegation(call,dest)
        changed = point(call.section.data,{1:(4,twin)})
        with self.assertRaisesRegex(ValueError,"relocation destination"):
            probe._compare(call,changed,{})
        for bad in (changed,point(bytes.fromhex("e8 01000000"),{1:(4,dest)})):
            with self.assertRaisesRegex(ValueError,"delegate target"):
                probe._delegation(bad,dest)

    def test_branch_growth_allows_only_same_predicate_and_landing(self):
        original = point(bytes.fromhex("75 02"))
        expanded = point(bytes.fromhex("0f85 41010000"))
        probe._compare(original,expanded,{4:327})
        with self.assertRaisesRegex(ValueError,"branch"):
            probe._compare(original,point(bytes.fromhex("0f84 41010000")),{4:327})
        with self.assertRaisesRegex(ValueError,"changed companion operation"):
            probe._compare(point(b"\xc3"),point(b"\x90"),{})
