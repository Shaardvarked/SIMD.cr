"""Static placement controls. Supply --archive BUILD.zip to also mutate real PEs."""
from pathlib import Path
from struct import pack
import sys
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

import iced_x86 as ix

sys.path.insert(0,str(Path(__file__).resolve().parent))
import status_linked as linked
from commission_observers import _status_sites
from w1a_binary import Image


class Placement(unittest.TestCase):
    def test_unconditional_sample(self):
        # LEA RCX, [RIP+0]; STMXCSR [RAX]; RET
        def check(prefix):
            ops = list(ix.Decoder(64,bytes.fromhex(prefix+" 488d0d00000000 0fae18 c3")))
            linked._dispatch(None,ops,ops[-2],ops[-3].ip,True,None)
        check("7500")
        for prefix in ("750a", "740a", "ffd0", "c3"):
            with self.assertRaisesRegex(ValueError,"bypass|premature"):
                check(prefix)

    def test_outlined_tail(self):
        def check(code):
            ops = list(ix.Decoder(64,bytes.fromhex(code)))
            linked._dispatch(None,ops,ops[-1],ops[-2].ip,False,None)
        check("488d0d00000000 e900010000")
        with self.assertRaisesRegex(ValueError,"unnamed"):
            check("eb07 488d0d00000000 e900010000")

    def test_exit_word_through_spills(self):
        def flow(raw):
            ops = list(ix.Decoder(64,bytes.fromhex(raw)))
            return linked._carry(ops,0,ops[-1].next_ip,None)
        # Store EDX, destroy EDX, reload from the same slot into EAX.
        eax = ix.Register.RAX
        self.assertIn(eax,flow("89542420 31d2 8b442420"))
        self.assertNotIn(eax,flow("89542420 31d2 8b442424"))
        self.assertNotIn(eax,flow("89542420 488944241c 8b442420"))
        self.assertNotIn(eax,flow("89542420 7504 89442420 8b442420"))
        with self.assertRaises(ValueError):
            flow("89542420 50 8b442420")

    def test_control_mask(self):
        def check(mask):
            code = "0fae18 8b45ec 83e0"+mask+" 3d801f0000"
            return linked._control(list(ix.Decoder(64,bytes.fromhex(code))),0,2**64-20)
        self.assertEqual(check("c0"),3)
        with self.assertRaisesRegex(ValueError,"mask"):
            check("80")


def _op(image, ip):
    return ix.Decoder(64,image.read(ip,15,code=True),ip=ip).decode()


def _mutations(image, proof, sites):
    outer = linked._body(image,proof["outer"])
    before = _op(image,sites["outer"][2])
    compare = _op(image,before.next_ip)
    yield "dirty entry", "status comparison", [(compare.next_ip-4,pack("<I",0x1fbf))]
    invoke = _op(image,proof["invoke_call"])
    raise_ip = next(i.near_branch_target for i in outer if i.is_call_near and i.ip!=invoke.ip)
    yield "redirect work", "status invoke", [(invoke.ip+1,pack("<i",raise_ip-invoke.next_ip))]
    cmp = _op(image,proof["comparison"])
    pos = cmp.ip+1
    yield "entry register as exit","exit comparison",[(pos,bytes([image.read(pos,1,code=True)[0]^16]))]
    restored = next(j for j,i in enumerate(outer) if i.ip==sites["outer"][-1])
    first = outer[restored+1]
    last = outer[restored+2]
    if last.op0_kind==ix.OpKind.MEMORY:
        last = outer[restored+3]
    yield "entry slot as exit","status return",[(last.next_ip-1,bytes([first.memory_displacement&255]))]
    branch = _op(image,cmp.next_ip)
    pos = branch.ip+(branch.len==6)
    yield "inverted exit check","exit comparison",[(pos,bytes([image.read(pos,1,code=True)[0]^1]))]
    a,b = (proof["operations"][name] for name in ("FP16.sub","BF16.sub"))
    labels = [_op(image,r["label"]) for r in (a,b)]
    swap = [(x.next_ip-4,pack("<i",y.ip_rel_memory_address-x.next_ip))
            for x,y in (labels,labels[::-1])]
    yield "swapped labels","operation arm",swap
    calls = [_op(image,r["dispatch_site"]) for r in (a,b)]
    swap = [(x.next_ip-4,pack("<i",y.near_branch_target-x.next_ip)) for x,y in (calls,calls[::-1])]
    yield "swapped dispatcher destinations","operation arm",swap
    body = linked._body(image,linked._frame(image,a["dispatch_site"]))
    guard = [i for i in body if i.ip<a["dispatch_site"] and
             i.flow_control==ix.FlowControl.CONDITIONAL_BRANCH][-1]
    pos = guard.ip+(guard.len==6)
    yield "inverted trace gate","trace arm|trace fallback",[(pos,bytes([image.read(pos,1,code=True)[0]^1]))]
    start = _op(image,a["traced"])
    yield "early return","dispatch bypass",[(start.ip,b"\xc3"+b"\x90"*(start.len-1))]
    if a["marker"]!=a["sample"]:
        predicate = [i for i in body if i.ip<guard.ip and i.is_call_near][-1].near_branch_target
        instructions = ix.Decoder(64,image.read(predicate,48,code=True),ip=predicate)
        for code in instructions:
            if code.mnemonic==ix.Mnemonic.RET:
                break
            if code.mnemonic==ix.Mnemonic.SETNE:
                yield "trace predicate inverted","trace predicate",[(code.ip+1,b"\x94")]
        owner = linked._frame(image,a["sample"])
        start = _op(image,owner)
        yield "shared sampler returns early","before shared sample",[
            (start.ip,b"\xc3"+b"\x90"*(start.len-1))]


def exercise(archive):
    """Every altered PE must still pass the original structural discovery unchanged."""
    checks = unittest.TestCase()
    with ZipFile(archive) as z, TemporaryDirectory() as temp:
        path = Path(temp)/"image.bin"
        for mode in ("S1","S2","S3","S4","M1","M2","M3"):
            path.write_bytes(z.read("status/"+mode+"/public.exe"))
            image = Image(path)
            sites = _status_sites(image,mode)
            proof = linked.verify(path,mode,sites)
            checks.assertEqual(len(proof["operations"]),18)
            checks.assertFalse(proof["qualification_credit"])
            checks.assertFalse(proof["executed"])
            count = 0
            for name,why,edits in _mutations(image,proof,sites):
                data = bytearray(image.data)
                for rva,change in edits:
                    section = image.section(rva,len(change),code=True)
                    checks.assertEqual(image.data.count(section.data),1)
                    at = image.data.index(section.data)+rva-section.rva
                    data[at:at+len(change)] = change
                path.write_bytes(data)
                checks.assertEqual(_status_sites(Image(path),mode),sites)
                with checks.assertRaisesRegex(ValueError,why,msg=mode+" "+name):
                    linked.verify(path,mode,sites)
                count += 1
            print(mode,proof["image"],"18 operations,",count,"rejected mutations")


if __name__=="__main__":
    if len(sys.argv)==3 and sys.argv[1]=="--archive":
        exercise(sys.argv[2])
    else:
        unittest.main()
