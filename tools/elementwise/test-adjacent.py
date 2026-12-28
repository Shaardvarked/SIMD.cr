"""Negative controls for the adjacent operations' cross-compile checks."""

import contextlib
import io
from importlib import import_module
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
adjacent = import_module("check-adjacent")


class AdjacentTest(unittest.TestCase):
    def test_local_scratch_does_not_exempt_the_source(self):
        body = """  %array = alloca [32 x float], align 4
  %scratch = getelementptr inbounds [32 x float], ptr %array, i64 0, i64 %i
  store float %v, ptr %scratch, align 4
  call void @llvm.memcpy.p0.p0.i64(ptr align 4 %scratch, ptr readonly align 1 %src, i64 8, i1 false)"""
        self.assertEqual(adjacent.check_accesses("check_sum_Float32", body), 1)
        with self.assertRaisesRegex(ValueError, "caller alignment"):
            adjacent.check_accesses("check_sum_Float32", body.replace("align 1", "align 4"))

    def test_typed_tail_and_descriptor(self):
        body = """  %field = getelementptr inbounds i8, ptr %self, i64 8
  %data = load ptr, ptr %field, align 8
  %lane = getelementptr inbounds i16, ptr %data, i64 %i
  %value = load i16, ptr %lane, align 2"""
        with self.assertRaisesRegex(ValueError, "caller alignment"):
            adjacent.check_accesses('"*Slice(UInt16)@Indexable(T)#[]"', body)
        with self.assertRaisesRegex(ValueError, "caller alignment"):
            adjacent.check_accesses("check_mul_widened_Int16", "  store i32 %x, ptr %dst, align 4")

    def test_instructions(self):
        adjacent.check_instructions(adjacent.AVX2 + adjacent.SHORT + "<", "popcntl %eax, %eax", True)
        adjacent.check_instructions('"*Int32@Int#>>"', "shrxl %edx, %eax, %eax", False)
        with self.assertRaisesRegex(ValueError, "baseline"):
            adjacent.check_instructions('"*SIMD::X86::SSE2::sum_widened"', "pminsd %xmm0, %xmm1", True)
        for code in ("popcntl %eax, %eax", "shrxl %edx, %eax, %eax",
                     "#APP\nvmovdqa (%rax), %ymm0\n#NO_APP", "vmovdqu8 (%rax), %zmm0"):
            with self.subTest(code=code), self.assertRaises(ValueError):
                adjacent.check_instructions(adjacent.AVX2 + "count_byte<", code, False)

    def test_search_in_caller(self):
        block = """#APP
vmovq %rcx, %xmm0
vpbroadcastb %xmm0, %ymm0
vpcmpeqb (%rdi), %ymm0, %ymm1
vpcmpeqb (%rsi), %ymm0, %ymm2
vpmovmskb %ymm1, %eax
vpmovmskb %ymm2, %edx
vzeroupper
#NO_APP
"""
        adjacent.check_instructions("check_find_byte", block + "retq", True)
        for name, code in (("check_count_byte", block),
                           ("check_find_byte", block + "vzeroupper"),
                           ("check_find_byte", block.replace("vzeroupper\n", "")),
                           ("check_find_byte", block.replace("vpmovmskb %ymm2, %edx", "vptest %ymm2, %ymm2")),
                           ("check_find_byte", block.replace("#APP\n", "").replace("#NO_APP\n", ""))):
            with self.subTest(name=name, code=code), self.assertRaisesRegex(ValueError, "baseline"):
                adjacent.check_instructions(name, code, True)

    def test_AVX512_search_in_caller(self):
        block = """#APP
vpbroadcastb %esi, %zmm16
movq $-1, %rcx
vpcmpeqb (%rax), %zmm16, %k1
vpcmpeqb (%rax,%rdx), %zmm16, %k2
kortestq %k2, %k1
je .Ltmp7
kmovq %k2, %rcx
tzcntq %rcx, %rcx
addq %rdx, %rcx
kmovq %k1, %rdi
tzcntq %rdi, %rdi
cmovaeq %rdi, %rcx
.Ltmp7:
#NO_APP
"""
        for generic in (True, False):
            adjacent.check_instructions("check_find_byte", block + "retq", generic)
            for name, code in (("check_count_byte", block),
                               ("check_find_byte", block + "tzcntq %rax, %rax\nvpxorq %zmm16, %zmm16, %zmm16"),
                               ("check_find_byte", block.replace("%zmm16", "%zmm1")),
                               ("check_find_byte", block.replace("addq %rdx, %rcx\n", "")),
                               ("check_find_byte", block.replace("#APP\n", "").replace("#NO_APP\n", ""))):
                with self.subTest(name=name, code=code, generic=generic), self.assertRaises(ValueError):
                    adjacent.check_instructions(name, code, generic)

    def test_reachable_helpers_and_inventories(self):
        # Minimal fragments in the same textual format as the optimized IR.
        ir, asm = [], []

        def emit(name, body, attr=0):
            ir.append(f"define void @{name}() #{attr} {{\n  {body}\n}}")
            asm.append(f"{name}:\nretq\n.Lfunc_end")

        self.assertEqual((len(adjacent.ROOTS), len(adjacent.KERNELS)), (14, 15))
        helper = '"*Slice(UInt16)@Indexable(T)#[]<Int32>:UInt16"'
        emit(helper, "%v = load i16, ptr %src, align 1")
        calls = [f"call void @{helper}()"]
        for sig in sorted(adjacent.KERNELS):
            name = adjacent.AVX2 + sig + ':Nil"'
            pin = 2 if sig.startswith(adjacent.SHORT) else 5 if sig.startswith("byte_position_over_64<") else 1
            emit(name, 'call void asm sideeffect "..."', pin)
            calls.append(f"call void @{name}()")
        for op in sorted(adjacent.SCANS):
            name = adjacent.AVX512 + op + '<Slice(UInt8)>:Int32"'
            emit(name, 'call void asm sideeffect "..."', {"count_byte": 4, "byte_position": 6}.get(op, 3))
            calls.append(f"call void @{name}()")
        for root in sorted(adjacent.ROOTS):
            emit("check_" + root, "\n  ".join(calls) if root == "pack_mask_u16" else "ret void")
        scan = "+avx512f,+avx512bw,+avx512dq,+avx512vl,+bmi2"
        for i, pin in enumerate(("+avx2", "+avx2,+popcnt", scan, scan + ",+popcnt", "+avx2,-vzeroupper", scan + ",-vzeroupper"), 1):
            ir.append(f'attributes #{i} = {{ "target-cpu"="x86-64" "target-features"="{pin}" }}')
        ir, asm = "\n".join(ir), "\n".join(asm)
        with contextlib.redirect_stdout(io.StringIO()):
            adjacent.inspect(ir, asm, "x86_64")
        for old, new, error in (
            ("align 1", "align 2", "caller alignment"),
            ('"x86-64" "target-features"="+avx2"', '"x86-64-v3" "target-features"="+avx2"', "incorrect AVX2 pin"),
            (scan + ",+popcnt", scan, "AVX-512 scanner"),
            (scan + ",-vzeroupper", scan, "AVX-512 scanner"),
            ("+avx2,+popcnt", "+avx2", "incorrect AVX2 pin"),
            ("+avx2,-vzeroupper", "+avx2", "incorrect AVX2 pin"),
            ("check_sum_Float32", "other", "wrapper mismatch"),
            (calls[1], "", "incomplete"),
            (calls[0], "call void @unknown(ptr %a)", "unclassified call"),
            (calls[0], "call void %callback(ptr %a)", "indirect call"),
        ):
            with self.subTest(old=old), self.assertRaisesRegex(ValueError, error):
                adjacent.inspect(ir.replace(old, new), asm, "x86_64")
