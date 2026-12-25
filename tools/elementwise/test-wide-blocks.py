from importlib import import_module
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
codegen = import_module("check-code-generation")

SHIFT = ('  call i64 asm sideeffect "vmovd $8, %xmm15\\0A vpslld %xmm15, %ymm0, %ymm0", '
         '"=&r,r,r,r,r,r,r,r,r,~{ymm0},~{xmm15},~{cc},~{memory}"()')

BRANCH = """
    vmovups (%rdi), %ymm0
    vaddps (%rdx), %ymm0, %ymm1
    je .Lcold
    vzeroupper
    retq
.Lcold:
    vzeroupper
    callq raise_NoReturn
"""


class WideBlocks(unittest.TestCase):
    def test_operands(self):
        name = "*SIMD::X86::AVX2::shift_left_avx2"
        self.assertEqual(codegen.check_wide_blocks(name, SHIFT, "AVX2"), 1)
        for item in ("~{cc},", ",~{memory}", "~{xmm15},", "~{ymm0},", "&", "sideeffect "):
            with self.subTest(item=item), self.assertRaises(ValueError):
                codegen.check_wide_blocks(name, SHIFT.replace(item, ""), "AVX2")
        with self.assertRaises(ValueError):
            codegen.check_wide_blocks(name, SHIFT, "AVX512")
        with self.assertRaises(ValueError):
            codegen.check_wide_blocks(name, SHIFT.replace("~{ymm0}", "~{xmm0}"), "AVX2")

    def test_mixed_width(self):
        for method, inputs in (("xor!<Slice(UInt8)>", "r,r"), ("greater_mask_avx2<Pointer(UInt16)>", "r,r,r")):
            name = "*SIMD::X86::AVX2::" + method
            low = f'  call void asm sideeffect "vmovdqu ($1), %xmm0", "{inputs},~{{xmm0}},~{{memory}}"()\n'
            wide = low.replace("xmm", "ymm")
            self.assertEqual(codegen.check_wide_blocks(name, low + wide, "AVX2"), 2)
            for broken in (wide, wide + wide, low + low):
                with self.subTest(method=method, broken=broken), self.assertRaises(ValueError):
                    codegen.check_wide_blocks(name, broken, "AVX2")

    def test_exit_paths_and_live_sources(self):
        codegen.check_cleanup(BRANCH)
        codegen.check_cleanup("vzeroupper\n" + BRANCH)
        for broken in (BRANCH.replace("vzeroupper\n    call", "call"),
                       BRANCH.replace("retq", "vmovups (%rdi), %ymm1\n    retq"),
                       BRANCH.replace("vaddps", "vzeroupper\n    vaddps"),
                       BRANCH.replace("je .Lcold", "jmp *%rax"),
                       BRANCH.replace("je .Lcold", "movaps %xmm1, %xmm0")):
            with self.subTest(broken=broken), self.assertRaises(ValueError):
                codegen.check_cleanup(broken)
