"""Negative controls for the IR and assembly screens."""

from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path
from runpy import run_path
import unittest
from unittest.mock import patch

checker = run_path(str(Path(__file__).with_name("check-code-generation.py")))
check_memory = checker["check_memory"]
check_x86 = checker["check_x86"]
check_neon = checker["check_neon"]
check_division = checker["check_division"]


class CodeGenerationTest(unittest.TestCase):
    def test_rejects_compiler_cleanup_on_aarch64_before_build(self):
        cases = (("arm64", ["--compiler-cleanup", "AVX2"]),
                 ("x86_64", ["--arch", "aarch64", "--compiler-cleanup", "AVX512"]))
        for host, args in cases:
            unexpected_build = AssertionError("compiler invoked for an unsupported cleanup trial")
            with self.subTest(host=host), patch("platform.machine", return_value=host):
                with patch("sys.argv", ["checker", *args]), patch("subprocess.run", side_effect=unexpected_build):
                    with redirect_stderr(StringIO()) as err, self.assertRaises(SystemExit) as result:
                        checker["main"]()
                self.assertEqual(result.exception.code, 2)
                self.assertIn("--compiler-cleanup requires --arch x86_64", err.getvalue())

    def test_lane_alignment_with_and_without_debug_metadata(self):
        for suffix in ("", ", !dbg !123"):
            load = "%x = load <4 x i16>, ptr %a, align 1" + suffix
            self.assertEqual(check_memory(load), 1)
            for alignment in (2, 16):
                with self.assertRaisesRegex(ValueError, "lane alignment"):
                    check_memory(load.replace("align 1", f"align {alignment}"))
        self.assertEqual(check_memory("%x = load i32, ptr @FEATURES, align 4"), 0)
        with self.assertRaisesRegex(ValueError, "lane alignment"):
            check_memory("store i32 %x, ptr %a")

    def test_intrinsic_operands(self):
        copy = "call void @llvm.memcpy.p0.p0.i64(ptr align 1 %d, ptr readonly align 1 %a, i64 %n, i1 false)"
        self.assertEqual(check_memory(copy), 2)
        for operand in ("%d", "%a"):
            with self.assertRaisesRegex(ValueError, "intrinsic alignment"):
                check_memory(copy.replace(f"align 1 {operand}", f"align 4 {operand}"))
        with self.assertRaisesRegex(ValueError, "intrinsic alignment"):
            check_memory("call void @llvm.memset.p0.i64(ptr align 2 %d, i8 0, i64 %n, i1 false)")
        with self.assertRaisesRegex(ValueError, "fast math"):
            check_memory("%y = call fast float @llvm.sqrt.f32(float %x)")

    def test_x86_features_and_cleanup(self):
        attrs = '"target-cpu"="x86-64" "target-features"="+avx2"'
        body = 'call void asm sideeffect "..."'
        code = "vmovdqu (%rsi), %ymm0\nvzeroupper\nretq"
        check_x86("AVX2", attrs, body, code)
        with self.assertRaisesRegex(ValueError, "incorrect AVX2 pin"):
            check_x86("AVX2", attrs.replace("x86-64", "znver4"), body, code)
        for op in ("andnq", "mulxq", "movbeq", "popcntl"):
            with self.subTest(op=op), self.assertRaisesRegex(ValueError, "unexpected AVX2"):
                check_x86("AVX2", attrs, body, f"{op} %rdx, %rax\n{code}")
        with self.assertRaisesRegex(ValueError, "missing final vzeroupper"):
            check_x86("AVX2", attrs, body, code.replace("retq", "vpxor %ymm0, %ymm0, %ymm0\nretq"))
        with self.assertRaisesRegex(ValueError, "unexpected kernel transfer"):
            check_x86("AVX2", attrs, body, code.replace("retq", "jmp _abort"))
        attrs = attrs.replace("+avx2", "+ssse3")
        for op in ("pminsd", "movdqa"):
            with self.subTest(op=op), self.assertRaises(ValueError):
                check_x86("SSSE3", attrs, body, f"{op} (%rsi), %xmm0")

    def test_outlined_sse2_uses_the_baseline(self):
        body = 'call void asm sideeffect "..."'
        code = "movdqu (%rsi), %xmm0\npminsw %xmm0, %xmm1\nretq"
        check_x86("SSE2", "noinline", body, code)
        for op in ("haddps", "pabsw", "pshufb", "pminsd", "pcmpgtq", "vpxor"):
            with self.subTest(op=op), self.assertRaisesRegex(ValueError, "unexpected"):
                check_x86("SSE2", "noinline", body, code.replace("pminsw", op))
        with self.assertRaisesRegex(ValueError, "unknown x86 tier"):
            check_x86("SSE20", "noinline", body, code)

    def test_neon_inline_boundaries(self):
        block = "bl validate\n//APP\n{}\n//NO_APP\nret"
        self.assertEqual(check_neon(block.format("b.eq .Ltmp1")), 1)
        for op in ("movi.16b v8, #0", "b.eq _abort", "cbnz x3, _abort", "blr x4"):
            with self.subTest(op=op), self.assertRaises(ValueError):
                check_neon(block.format(op))

    def test_avx512_division_masks_only_the_tail(self):
        for op in ("vdivps", "vdivpd"):
            full = f"{op} (%rdx,%rcx,4), %zmm0, %zmm0"
            tail = f"{op} %zmm1, %zmm0, %zmm0"
            mask = " {%k1}"
            check_division(full + "\n" + tail + mask, op)
            for code in (full, full + "\n" + tail, full + mask + "\n" + tail + mask):
                with self.subTest(code=code), self.assertRaises(ValueError):
                    check_division(code, op)


if __name__ == "__main__":
    unittest.main()
