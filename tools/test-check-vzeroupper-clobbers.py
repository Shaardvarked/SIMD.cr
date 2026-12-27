"""Run with python3 -I tools/test-check-vzeroupper-clobbers.py."""

from pathlib import Path
from runpy import run_path
from tempfile import TemporaryDirectory
import unittest

check_file = run_path(str(Path(__file__).with_name("check-vzeroupper-clobbers.py")))["check_file"]


class WideOperandTest(unittest.TestCase):
    def check(self, template, clobbers, next_statement=""):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "probe.cr"
            path.write_text(
                f'def example\n  asm("{template}" ::: {clobbers} : "volatile")\n'
                f'{next_statement}\nend\n', encoding="utf-8",
            )
            return "\n".join(check_file(path)[1])

    def test_missing_or_too_narrow(self):
        for template, clobbers, missing in (
            ("vpxor %ymm7, %ymm7, %ymm7", '"memory"', "ymm7"),
            ("vmovdqu ($0), %ymm0", '"xmm0"', "ymm0"),
            ("vmovdqu32 ($0), %zmm7", '"ymm7"', "zmm7"),
            ("vmovdqu ($0), %ymm{{reg}}", '"xmm0"', "ymm15"),
        ):
            with self.subTest(template=template):
                self.assertIn(missing, self.check(template, clobbers))

    def test_cleanup_in_same_method(self):
        template = "vpxor %ymm0, %ymm0, %ymm0"
        regs = ", ".join(f'"ymm{i}"' for i in range(16))
        cleanup = f'  asm("vzeroupper" ::: {regs} : "volatile")'
        self.assertEqual(self.check(template, '"ymm0"', cleanup), "")
        for following in ("", "end\ndef other\n" + cleanup):
            self.assertIn("missing subsequent vzeroupper", self.check(template, '"ymm0"', following))
        self.assertIn("missing subsequent vzeroupper", self.check("vzeroupper\\n" + template, regs))

    def test_registers_from_16_need_no_cleanup(self):
        high = "vpxorq %zmm16, %zmm16, %zmm16"
        self.assertEqual(self.check(high, '"zmm16"'), "")
        self.assertIn("missing clobbers: zmm16", self.check(high, '"memory"'))
        for low in ("%zmm15", "%ymm0", "%zmm{{reg}}"):
            with self.subTest(low=low):
                errors = self.check(f"{high}\\nvmovdqu64 {low}, %zmm16", ", ".join(f'"zmm{i}"' for i in range(17)))
                self.assertIn("missing subsequent vzeroupper", errors)

    def test_zmm_covers_ymm(self):
        regs = ", ".join(f'"zmm{i}"' for i in range(16))
        self.assertEqual(self.check("vmovdqu ($0), %ymm0\\nvzeroupper", regs), "")


class TargetFeatureTest(unittest.TestCase):
    def check(self, annotation, register):
        regs = ", ".join(f'"{register}{i}"' for i in range(16))
        with TemporaryDirectory() as directory:
            path = Path(directory) / "probe.cr"
            # No explicit register operands, so the enclosing annotation is
            # the only way to distinguish AVX-512 from AVX2 for a YMM list.
            path.write_text(
                f"@[TargetFeature({annotation})]\n"
                "def example\n"
                f'  asm("vzeroupper" : : : {regs} : "volatile")\n'
                "end\n",
                encoding="utf-8",
            )
            count, errors = check_file(path)
        self.assertEqual(count, 1)
        return errors

    def test_avx512_requires_zmm(self):
        for annotation in (
            '"+avx512f"',
            '"+avx512f,+avx512bw", cpu: "x86-64"',
            '\n  "+avx512f", # feature\n  cpu: "x86-64",\n',
        ):
            with self.subTest(annotation=annotation):
                errors = self.check(annotation, "ymm")
                self.assertEqual(len(errors), 1)
                self.assertIn("AVX-512 vzeroupper asm block missing zmm clobbers", errors[0])
                self.assertEqual(self.check(annotation, "zmm"), [])

    def test_cpu_name_is_not_a_feature_list(self):
        self.assertEqual(self.check('"+avx2", cpu: "skylake-avx512"', "ymm"), [])


if __name__ == "__main__":
    unittest.main()
