import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_codegen import check_mul_handoff


class HandoffTest(unittest.TestCase):
    def test_matching_trace_with_no_handoff_fails(self):
        block = ('call void asm sideeffect "ldr q27 mul v0.4s, v0.4s, v1.4s '
                 'mul v2.4s, v2.4s, v3.4s mul v27.4s, v27.4s, v28.4s str q27", ""()')
        ir = ('define void @check_mul_Int32_binary() #0 {\n' + block +
              '\n}\ndefine void @check_mul_UInt32_binary() #0 {\n'
              'call void @"*SIMD::trace_resolved"()\n'
              'call void @"*SIMD::ARM::NEON::mul_neon"()\n}\n'
              'define void @"*SIMD::ARM::NEON::mul_neon"() #0 {\n' + block + '\n}\n')
        check_mul_handoff(ir)
        with self.assertRaisesRegex(ValueError, "UInt32"):
            check_mul_handoff(ir.replace('call void @"*SIMD::ARM::NEON::mul_neon"()', ''))
