from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_win64_unwind import analyze

FRAME = """Version: 1
Flags [ (0x0)
FrameRegister: -
PrologSize: 10
0x0A: SAVE_XMM128 reg=XMM6, offset=0x0
0x05: ALLOC_SMALL size=16
0x01: PUSH_NONVOL reg=RSI
"""
CODE = [(0, "pushq %rsi"), (1, "subq $0x10, %rsp"), (5, "vmovaps %xmm6, (%rsp)"),
        (10, "vzeroupper"), (13, "vmovaps (%rsp), %xmm6"), (18, "addq $0x10, %rsp"),
        (22, "popq %rsi"), (23, "retq")]


def inspect(code=CODE, frame=FRAME, tails=None):
    return analyze([(pc, op, "") for pc, op in code], frame, tails or {})


class UnwindTest(unittest.TestCase):
    def test_static_matrix_is_an_explicit_separate_invocation(self):
        from unittest.mock import Mock, patch
        from check_win64_unwind import main
        matrix = Mock()
        matrix.main.return_value = 1
        with patch.dict(sys.modules, {"w1b":matrix}), patch.object(sys, "path", list(sys.path)), \
                patch.object(sys, "argv", ["checker","--static-matrix","--native","out"]):
            with self.assertRaises(SystemExit) as stop:
                main()
        self.assertEqual(stop.exception.code,1)
        matrix.main.assert_called_once_with(["--native","out"])

    def test_stack_and_registers(self):
        actual = inspect()
        self.assertEqual(actual["saves"], {"rsi": 8, "xmm6": 24})
        path, = actual["paths"]
        self.assertFalse(path["violations"])
        self.assertEqual([s["depth"] for s in path["states"]], [24, 24, 24, 8, 0])
        self.assertEqual([s["pending"] for s in path["states"]][-3:], [["rsi"], ["rsi"], []])

    def test_late_cleanup_and_tail(self):
        late = CODE[:-1] + [(23, "vzeroupper"), (26, "retq")]
        self.assertEqual(inspect(late)["paths"][0]["violations"], [23])
        tail = CODE[:-1] + [(23, "jmp 0x1c")]
        self.assertEqual(inspect(tail, tails={23: "sum"})["paths"][0]["target"], "sum")
        with self.assertRaises(ValueError):
            inspect(tail)

    def test_frameless_leaf(self):
        self.assertTrue(inspect([(0, "retq")], None)["leaf"])
        with self.assertRaises(ValueError):
            inspect(CODE, None)
        with self.assertRaises(ValueError):
            inspect([(0, "callq 0x10"), (5, "retq")], None)

    def test_push_only_noncalling_frame(self):
        record = FRAME.split("PrologSize")[0] + """PrologSize: 2
0x02: PUSH_NONVOL reg=RDI
0x01: PUSH_NONVOL reg=RSI
"""
        code = [(0, "pushq %rsi"), (1, "pushq %rdi"), (2, "nop"),
                (3, "popq %rdi"), (4, "popq %rsi"), (5, "retq")]
        self.assertEqual(inspect(code, record)["saves"], {"rsi": 8, "rdi": 16})
        with self.assertRaisesRegex(ValueError, "unaligned frame"):
            inspect(code[:2] + [(2, "callq 0x10")] + code[3:], record)

    def test_broken_records_and_registers(self):
        for record in (FRAME.replace("0x0A:", "0x09:"), FRAME.replace("16", "32"),
                       FRAME.replace("RSI", "RDI"), FRAME.replace("FrameRegister: -", "FrameRegister: RBP")):
            with self.subTest(record=record), self.assertRaises(ValueError):
                inspect(frame=record)
        for i, op in [(3, "vmovaps %xmm1, %xmm15"), (3, "jmp 0x16"),
                      (4, "nop"), (4, "vmovaps 0x10(%rsp), %xmm6"), (6, "popq %rdi")]:
            with self.subTest(op=op), self.assertRaises(ValueError):
                inspect(CODE[:i] + [(CODE[i][0], op)] + CODE[i+1:])
