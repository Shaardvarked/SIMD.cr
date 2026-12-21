"""Run with python3 -I tools/test_check_win64_epilogues.py."""

from pathlib import Path
from runpy import run_path
import unittest

scan = run_path(str(Path(__file__).with_name("check_win64_epilogues.py")))["scan"]
HEADER = "file.obj: file format coff-x86-64\nDisassembly of section .text:\n"
SWITCH = [
    "pushq %gs:0x10",
    "pushq %gs:0x8",
    "movq %rsp, (%rcx)",
    "movq (%rdx), %rsp",
    "addq $0xa0, %rsp",
    "popq %r15",
    "popq %gs:0x8",
    "popq %gs:0x10",
    "popq %rcx",
    "retq",
]


def check(*ops):
    # Most tests only need mnemonics. The jump-table test uses real bytes.
    code = "".join(f" {i:x}: 90   {op}\n" for i, op in enumerate(ops))
    return scan((HEADER + code).splitlines())


class EpilogueTest(unittest.TestCase):
    def test_permitted_exits(self):
        self.assertEqual(check("vzeroupper", "retq"), (2, 1, 0, []))
        for ops in [
            ["addq $0x48, %rsp  # imm = 72", "popq %rbx", "popq %r13", "retq"],
            ["leaq -0x40(%rbp), %rsp", "rep retq"],
            ["popq %rsi", "jmp 0x8\n # next instruction\n  2: IMAGE_REL_AMD64_REL32 external"],
            ["addq $32, %rsp", "jmpq *(%rax)"],
        ]:
            with self.subTest(ops=ops):
                self.assertEqual(check("vzeroupper", *ops)[2:], (1, []))

    def test_any_intervening_instruction_any_symbol(self):
        for op in [
            "vzeroupper",
            "nop",
            "xorq %rax, %rax",
            "movl $1, %eax",
            "callq *%r10",
            "jmp 0x8",
        ]:
            with self.subTest(op=op):
                _, _, _, errors = check(
                    "retq\n0001 <unlisted>:", "popq %rbx\n0002 <local>:", op, "popq %rsi", "retq"
                )
                self.assertEqual(len(errors), 1)
                self.assertIn("unlisted", errors[0])
                self.assertIn(op, errors[0])

    def test_both_sides_of_the_last_pop(self):
        for tail in (["vzeroupper", "popq %rbx"], ["popq %rbx", "vzeroupper"]):
            self.assertTrue(check("addq $32, %rsp", *tail, "retq")[-1])
        self.assertTrue(check("leaq 0x20(%rsp), %rsp", "retq")[-1])

    def test_unsupported_restores_and_transfers(self):
        for op in ["movq %rbp, %rsp", "leave", "addq %rax, %rsp", "popq (%rax)"]:
            with self.subTest(op=op):
                self.assertTrue(check(op, "vzeroupper", "retq")[-1])
        self.assertTrue(check("popq %rsi", "jmpq *0x20(%rax)")[-1])

    def test_multiple_sections_and_missing_exit(self):
        self.assertTrue(check("popq %rbx")[-1])
        _, returns, _, errors = check(
            "popq %r12\nDisassembly of section .text$other:", "retq", "popq %rdi", "nop", "retq"
        )
        self.assertEqual((returns, len(errors)), (2, 2))

    def test_context_switch_still_checked(self):
        self.assertEqual(check(*SWITCH)[-1], [])
        self.assertTrue(check(*SWITCH[4:])[-1])
        self.assertTrue(check(*SWITCH[:6], "popq %gs:0x10", *SWITCH[7:])[-1])
        self.assertTrue(check(*SWITCH[:-1], "vzeroupper", "retq")[-1])

    def test_inline_jump_table(self):
        code = (
            HEADER
            + """\
  0: 48 8d 05 09 00 00 00 leaq 0x9(%rip), %rax
  7: 48 63 0c 90 movslq (%rax,%rdx,4), %rcx
  b: 48 01 c8 addq %rcx, %rax
  e: ff e0 jmpq *%rax
 10: f0 ff ff ff <unknown>
 14: fe ff ff ff <unknown>
0018 <after>:
 18: 5b popq %rbx
 19: c5 f8 77 vzeroupper
 1c: c3 retq
"""
        )
        instructions, returns, _, errors = scan(code.splitlines())
        self.assertEqual((instructions, returns, len(errors)), (7, 1, 1))
        self.assertIn("after", errors[0])
        with self.assertRaises(ValueError):
            scan(code.replace("fe ff", "fd ff").splitlines())  # middle of addq
        with self.assertRaises(ValueError):
            scan(code.replace("  7:", "  3: IMAGE_REL_AMD64_REL32 .rdata\n  7:").splitlines())

    def test_bad_input(self):
        for text in ("", HEADER, HEADER + "garbage", HEADER.replace("coff", "elf") + "0: c3 retq"):
            with self.assertRaises(ValueError):
                scan(text.splitlines())
        with self.assertRaises(ValueError):
            check("<unknown>", "retq")


if __name__ == "__main__":
    unittest.main()
