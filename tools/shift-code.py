#!/usr/bin/env python3
"""Only on this bench branch. Copies the benchmark with `nop`s that move its code.

  tools/shift-code.py SOURCE TARGET NOPS ARCH

An alignment inside a kernel undoes the first shift for all the code after it, so the
searches get a second one of their own.
"""
import sys

source, target, nops, arch = sys.argv[1:]
jump = "jmp" if arch == "x86_64" else "b"


def shift(name):
    return f'@[NoInline]\ndef {name} : Nil\n  asm("{jump} 1f\n.rept {nops}\nnop\n.endr\n1:" :::: "volatile")\nend\n'


text = open(source).read()
first = text.index("\n") + 1
search = text.index('        same("set of')
text = (text[:first] + shift("code_shift") + shift("search_shift") + "code_shift\n"
        + text[first:search] + "        search_shift\n" + text[search:])
open(target, "w").write(text)
