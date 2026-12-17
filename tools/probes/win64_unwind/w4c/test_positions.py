"""Static call ownership includes the return PC of each cold and indirect call."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import production
from w1a_binary import EXECUTE, READ, Section, Symbol


class Positions(unittest.TestCase):
    def setUp(self):
        # push rbx, call helper, pop rbx, ret
        self.linked = bytes.fromhex("53 e8 02000000 5b c3")
        text = Section(Path("trial.obj"), 1, ".text", READ|EXECUTE, 8,
                       bytes.fromhex("53 e8 00000000 5b c3"))
        text.symbols = [Symbol("root", text, 0, 2, True)]
        text.relocs[2] = (4, Symbol("helper", None, 0, 2, True))
        self.g = production.Graph(text.symbols[0])
        self.checks = dict(retention=[0], unwind=[0,1,6,7], relocation=[1],
                           table=[], call=[[1,6]], exit=[[7,6]])
        self.cases = dict(predecessors=[[],[0],[1],[2],[3]], observations=[[2,1,1,6]], mismatches=[])
        self.assertEqual(self.check()["call_sites"], 1)

    def check(self):
        return production.positions._check(self.g, self.linked, self.checks, self.cases, 0x1000)

    def test_wrong_return_or_missing_boundary(self):
        self.checks["call"] = [[1,5]]
        with self.assertRaisesRegex(ValueError,"Gate A calls"):
            self.check()
        self.checks["call"] = [[1,6]]
        self.checks["unwind"].remove(6)
        with self.assertRaisesRegex(ValueError,"Gate A positions"):
            self.check()

    def test_linked_call_became_jump(self):
        self.linked = self.linked.replace(b"\xe8", b"\xe9")
        with self.assertRaisesRegex(ValueError, "instruction boundary"):
            self.check()

    def test_observation_attribution(self):
        for obs in ([], [[2,0,1,6]], [[2,1,1,6]]*2, [[2,1,1,5]]):
            self.cases["observations"] = obs
            with self.assertRaisesRegex(ValueError, "observation"):
                self.check()

    def test_case_predecessors(self):
        # A back edge and two different observations for one call are legal.
        self.cases["predecessors"][1] = [0, 4]
        self.cases["observations"].append([4, 3, 1, 6])
        self.assertEqual(self.check()["observations"], 2)
        for row in ([-1], [5], [4, 4], [True], [1.0]):
            self.cases["predecessors"][1] = row
            with self.subTest(row=row), self.assertRaisesRegex(ValueError, "predecessors"):
                self.check()

    def test_case_mismatches(self):
        self.cases["mismatches"] = [0, 4]
        self.assertEqual(self.check()["predicted_wrong"], 2)
        for row in ([-1], [5], [1, 1], [False], [2.0]):
            self.cases["mismatches"] = row
            with self.subTest(row=row), self.assertRaisesRegex(ValueError, "mismatches"):
                self.check()

    def test_observation_indices(self):
        # Even if a negative subscript would happen to find the right parent.
        for obs in ([-1, 3, 1, 6], [2, True, 1, 6], [2, 1, True, 6], [2, 1, 1, 6.0],
                    [2, 1, 9, None], [2, -1, 1, 6], [1, 2, 1, 6], [1, 1, 1, 6], [5, 1, 1, 6]):
            self.cases["predecessors"][1] = [obs[1]] if obs[0] == 1 else [0]
            self.cases["observations"] = [obs]
            with self.subTest(obs=obs), self.assertRaisesRegex(ValueError, "observation"):
                self.check()

    def test_trace_callback(self):
        # mov rax,[rip+sink], call rax, ret
        self.linked = bytes.fromhex("488b05 00000000 ffd0 c3")
        text = Section(Path("trial.obj"), 1, ".text", READ|EXECUTE, 10, self.linked)
        text.symbols = [Symbol("*SIMD::CPU::trace_dispatch<TEST>", text, 0, 2, True)]
        text.relocs[3] = (4, Symbol("SIMD::CPU::dispatch_sink.0", None, 0, 2, False))
        self.g = production.Graph(text.symbols[0])
        self.checks.update(unwind=[0,7,9], relocation=[0], call=[[7,9]], exit=[[9,7]])
        self.cases.update(observations=[[2,1,7,9]])
        self.assertEqual(self.check()["indirect"], [0x1007])
