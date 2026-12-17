"""Actual wire encodings, inert PE fixtures. No observations from a Windows OS."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parent))
from baseline_results import vectors
from recovery_plan import requests
from recovery_wire import header
from test_state_walk import Fixture
from w1c_frames import RESPONSE


class Readback(unittest.TestCase):
    def setUp(self):
        fixture = Fixture("53 4883ec20 31db 4883c420 5b c5f877 c3","01050200 0532 0130")
        self.body = dict(fixture.derive(),key="a"*64)
        self.seal = "b"*64
        self.proof = dict(objects={"kernel":self.body},live=[1])
        batch = requests(self.proof["objects"],self.seal)
        self.header = header(self.proof,batch)
        self.rows = [[k,v,v] for k,v in batch.expected.items()]
        self.perturbation, = [i for i,(k,*_) in enumerate(self.rows) if batch.labels[k][-1]=="adversarial"]

    def read(self,rows):
        response = self.header+b"".join(RESPONSE.pack(*row) for row in rows)
        item, = vectors(self.proof,self.seal,response)
        return item

    def test_exact_states_by_id_and_two_seeds(self):
        clean = self.read(self.rows)
        self.assertEqual(clean,self.read(reversed(self.rows)))
        self.assertEqual([(r[1],r[-3:]) for r in clean[3]],[(0x100b,[7,7,7]),(0x100c,[7,7,7])])
        for i in range(len(self.rows)):
            for seed in (1,2):
                rows = deepcopy(self.rows)
                rows[i][seed] ^= 2
                with self.assertRaises(ValueError):
                    self.read(rows)
        with self.assertRaisesRegex(ValueError,"duplicate"):
            self.read(self.rows[:-1]+self.rows[:1])
        with self.assertRaisesRegex(ValueError,"extent"):
            self.read(self.rows[1:])
        rows = deepcopy(self.rows)
        rows[self.perturbation][0] ^= 1
        with self.assertRaisesRegex(ValueError,"all-save"):
            self.read(rows)

    def test_aslr_neutral_state_hash(self):
        expected = self.read(self.rows)[2]
        self.body["linked"]["start"] += 0x1000
        self.body["linked"]["end"] += 0x1000
        for case in self.body["cases"]:
            case[0] += 0x1000
        with self.assertRaisesRegex(ValueError,"recovery sample"):
            self.read(self.rows)
        batch = requests(self.proof["objects"],self.seal)
        self.assertEqual(expected,self.read([[k,v,v] for k,v in batch.expected.items()])[2])
