"""The second mask needs its own supervised response even for identical unwind masks."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parent))
import frames
from w1c_frames import Batch, HEADER, RESPONSE


class FrameLaunch(unittest.TestCase):
    def test_launch_identity(self):
        plan = {"launches":{"legacy":{"plain":"a"*64,"masked":"b"*64}}}
        batch = Batch("fixture",fixtures=True)
        batch.expected[3] = 1
        proof = {"live":[[42,"code","90"]]}
        def record(variant):
            ack = frames.IDENTITY.pack(7, int(variant=="masked"), 100, plan["launches"]["legacy"][variant].encode())
            out = ack + HEADER.pack(1,1,512) + RESPONSE.pack(3,1,1)
            return dict(assignment=frames.digest(frames.encode(plan)),group="legacy",variant=variant,
                        pid=7,creation=100,exit=0,out=out.hex(),err="")
        for variant in ("plain","masked"):
            good = record(variant)
            def check(row):
                frames.grade(row,plan,proof,batch,"legacy",variant)
            check(good)
            other = record("plain" if variant=="masked" else "masked")
            for bad in (dict(other,variant=variant),dict(good,pid=8),dict(good,creation=99),
                        dict(good,exit=1),dict(good,err="ab")):
                with self.assertRaises(ValueError):
                    check(bad)
            for pos in (0,4,8,16,79,80,-1):
                payload = bytearray.fromhex(good["out"])
                payload[pos] ^= 1
                with self.subTest(pos=pos),self.assertRaises(ValueError):
                    check(dict(good,out=payload.hex()))
