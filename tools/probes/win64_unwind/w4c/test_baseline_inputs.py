"""Public H1 projection checks without private workspaces or a native host."""
from collections import Counter
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import baseline_abi as abi
import baseline_inputs as inputs
import baseline_plan
from inventory import cpu, digest, encode
from live_image import features
import numerical_plan
import public_process
from test_cpu import FULL


class BaselineInputs(unittest.TestCase):
    def test_all_modes_and_direct_cases(self):
        scopes = baseline_plan.manifest(inputs.PATH)
        self.assertEqual(sum(map(len,scopes.values())),14416)
        program = numerical_plan.load(inputs.PATH)
        public, table = public_process._frozen(inputs.PATH)
        self.assertEqual(table,program["table"])
        self.assertEqual(sum(map(len,program["refs"].values())),1128)
        for mode,scope in scopes.items():
            with self.subTest(mode=mode):
                self.assertEqual(scope,public["scopes"]["baseline/23/"+mode])
                direct = abi.inputs(inputs.PATH,mode)
                entries = [v for v in scope.values() if v["key"][6] == "direct_abi"]
                self.assertEqual(set(direct["targets"]),{v["coordinates"]["object"] for v in entries})
                self.assertEqual(sum(v["count"] for v in entries),
                                 len(direct["seeds"])*sum(len(v["cases"]) for v in direct["targets"].values()))
                for target in direct["targets"].values():
                    self.assertNotIn("location",target)
                    self.assertIn(target["symbol"],program["refs"][mode])

    def test_absent_fma_is_distinct_from_a_feature_mask(self):
        scopes = baseline_plan.manifest(inputs.PATH)
        rows = [v for scope in scopes.values() for v in scope.values() if v["without"]]
        self.assertEqual(Counter(v["key"][6] for v in rows),{"direct_abi":84,"public":14,"witness":14})
        ordinary = cpu.inventory("GenuineIntel",1,FULL)
        reduced = FULL.copy()
        reduced[1] &= ~(1 << 12)
        no_fma = cpu.inventory("GenuineIntel",1,reduced)
        active = {None:features(ordinary)}
        absent = {None:features(no_fma)}
        masked = {"fma":features(ordinary,"fma")}
        for row in rows:
            self.assertEqual(row["key"][4],"bf16_fma_avx512bf16")
            self.assertIsNone(row["mask"])
            self.assertEqual(baseline_plan.eligibility(row,active),["without-fma"])
            self.assertEqual(baseline_plan.eligibility(row,absent),[])
            self.assertEqual(baseline_plan.eligibility(dict(row,mask="fma"),masked),
                             ["avx512","avx512bf16"])

    def test_original_call_order_and_cache_isolation(self):
        catalog = numerical_plan.load(inputs.PATH)
        # Ordered IDs taken from the reviewed numeric/calls.json list.
        self.assertEqual(digest(encode(list(catalog["streams"]))),
                         "3aa0230778ced7db08c278195c3f7bfc4d559157137aaf05b29492a15ed7f791")
        self.assertEqual(sum(v["count"] for v in catalog["streams"].values()),591313)
        catalog["streams"].clear()
        self.assertEqual(len(numerical_plan.load(inputs.PATH)["streams"]),296)

    def test_replaced_file_after_first_read_rejected_by_every_reader(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/inputs.PATH.name
            raw = inputs.PATH.read_bytes()
            path.write_bytes(raw)
            self.assertEqual(abi.inputs(path,"M1")["identity"],"baseline/H1/23/M1")
            path.write_bytes(raw[:-1])
            for reader in (baseline_plan.manifest,public_process._frozen,numerical_plan.load,
                           lambda p:abi.inputs(p,"M1")):
                with self.subTest(reader=reader), self.assertRaisesRegex(ValueError,"changed baseline inputs"):
                    reader(path)
