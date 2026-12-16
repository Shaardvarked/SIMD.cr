"""Portable W4 inventory controls. No Windows tools or PE execution required."""
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cpu


FULL = [7, 0x3c081200, 1, 0xc0030020, 0, 1 << 23, 1 << 5, 0xe7]
FEATURES = "sse2 ssse3 sse41 avx2 f16c fma avx512 avx512bf16 avx512fp16".split()
MISSING = [f"fp16_{op}_avx512fp16" for op in "add sub mul div fma".split()]


class InventoryTests(unittest.TestCase):
    def check(self, raw, expected):
        row = cpu.inventory("AuthenticAMD", 0xa20f12, raw)
        self.assertEqual(row["features"], expected)
        self.assertEqual(row["missing_fp16"], [] if "avx512fp16" in expected else MISSING)
        cpu.validate(row)

    def test_collection_protocol(self):
        # Simulate the exact unsigned integers emitted for GenuineIntel.
        packet = [[0x756e6547, 0x49656e69, 0x6c65746e], 0x806f8, FULL]
        with (patch.object(sys, "platform", "win32"),
              patch.dict(cpu.os.environ, clear=True),
              patch.object(Path, "iterdir", return_value=iter(())),
              patch.object(cpu.subprocess, "run") as run):
            run.return_value.stdout = json.dumps(packet).encode()
            row = cpu.collect(Path.cwd())
            self.assertEqual(run.call_count, 2)
        self.assertEqual(row, dict(vendor="GenuineIntel", signature=0x806f8,
                                  cpuid=FULL, features=FEATURES, missing_fp16=[]))
        cpu.validate(row)

    def test_leaf_bounds(self):
        self.check([1, 0, 0, 0, 0, 0, 0, 0], ["sse2"])
        self.check([6, FULL[1], 0, 0, 0, 0, 0, 7], FEATURES[:3] + ["f16c", "fma"])
        self.check([7, FULL[1], 0, FULL[3], 0, FULL[5], 0, FULL[7]], FEATURES[:7] + FEATURES[8:])

    def test_individual_gates(self):
        for register, bits, lost in [
            (1, [9], ["ssse3"]), (1, [19], ["sse41"]),
            (1, [27, 28], FEATURES[3:]), (7, [1, 2], FEATURES[3:]),
            (1, [29], ["f16c"]), (1, [12], ["fma"]),
            (3, [5], ["avx2", *FEATURES[6:]]),
            (3, [16, 17, 30, 31], FEATURES[6:]), (7, [5, 6, 7], FEATURES[6:]),
            (5, [23], ["avx512fp16"]), (6, [5], ["avx512bf16"]),
        ]:
            for bit in bits:
                with self.subTest(register=register, bit=bit):
                    raw = FULL.copy()
                    raw[register] &= ~(1 << bit)
                    if (register, bit) == (1, 27):
                        raw[7] = 0
                    self.check(raw, [name for name in FEATURES if name not in lost])

    def test_invalid_registers(self):
        for index, value in [(0, 0), (0, 6), (2, 0), (1, FULL[1] ^ (1 << 27)),
                             (2, True), (4, -1), (4, 2**32), (7, 2**64), (7, 1.0)]:
            raw = FULL.copy()
            raw[index] = value
            with self.subTest(index=index, value=value), self.assertRaises(ValueError):
                cpu.inventory("GenuineIntel", 0x806f8, raw)

    def test_mismatched_report(self):
        row = cpu.inventory("GenuineIntel", 0x806f8, FULL)
        for change in [dict(features=FEATURES[:-1]), dict(missing_fp16=MISSING),
                       dict(cpuid=FULL[:-1]), dict(cpuid=FULL[:-1] + [7]), dict(signature=True),
                       dict(vendor=""), dict(extra=1)]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                cpu.validate(row | change)
        narrow = cpu.inventory("AuthenticAMD", 0xa20f12, FULL[:-1] + [7])
        with self.assertRaises(ValueError):
            cpu.validate(narrow | dict(missing_fp16=MISSING[:-1]))


if __name__ == "__main__":
    unittest.main()
