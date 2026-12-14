"""Offline direct-entry, x87, feature gating and receipt controls."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import w1c_abi as abi


def snapshot():
    data = bytearray(608)

    def put(p, n, size=8):
        data[p:p+size] = n.to_bytes(size, "little")

    put(0, 0x37f, 2)
    put(24, 0x1f80, 4)
    put(576, 0)  # Offsets from the aligned entry, never absolute addresses.
    for i in range(8):
        put(512+8*i, 0x30517293b4d5f600+i)
    for i in range(6, 16):
        value = 0x0123456789abc000+i
        put(160+i*16, value)
        put(168+i*16, (1 << 64)-1-value)
    return data


def pair(name, mode):
    before = snapshot()
    after = before.copy()
    _, _, _, method, part = abi.ENTRIES[name]
    if method:
        pos, width, bits = abi.oracle(method, part)
        after[pos:pos+width] = bits.to_bytes(width, "little")
    if name == "fault_leak" or name.startswith("unbalanced_") and mode == "M3":
        after[3:5] = b"\x38\x80"
    elif name == "fault_wrapped":
        after[4] = 255
    elif name == "fault_stack":
        after[2:4] = b"\x41\x08"
    elif name in ("fault_df", "fault_mxcsr", "fault_fcw"):
        offset, mask = {"fault_df":(585, 4), "fault_mxcsr":(25, 32), "fault_fcw":(1, 4)}[name]
        after[offset] ^= mask
    elif name.startswith("fault_") or name == "transparent":
        index = 4 if name == "transparent" else abi.REGISTERS.index(name[6:])
        after[512+8*index if index < 8 else 256+16*(index-8)+15] ^= 1
    return before.hex() + " " + after.hex()


def observations(mode, xcr=0xe6):
    proof = dict(adapters={k:dict(start=i*64) for i,k in enumerate(abi.ENTRIES, 1)})
    runs = {}
    for ix,(label, order) in enumerate([("cpu", []), *abi.SEQUENCES.items()]):
        if order and xcr == 6 and abi.ENTRIES[order[0]][0] & 8:
            continue
        nonce = f"{ix:032x}"
        lines = [f"HOST {nonce} 18801000 c0030020 5000 {xcr:x}"]
        for i, (n, arg) in enumerate(zip(order, abi.arguments(order, proof))):
            lines.append(f"CALL {i} " + arg.replace(":", " ") + " " + pair(n, mode))
        if order and abi.ENTRIES[order[0]][2]:
            value = 1/3 if label.startswith("bit_set") else 1.0
            lines.append(f"PUBLIC {abi.packed(value):x}")
        runs[label] = dict(lines=lines, nonce=nonce, image="a"*64)
    return runs, proof


def validate(runs, proof, mode):
    return abi.validate_runs(runs, proof, "a"*64, mode, set())


class ObserverTest(unittest.TestCase):
    def test_static_mask_and_helper(self):
        g = SimpleNamespace(name="transparent", calls={}, tails={0:"fault_r12"},
                            reached=[SimpleNamespace(ip=0)])
        frame = SimpleNamespace(saves={}, fp=None, depth=0)
        abi.transparent(g, frame, "fault_r12")
        with self.assertRaisesRegex(ValueError, "unconsumed x87"):
            abi.transparent(g, frame, "fault_r12", x87=True)
        frame.saves[1] = 8
        with self.assertRaisesRegex(ValueError, "nonvolatile save"):
            abi.transparent(g, frame, "fault_r12")
        frame.saves.clear()
        g.calls[1] = "setter"
        with self.assertRaisesRegex(ValueError, "intervening helper"):
            abi.transparent(g, frame, "fault_r12")

    def test_guarded_tuple_abi(self):
        target = "cosine_parts_f32_avx2"
        for index in range(3):
            self.assertFalse(any("fstp" in s for s in abi.call_shape(target, index, False)))
            self.assertEqual(sum("fstp" in s for s in abi.call_shape(target, index, True)), 1)

    def test_empty_tags_and_wrapped_top_are_different(self):
        good = snapshot()
        self.assertEqual(abi.differences(good, good), [])
        full = good.copy()
        full[4] = 255
        self.assertEqual(abi.differences(good, full), ["ftw"])
        with self.assertRaisesRegex(ValueError, "bad FP seed"):
            abi.differences(full, full)
        after = good.copy()
        after[576] ^= 8
        self.assertEqual(abi.differences(good, after), ["rsp"])
        absolute = bytearray(good)
        absolute[578] = 1
        with self.assertRaisesRegex(ValueError, "relative RSP"):
            abi.differences(absolute, absolute)
        after = good.copy()
        after[24] ^= 0x3f
        self.assertEqual(abi.differences(good, after), [])
        after[24] ^= 0x40
        self.assertEqual(abi.differences(good, after), ["mxcsr"])

    def test_all_entries_and_expected_failures(self):
        for mode in abi.LAYOUTS:
            runs, proof = observations(mode)
            row = validate(runs, proof, mode)
            self.assertEqual((row["targets"], row["executed"], row["samples"]), (26, 40, 164))
            self.assertEqual(row["held"], {})
            self.assertEqual(row["controls"]["transparent"], ["r12"])
            self.assertEqual(row["controls"]["saving"], [])
            self.assertEqual(row["controls"]["fault_wrapped"], ["ftw"])
            for reg in abi.REGISTERS:
                self.assertEqual(row["controls"]["fault_"+reg], [reg])

    def test_os_state_holds_unsupported_calls_only(self):
        runs, proof = observations("M3", 6)
        result = validate(runs, proof, "M3")
        self.assertEqual(set(result["held"]), {n for n in abi.KERNELS if "avx512" in n})
        self.assertEqual(result["status"], "hardware-limited")
        runs["dot_f32_avx512_fma"] = runs["dot_f32_avx2_fma"]
        with self.assertRaisesRegex(ValueError, "ineligible"):
            validate(runs, proof, "M3")

    def test_missing_duplicate_relabel_and_masked_register(self):
        runs, proof = observations("M3")
        label = "cosine_parts_f32_avx2"
        original = runs[label]["lines"][:]
        runs[label]["lines"].pop(5)
        with self.assertRaisesRegex(ValueError, "missing or extra"):
            validate(runs, proof, "M3")
        runs[label]["lines"] = original
        runs[label]["lines"][2] = original[1]
        with self.assertRaisesRegex(ValueError, "wrong ABI entry"):
            validate(runs, proof, "M3")
        runs, proof = observations("M3")
        runs["fault_r12"]["lines"][1] = ("CALL 0 " +
            abi.arguments(["fault_r12"], proof)[0].replace(":", " ") + " " + pair("intact", "M3"))
        with self.assertRaisesRegex(ValueError, "first differences"):
            validate(runs, proof, "M3")
        del runs["fault_r12"]
        with self.assertRaisesRegex(ValueError, "missing supported sequence"):
            validate(runs, proof, "M3")

    def test_stale_response_and_arithmetic(self):
        runs, proof = observations("S1")
        runs["fault_df"]["nonce"] = runs["cpu"]["nonce"]
        with self.assertRaisesRegex(ValueError, "stale or duplicate"):
            validate(runs, proof, "S1")
        runs, proof = observations("S1")
        lines = runs["dot_f32_avx2"]["lines"]
        lines[1] = " ".join(lines[1].split()[:4]) + " " + pair("intact", "S1")
        with self.assertRaisesRegex(ValueError, "arithmetic"):
            validate(runs, proof, "S1")
