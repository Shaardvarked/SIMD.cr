"""Offline content and liveness controls. No Crystal, linker or Windows required."""
from pathlib import Path
from hashlib import sha256
import sys
import unittest
from unittest.mock import patch

from iced_x86 import Decoder, Mnemonic

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from w1a_binary import EXECUTE, READ, Section, Symbol
import w1b_identity as identity


def find(probe, selector):
    name, = [n for n in identity.expected(probe) if selector in n]
    return name


# Independent input fixtures, taken from the M1 COFF templates of the
# unchanged parent. LLVM 15 and 23 emit the same bytes for these four.
FIXTURES = {
    "dot_f32_avx2": (
        "c5f857c0c5f057c94831c04d85db745bc5d857e4c5d057edc5fc101482c4c16c591480c5fc58c2c5fc10"
        "5c8220c4c164595c8020c5f458cbc5fc10548240c4c16c59548040c5dc58e2c5fc105c8260c4c164595c"
        "8060c5d458eb4883c0204c39d872b5c5fc58c4c5f458cd4c39c87329c5fc101482c5fc105c8220c4c16c"
        "591480c4c164595c8020c5fc58c2c5f458cb4883c0104c39c872d74c39d0730fc5fc101482c4c16c5914"
        "80c5fc58c2c5fc58c1c4e37d19c201c5f858c2c5f812d0c5f858c2c5f8c6d055c5fa58c2c5f97ec1c5f8"
        "77"),
    "hamming_bits_avx2": (
        "c4c17e6f33c5fe6f3ec5d5efedc5e5efdb4831c9488d81000200004c39d0490f47c2c5ddefe4c4c17e6f"
        "0408c4c17def0409c5fddbcfc5ed71d004c5eddbd7c4e24d00c9c4e24d00d2c5f5fccac5ddfce14883c1"
        "204839c172ccc5ddf6e3c5d5d4ec4c39d172adc4e37d39ec01c5d1d4ecc5d973dd08c5d1d4ecc4e1f97e"
        "eac5f877"),
    "hamming_bits_avx512": (
        "62f1ed48efd24d31c04d39d873236291fe486f04016291fd48ef040262f2fd4855c062f1ed48d4d04983"
        "c0404d39d872dd4885c9743f48c7c00100000048d3e04883e801c4e1fb92c862917fc96f040162917fc9"
        "6f0c0262f1fd48efc162f27d4854c062f1e548efdb62f17d48f6c362f1ed48d4d062f3fd483bd301c5ed"
        "d4d3c4e37d39d301c5e9d4d3c5e173da08c5e9d4d3c4e1f97ed2c5f877"),
    "div_avx512": (
        "4831c04c39c87d6662f17c4810048262f17c48104c820162f17c481054820262f17c48105c820362d17c"
        "485e048062d174485e4c800162d16c485e54800262d164485e5c800362f17c4811048162f17c48114c81"
        "0162f17c481154810262f17c48115c81034883c0404c39c87c9a4c39d07d1e62f17c4810048262d17c48"
        "5e048062f17c481104814883c0104c39d07ce24c39d87d20c4e1fb92ce62f17cc910048262d17cc9100c"
        "8062f17c495ec162f17c49110481c5f877"),
}


def pattern(name):
    return bytes.fromhex(FIXTURES[name.split("::")[-1].split("<")[0]])


def check(probe, name, raw, mode="M1", version="23", relocs=None):
    section = Section(Path("fixture.obj"), 1, ".text", READ | EXECUTE, len(raw), raw)
    if relocs:
        section.relocs.update(relocs)
    symbol = Symbol(name, section, 0, 3, True)
    section.symbols.append(symbol)
    return identity.identity(probe, symbol, list(Decoder(64, raw)), mode=mode, compiler=version)


CLEAR = bytes.fromhex("c5 f8 77")
RET = b"\xc3"
LOAD = bytes.fromhex("c5 fc 10 01")  # vmovups ymm0,[rcx]
USE = bytes.fromhex("c5 fc 58 c0")  # vaddps ymm0,ymm0,ymm0


class InventoryTest(unittest.TestCase):
    def test_exact_typed_names_and_build_helpers(self):
        for p, count in (("codegen", 215), ("adjacent", 17), ("distances", 26)):
            names = sorted(identity.expected(p))
            self.assertEqual(len(names), count)
            self.assertTrue(all(n.startswith("*SIMD::X86::") and ">:" in n for n in names))
            identity.verify_inventory(p, names)
            with self.assertRaisesRegex(ValueError, "identity mismatch"):
                identity.verify_inventory(p, names[:-1] + [names[0]])
            with self.assertRaisesRegex(ValueError, "duplicate"):
                identity.verify_inventory(p, names + [names[0]])
        helpers = identity.helpers("codegen", "M3")
        self.assertEqual(len(helpers), 208)
        self.assertFalse(identity.helpers("codegen", "S1"))
        self.assertFalse(helpers & identity.expected("codegen"))
        complete = identity.expected("codegen") | helpers
        identity.verify_inventory("codegen", complete, mode="M3")
        with self.assertRaisesRegex(ValueError, "identity mismatch"):
            identity.verify_inventory("codegen", complete | {"*SIMD::X86::AVX2::unexpected:Int32"}, mode="M3")

    def test_offset_zero_on_both_compilers(self):
        for selector in ("hamming_bits_avx2<", "hamming_bits_avx512<"):
            name = find("distances", selector)
            row = identity._manifest()["kernels"]["distances"][name]
            for version in ("15", "23"):
                raw = pattern(name)
                count = row["cleanup"] if isinstance(row["cleanup"], int) else row["cleanup"][version + "/M1"]
                value = check("distances", name, raw + CLEAR * (count - 1) + RET, version=version)
                self.assertEqual(value["blocks"][0]["start"], 0)
                self.assertEqual(value["width"], 512 if "512" in selector else 256)

    def test_same_tier_swap_hollow_body_and_unreachable_copy(self):
        name = find("distances", "dot_f32_avx2<")
        raw = pattern(name) + CLEAR + RET
        self.assertEqual(check("distances", name, raw)["width"], 256)
        other = find("distances", "l2_squared_f32_avx2<")
        with self.assertRaisesRegex(ValueError, "content or multiplicity"):
            check("distances", other, raw)
        # Same typed symbol and cleanup count, but only SSE2 instructions.
        with self.assertRaisesRegex(ValueError, "content or multiplicity"):
            check("distances", name, bytes.fromhex("66 0f ef c0") + CLEAR * 2 + RET)
        with self.assertRaisesRegex(ValueError, "unreachable"):
            check("distances", name, RET + raw)
        with self.assertRaisesRegex(ValueError, "multiplicity"):
            check("distances", name, raw[:-1] * 2 + RET)

    def test_source_edits_are_bound_to_the_checkout(self):
        name = find("distances", "dot_f32_avx2<")
        raw = pattern(name) + CLEAR + RET
        original = check("distances", name, raw)
        changed = b"# new comment\n" + (identity.BACKEND / "avx2/distances.cr").read_bytes()
        with patch.object(Path, "read_bytes", return_value=changed):
            current = check("distances", name, raw)
            self.assertEqual(current["source_sha256"], sha256(changed.replace(b"\r\n", b"\n")).hexdigest())
            with self.assertRaisesRegex(ValueError, "unreviewed kernel source"):
                identity.verify_pinned_sources({}, "baseline")
            # Replaying an old source identity against this checkout still fails.
            row = identity._manifest()["kernels"]["distances"][name]
            with patch.object(identity, "_manifest", return_value={"kernels": {"distances": {name: row}}}):
                identity.verify_sources("distances", {name: {"identity": current}})
                with self.assertRaisesRegex(ValueError, "kernel source differs"):
                    identity.verify_sources("distances", {name: {"identity": original}})
            with self.assertRaisesRegex(ValueError, "content or multiplicity"):
                check("distances", find("distances", "l2_squared_f32_avx2<"), raw)

    def test_swar_counts_depend_on_the_build_and_role_only(self):
        for selector in ("hamming_bytes_avx2_swar<", "hamming_bytes_avx512_swar<"):
            name = find("distances", selector)
            row = identity._manifest()["kernels"]["distances"][name]
            for version in ("15", "23"):
                for mode in ("S1", "S2", "S3", "S4", "M1", "M2", "M3"):
                    with patch.object(Path, "read_bytes", side_effect=AssertionError("source-dependent count")):
                        self.assertEqual(identity._layout(row, name, mode, version, baseline=False)[1], 3)
                        old = identity._layout(row, name, mode, version, baseline=True)[1]
                        self.assertEqual(old, 3 if mode in ("S1", "S2") else 2)

    def test_permitted_register_allocation_and_bad_alias(self):
        name = find("distances", "hamming_bytes_avx2_swar<")
        # Distinct input registers RCX and RDX. The early-clobber output
        # EAX is not tied to either input. The reference uses other GPRs.
        raw = bytes.fromhex("c5 fe 6f 01 c5 fd 74 02 c5 fd d7 c0") + CLEAR * 3 + RET
        check("distances", name, raw)
        with self.assertRaisesRegex(ValueError, "content or multiplicity"):
            check("distances", name, raw[:7] + b"\x01" + raw[8:])
        # Swapping both pointers retains the exact register alias pattern.
        # The independently locked mode assignments still distinguish it.
        with self.assertRaisesRegex(ValueError, "unreviewed GPR roles"):
            check("distances", name, raw[:3] + b"\x02" + raw[4:7] + b"\x01" + raw[8:])
        with self.assertRaisesRegex(ValueError, "cleanup sites"):
            check("distances", name, raw[:-4] + RET)

    def test_generated_vector_tail_and_moving_constant(self):
        name = find("distances", "hamming_bytes_avx2_swar<")
        inline = bytes.fromhex("c4 c1 7e 6f 03 c5 fd 74 06 c5 fd d7 e8") + CLEAR + bytes.fromhex("c5 f9 ef c0")
        # The 15 optimized tail's broadcast uses an eight-byte literal at
        # a movable section offset. Keep the value and the width locked.
        tail = bytes.fromhex("c4 e2 7d 59 15 08 00 00 00 c4 e2 7d 32 db "
                             "c5 e5 db da c5 fd d4 c3 c4 e3 7d 39 c1 01")
        raw = inline + tail + CLEAR * 2 + RET
        constants = b"12345678" + (1).to_bytes(8, "little")
        source = Section(Path("fixture.obj"), 2, ".rdata", READ, len(constants), constants)
        relocs = {len(inline)+5: (4, Symbol(".rdata", source, 0, 3, False))}
        good = check("distances", name, raw, "S1", "15", relocs)
        self.assertEqual([i["position"] for i in good["extra_wide"]], ["after"] * 5)
        with self.assertRaisesRegex(ValueError, "vector constant relocation"):
            check("distances", name, raw, "S1", "15")
        with self.assertRaisesRegex(ValueError, "generated vector instructions"):
            check("distances", name, inline + CLEAR * 2 + RET, "S1", "15")
        source.relocs[4] = relocs[len(inline)+5]
        check("distances", name, raw, "S1", "15", relocs)
        source.relocs[4] = (1, relocs[len(inline)+5][1])
        with self.assertRaisesRegex(ValueError, "relocated vector constant"):
            check("distances", name, raw, "S1", "15", relocs)
        source.relocs.clear()
        source.data = bytes(len(constants))
        with self.assertRaisesRegex(ValueError, "generated vector instructions"):
            check("distances", name, raw, "S1", "15", relocs)

    def test_novel_wide_work_and_unrequested_extension(self):
        name = find("distances", "dot_f32_avx2<")
        raw = pattern(name) + CLEAR + RET
        check("distances", name, raw)
        with self.assertRaisesRegex(ValueError, "generated vector instructions"):
            check("distances", name, LOAD + raw)
        with self.assertRaisesRegex(ValueError, "unexpected feature POPCNT"):
            check("distances", name, bytes.fromhex("f3 0f b8 c0") + raw)

    def test_mask_displacement_and_immediate(self):
        name = find("codegen", "AVX512::div_avx512<Pointer(Float32)")
        raw = pattern(name) + CLEAR + RET
        check("codegen", name, raw)
        ops = list(Decoder(64, raw))
        mask = next(i.ip + 3 for i in ops if i.has_op_mask and i.mnemonic == Mnemonic.VDIVPS)
        load = next(i for i in ops if i.mnemonic == Mnemonic.VMOVUPS and i.memory_displacement)
        branch = next(i.next_ip - 1 for i in ops if i.mnemonic == Mnemonic.JGE)
        step = next(i.next_ip - 1 for i in ops if i.mnemonic == Mnemonic.ADD)
        # The EVEX load ends with ModRM, SIB, compressed displacement.
        mutations = {"mask": (mask, 1), "displacement": (load.next_ip-1, 1),
                     "scale": (load.next_ip-2, 64), "register": (load.next_ip-3, 8),
                     "branch": (branch, 1), "immediate": (step, 1)}
        for label, (field, bit) in mutations.items():
            with self.subTest(label=label), self.assertRaisesRegex(ValueError, "content or multiplicity"):
                check("codegen", name, raw[:field] + bytes([raw[field] ^ bit]) + raw[field+1:])


class LivenessTest(unittest.TestCase):
    def test_dirty_transfer_and_cold_path(self):
        valid = LOAD + USE + CLEAR + RET
        identity.check_cleanup(Decoder(64, valid))
        # A new wide definition after the last clear is also dirty.
        for fault in (LOAD + RET, LOAD + CLEAR + LOAD + RET, LOAD + b"\x74\x03" + CLEAR + RET,
                      LOAD + b"\xe8\0\0\0\0" + CLEAR + RET):
            with self.subTest(fault=fault), self.assertRaisesRegex(ValueError, "dirty upper lanes"):
                identity.check_cleanup(Decoder(64, fault))

    def test_missing_successor_or_duplicate(self):
        valid = list(Decoder(64, LOAD + CLEAR + RET))
        identity.check_cleanup(valid)
        with self.assertRaisesRegex(ValueError, "unknown cleanup successor"):
            identity.check_cleanup(valid[:-1])
        with self.assertRaisesRegex(ValueError, "duplicate cleanup"):
            identity.check_cleanup(valid + valid)

    def test_clear_kills_sources_until_redefinition(self):
        identity.check_cleanup(Decoder(64, CLEAR + LOAD + USE + CLEAR + RET))
        with self.assertRaisesRegex(ValueError, "wide source consumed"):
            identity.check_cleanup(Decoder(64, LOAD + CLEAR + USE + CLEAR + RET))
        # One predecessor skips the redefinition.
        with self.assertRaisesRegex(ValueError, "wide source consumed"):
            identity.check_cleanup(Decoder(64, CLEAR + b"\x74\x04" + LOAD + USE + CLEAR + RET))
