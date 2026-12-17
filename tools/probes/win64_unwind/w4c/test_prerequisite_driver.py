"""Small complete fallback streams and independent negative controls."""
from copy import deepcopy
import gzip
from io import BytesIO
from pathlib import Path
import struct
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prerequisite_driver as driver
from inventory import digest, encode
from live_image import features
import prerequisite_process as process
import prerequisite_stream as wire
import prerequisites as p
from test_prerequisites import fixture, inventory


# Eight reviewed Gate B conversion, dot, L2 and status rows.
TABLE = dict(zip(p.FALLBACK, (
    (0, 0, 0x3f800000, 0, 0),
    (0x80000000, 0, 0x3f800000, 0, 0),
    (0x33800000, 0x33800000, 0x3f7ffffe, 0, 32),
    (0x3f800000, 0x3f800000, 0, 0, 0),
    (0x7f800000,)*3+(0, 0),
    (0x7fc02000,)*3+(1, 1),
    (0xffc02000,)*3+(1, 1),
    (0xffc02000,)*3+(0, 0)), strict=True))
INPUT = bytes.fromhex("003c 0040")
THRESHOLDS = [[1, "base", digest(INPUT), 0x40000000, 0x3f800000]]*763


def fallback(launch):
    host = inventory()
    raw = host["cpuid"]
    word, live = features(host, launch["mask"])
    message = struct.pack("<8sIIQ12IQ64s64s", b"W4PAIR01", 42, 0, 123,
                          *struct.unpack("<III", host["vendor"].encode()), 1,
                          *raw[:7], 0, raw[7], digest(encode(launch)).encode(), launch["image"].encode())
    header = f"{','.join(map(str,raw))}\t{word}\t{live}\t{launch['mask']}\t{str(launch['trace']).lower()}\t42\tG\n"
    state = b"true" if launch["trace"] else b"false"
    data = bytearray(message + header.encode() + b"REJECT FP16.dot_f32 " + state +
                     b"\nREJECT FP16.l2_squared_f32 " + state + b"\n")
    start = len(data)
    scalar = launch["mask"] == "fma,f16c"
    i = 0
    for h, row in TABLE.items():
        for side, (x, y) in enumerate(((h,0x3c00),(0x3c00,h))):
            for op in range(2):
                flag = row[3+op]
                if scalar and flag == 1:
                    flag = 0
                data.extend(struct.pack("<IH7B32xH32xHIII", i, h, 0, op, side, 17, 16,
                                        2 if scalar else 0, 2 if scalar else 1, x, y,
                                        row[op+1], 0x1f80, 0x1f80|flag))
                i += 1
    data.extend(struct.pack("<HB4s6I", 1, 2, INPUT, 0x40000000, 0x1f80, 0x1f80,
                            0x3f800000, 0x1f80, 0x1f80)*763)
    return data, start


class PairDriver(unittest.TestCase):
    def test_stream_truth_and_identity(self):
        for row in p.processes()[-4:]:
            launch = dict(row, image="a"*64)
            data, start = fallback(launch)

            def check(raw):
                return wire.grade(raw, launch, inventory(), digest(encode(launch)),
                                  launch["image"], 42, 123, (TABLE, THRESHOLDS))

            self.assertEqual(check(data).keys(), {"Auto", "threshold/Auto"})
            marker = data.index(b"REJECT ")
            first, second = data[marker:start].splitlines(keepends=True)
            state, opposite = (b"true", b"false") if launch["trace"] else (b"false", b"true")
            for bad in (b"REJECT BOTH\n", second+first, first+first, first, second,
                        first.replace(state, opposite)+second, first+second.replace(state, opposite)):
                with self.assertRaisesRegex(ValueError, "explicit AVX512 rejection"):
                    check(data[:marker] + bad + data[start:])
            # PID, creation time, CPUID, challenge, image, rejection, input
            # order, operation, operand, actual prefix, entry and required flags.
            for offset, reason in ((8,"launch"), (16,"launch"), (32,"launch"), (80,"launch"),
                                   (144,"launch"), (start-4,"rejection"), (start+4,"identity"),
                                   (start+7,"identity"), (start+8,"identity"), (start+13,"operands"),
                                   (start+85,"MXCSR"), (start+24*93+89,"MXCSR"),
                                   (-1,"threshold results")):
                changed = data.copy()
                changed[offset] ^= 1
                with self.subTest(offset=offset), self.assertRaisesRegex(ValueError, reason):
                    check(changed)
            with self.assertRaisesRegex(ValueError, "extra numerical"):
                check(data+b"a")
            with self.assertRaisesRegex(ValueError, "truncated"):
                check(data[:start+1])

    def test_direct_conversion_order_and_flags(self):
        # The actual FP16 table is a separate, digest-checked Gate B input.
        # Alternate two reviewed rows to exercise all 65,536 wire ordinals.
        rows = (TABLE[0x3c00], TABLE[0x7c01])
        table = rows*(p.WORDS//2)
        for tag, path in enumerate(("vex","evex")):
            data = bytearray()
            values = bytearray()
            for i, (bits, _, _, flag, _) in enumerate(table):
                data.extend(struct.pack("<IHBIII", i, i, tag, bits, 0x1f80, 0x1f80|flag))
                values.extend(struct.pack("<II", bits, 0x1f80|flag))
            self.assertEqual(wire._direct(BytesIO(data), table, path), digest(values))
            for offset in (0,4,6,7,11,15):
                data[offset] ^= 1
                with self.assertRaisesRegex(ValueError, "direct widening"):
                    wire._direct(BytesIO(data), table, path)
                data[offset] ^= 1
            with self.assertRaisesRegex(ValueError, "65535"):
                wire._direct(BytesIO(data[:-1]), table, path)

    def test_order_and_nan_payload_parity(self):
        launch = dict(p.processes()[-1], image="a"*64)
        data, start = fallback(launch)
        # h == +1 has identical operands in both positions.
        i, j = start+12*93, start+14*93
        changed = data.copy()
        changed[j+8] = changed[i+8]
        args = (launch, inventory(), digest(encode(launch)), launch["image"], 42, 123, (TABLE, THRESHOLDS))
        with self.assertRaisesRegex(ValueError, "ordered"):
            wire.grade(changed, *args)
        changed = data.copy()
        changed[start+24*93+81] ^= 1
        parity = {}
        wire.compare(parity, "S1", launch, wire.grade(data, *args))
        with self.assertRaisesRegex(ValueError, "raw numerical"):
            wire.compare(parity, "S1", launch, wire.grade(changed, *args))

    def test_stream_receipt(self):
        launch = dict(p.processes()[-2], image="b"*64)
        data, _ = fallback(launch)
        row = dict(seal=digest(encode(launch)), pid=42, created=123, status=0,
                   output=digest(data), error=digest(b""))
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            receipt, payload = root/"process.json", root/"stream.gz"
            receipt.write_bytes(encode(row))
            payload.write_bytes(gzip.compress(data))

            def check():
                return process.read(root, launch, inventory(), (TABLE, THRESHOLDS))

            self.assertEqual(check()["pid"], 42)
            for field, value in (("status", False), ("status", 46), ("output","a"*64),
                                 ("pid", 43), ("created", 124)):
                receipt.write_bytes(encode(dict(row, **{field:value})))
                with self.assertRaises(ValueError):
                    check()
            receipt.write_bytes(encode(row))
            payload.write_bytes(gzip.compress(data)+gzip.compress(b""))
            with self.assertRaisesRegex(ValueError, "compression"):
                check()

    def test_launch_uses_private_runtime_and_replay_needs_no_dll(self):
        with TemporaryDirectory() as tmp:
            parent = Path(tmp)
            private, archive = parent/"run", parent/"archive"
            archive.mkdir()
            key, build = "p-g/S1/17", "p-g/S1/G"
            runtime = {name:digest(name.encode()) for name in ("gc.dll", "iconv-2.dll")}
            plan = dict(cpu=inventory(), runtime=runtime, launches={
                key:dict(build=build, process=p.processes()[-1], cases=["case"])})
            proofs = {build:dict(companion=dict(image=digest(b"probe.exe")))}
            home = private/build
            home.mkdir(parents=True)
            for name in ("probe.exe", *runtime):
                (home/name).write_bytes(name.encode())

            def twin(directory, image, launch):
                self.assertEqual(image, home/"probe.exe")
                data, _ = fallback(launch)
                directory.mkdir(parents=True)
                row = dict(seal=digest(encode(launch)), pid=42, created=123, status=0,
                           output=digest(data), error=digest(b""))
                (directory/"process.json").write_bytes(encode(row))
                (directory/"stream.gz").write_bytes(gzip.compress(data))

            args = archive, plan, proofs, (TABLE,THRESHOLDS)
            with patch.object(process, "_execute", side_effect=twin) as mock:
                observed = process.run(*args, prepared=private)
                mock.assert_called_once()
            self.assertFalse(list(archive.rglob("*.dll")))
            (home/"gc.dll").unlink()
            self.assertEqual(process.run(*args), observed)

    def test_missing_host_and_distinct_experiments(self):
        for pair, count in (("h0-p", 6), ("p-g", 12)):
            for host in (inventory(), inventory(xcr=6)):
                result = driver._scoped(fixture(), driver.pair_sources.TREES,
                                        dict(cpu=host, allocation="a"), pair)
                self.assertEqual(len(result["builds"]), 2)
                self.assertTrue(all(key.startswith(pair+"/") for key in result["builds"]))
                self.assertEqual(len(result["static"]), 2)
                self.assertEqual(len(result["launches"]), 0 if result["missing"] else count)
                self.assertEqual(bool(result["missing"]), bool(result["held_host_cap"]))
        with self.assertRaisesRegex(ValueError, "unsupported"):
            driver._scoped(fixture(), {}, {}, "pilot")

    def test_launch_challenges_and_per_build_identity(self):
        plan = driver._scoped(fixture(), driver.pair_sources.TREES,
                              dict(cpu=inventory(),allocation="a"), "h0-p")
        proofs = {k:dict(companion=dict(image=digest(k.encode()))) for k in plan["builds"]}
        keys = list(plan["launches"])
        challenges = {k:digest(("id/"+k).encode()) for k in keys}
        seals = process.seal(plan, proofs, challenges)
        self.assertEqual(len(seals), 6)
        altered = deepcopy(proofs)
        altered[keys[0].rsplit("/",1)[0]+"/H0"]["companion"]["image"] = "a"*64
        self.assertNotEqual(process.seal(plan, altered, challenges)[keys[0]], seals[keys[0]])
        challenges[keys[0]] = challenges[keys[1]]
        with self.assertRaisesRegex(ValueError, "challenge"):
            process.seal(plan, proofs, challenges)
        del challenges[keys[0]]
        with self.assertRaisesRegex(ValueError, "challenge"):
            process.seal(plan, proofs, challenges)
