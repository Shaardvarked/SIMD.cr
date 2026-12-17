"""Standalone direct response binding, including fresh supervisor receipts."""
import hashlib
import os
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(1, str(Path(__file__).resolve().parents[1]))
import direct_process as protocol
from inventory import encode, digest


class DirectProcess(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.assignment = "a"*64
        self.image = digest(b"executable")
        self.host = protocol.cpu.inventory("AuthenticAMD", 123, [1, 0, 0, 0, 0, 0, 0, 0])
        self.plan = encode(dict(launch=protocol.binding(self.assignment, self.host, "d"*64),
                                inputs={"direct.exe": self.image}))
        self.pid = 12345
        self.creation = 134410002223334445
        self.payload = b"observations"
        (self.root/"plan.json").write_bytes(self.plan)
        self.reply = self.response()
        self.store(self.reply)

    def response(self, **changes):
        # Independent C offsets, including both reserved dwords.
        fields = dict(magic=b"W4DIRECT", pid=self.pid, creation=self.creation,
                      vendor=b"AuthenticAMD", signature=123, xcr0=0,
                      plan=digest(self.plan), image=self.image)
        fields.update(changes)
        data = bytearray(208)
        struct.pack_into("<8sI", data, 0, fields["magic"], fields["pid"])
        struct.pack_into("<Q12sII", data, 16, fields["creation"], fields["vendor"],
                         fields["signature"], 1)
        struct.pack_into("<Q", data, 72, fields["xcr0"])
        data[80:144] = fields["plan"].encode()
        data[144:208] = fields["image"].encode()
        data.extend(self.payload)
        return bytes(data) + hashlib.sha256(data).digest()

    def store(self, data, **changes):
        receipt = dict(plan=digest(self.plan), pid=self.pid, creation=self.creation,
                       exit=0, err="", result=digest(data))
        (self.root/"result.bin").write_bytes(data)
        (self.root/"process.json").write_bytes(encode({**receipt, **changes}))

    def read(self):
        return protocol.verify(self.root, self.plan, digest(self.plan))

    def test_process(self):
        self.assertEqual(self.read()[0], self.payload)
        for change in (dict(pid=True), dict(pid=0), dict(pid=2**32), dict(creation=False),
                       dict(creation=0), dict(creation=2**64), dict(exit=1), dict(err="ff"),
                       dict(result="a"*64), dict(plan="b"*64), dict(added=1)):
            self.store(self.reply, **change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.read()

    def test_foreign_result_with_fresh_receipt(self):
        for key, value in (("magic", b"W4OTHER!"), ("plan", "b"*64), ("image", "c"*64),
                           ("vendor", b"GenuineIntel"), ("signature", 124), ("xcr0", 1),
                           ("pid", self.pid+4), ("creation", self.creation+1)):
            self.store(self.response(**{key:value}))
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "direct launch"):
                self.read()
        # Keep supervisor fields and header but attach foreign sample bytes.
        pos = protocol.HEADER.size
        self.store(self.reply[:pos] + b"other" + self.reply[pos:])
        with self.assertRaisesRegex(ValueError, "child stream checksum"):
            self.read()
        self.store(self.payload)
        with self.assertRaisesRegex(ValueError, "direct launch"):
            self.read()

    def test_preflight(self):
        with self.assertRaisesRegex(ValueError, "preflight changed"):
            protocol.verify(self.root, self.plan, "0"*64)
        for new_job, new_nonce in (("b"*64, "d"*64), (self.assignment, "e"*64)):
            launch = protocol.binding(new_job, self.host, new_nonce)
            changed = encode(dict(launch=launch, inputs={"direct.exe":self.image}))
            (self.root/"plan.json").write_bytes(changed)
            self.store(self.reply, plan=digest(changed))
            with self.assertRaisesRegex(ValueError, "direct launch"):
                protocol.verify(self.root, changed, digest(changed))
        for nonce in ("", "A"*64, "a"*63, True):
            with self.assertRaisesRegex(ValueError, "invalid direct launch"):
                protocol.binding(self.assignment, self.host, nonce)

    def test_parent_commits_plan_before_child(self):
        (self.root/"direct.exe").write_bytes(b"executable")
        output = self.root/"output"
        def creation(child):
            self.assertEqual(child.pid, self.pid)
            return self.creation
        def spawn(*args, **kwargs):
            self.assertEqual(output.read_text(), "direct_plan="+digest(self.plan)+"\n")
            self.assertEqual((self.root/"plan.json").read_bytes(), self.plan)
            self.assertEqual(kwargs["stdin"], protocol.subprocess.PIPE)
            return process
        with (patch.dict(os.environ, GITHUB_OUTPUT=str(output)),
              patch.object(protocol, "creation_time", side_effect=creation),
              patch.object(protocol.subprocess, "Popen", side_effect=spawn) as popen):
            process = popen.return_value
            child = process.__enter__.return_value
            child.pid, child.returncode = self.pid, 0
            child.communicate.return_value = self.reply, b""
            self.assertEqual(protocol.execute(self.root, self.plan), digest(self.plan))
            child.communicate.assert_called_once_with((digest(self.plan)+self.image).encode(), timeout=30)
            self.assertEqual(self.read()[0], self.payload)
