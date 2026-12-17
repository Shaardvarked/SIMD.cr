"""Check source reconstruction without relying on checkout depth or a cached P."""
from hashlib import sha1, sha256
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import zlib

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pair_sources as sources


def files(root):
    return {p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()}


def fixture(root):
    """Two independent snapshots. Compute P's IDs without storing any new P objects."""
    db = root / ".git"
    (db / "refs").mkdir(parents=True)
    (db / "objects").mkdir()

    def obj(kind, data, store):
        raw = kind + b" %d\0" % len(data) + data
        oid = sha1(raw).hexdigest()
        if store:
            path = db / "objects" / oid[:2] / oid[2:]
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(zlib.compress(raw))
        return oid

    def snapshot(kernel, public, store=True):
        def tree(*entries):
            return obj(b"tree", b"".join(name + b"\0" + bytes.fromhex(oid) for name,oid in entries), store)

        x86 = tree((b"100644 k.cr", obj(b"blob", kernel, store)))
        simd = tree((b"40000 backends", tree((b"40000 x86", x86))),
                    (b"100644 public.cr", obj(b"blob", public, store)))
        src = tree((b"40000 simd", simd))
        commit = obj(b"commit", b"tree " + tree((b"40000 src", src)).encode() +
                     b"\nauthor T <t@example.org> 0 +0000\ncommitter T <t@example.org> 0 +0000\n\ntest\n", store)
        return src, commit

    h0, base = snapshot(b"old\n", b"old\n")
    g, head = snapshot(b"new\n", b"new\n")
    p, _ = snapshot(b"new\n", b"old\n", store=False)
    (db / "HEAD").write_bytes(head.encode() + b"\n")
    env = {k:v for k,v in os.environ.items() if not k.startswith("GIT_")}
    env.update(GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull)
    hashes = {}
    for key, path in (("h0-p", "src/simd/backends"), ("p-g", "src/simd/public.cr")):
        diff = subprocess.check_output(["git", "diff", "--full-index", base, head, "--", path],
                                       cwd=root, env=env)
        hashes[key] = sha256(diff).hexdigest()
    (db / "index").write_bytes(b"must not read this index")
    (root / "src/simd/backends/x86").mkdir(parents=True)
    (root / "src/simd/backends/x86/k.cr").write_bytes(b"local edit\n")
    return dict(ROOT=root, BASE=base, TREES={"H0": h0, "P": p, "G": g}, PATCHES=hashes)


class PairSources(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.repo = self.root / "repo"
        self.out = self.root / "out"
        self.enterContext(patch.multiple(sources, **fixture(self.repo)))

    def test_two_independent_exports_from_git_only(self):
        before = files(self.repo)
        self.assertEqual(sources.verify(), sources.TREES)
        self.assertEqual(sources.exports(self.out), sources.TREES)
        self.assertEqual(files(self.repo), before)
        kernel, public = Path("simd/backends/x86/k.cr"), Path("simd/public.cr")
        for path, k, p in (("h0-p/H0", b"old\n", b"old\n"), ("h0-p/P", b"new\n", b"old\n"),
                           ("p-g/P", b"new\n", b"old\n"), ("p-g/G", b"new\n", b"new\n")):
            self.assertEqual(files(self.out / path / "src"), {kernel: k, public: p})
        (self.out / "h0-p/P/src" / kernel).write_bytes(b"mutated")
        self.assertEqual((self.out / "p-g/P/src" / kernel).read_bytes(), b"new\n")
        with self.assertRaises(FileExistsError):
            sources.exports(self.out)

    def test_reject_each_wrong_tree_and_patch_before_export(self):
        for policy in (sources.TREES, sources.PATCHES):
            for name in list(policy):
                with self.subTest(name=name), patch.dict(policy, {name: "0"*len(policy[name])}):
                    with self.assertRaisesRegex(ValueError, "unreviewed|source patch"):
                        sources.exports(self.out)
                    self.assertFalse(self.out.exists())
