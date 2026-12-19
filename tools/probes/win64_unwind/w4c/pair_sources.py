"""Reconstruct the two reviewed W4 prerequisite source changes, offline."""
from contextlib import contextmanager
from hashlib import sha1
from io import BytesIO
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parent))
from inventory import ROOT, SOURCE, digest, require

# The source trees and full-index patches reviewed in Gate A (w4_sides.json).
BASE = "100eeeba7db2d71e772b54ee9cf69039c79bf65a"
TREES = {"H0": "4c87c335fdccc582ef849ab9654562b0d20102c6",
         "P": "7d17143fdc8f5f5f354ded7cfb26a682305d4c89", "G": SOURCE}
PATCHES = {"h0-p": "0328c77a2011cd5ef7c8b79bf1e16920be667ea90575522b1f8e6b5f120a9165",
           "p-g": "62a73330b65f765d5e513ce0d90d240ce0b2f418524db67fe9be0d2cd39bb40e"}
PAIRS = {"h0-p": ("H0", "P"), "p-g": ("P", "G")}


def _trees(git, head):
    def src(ref):
        return git("rev-parse", "--verify", ref + ":src").decode().strip()

    h0, g = src(BASE), src(head)
    require(h0 == TREES["H0"] and g == TREES["G"], "unreviewed H0 or HEAD:src")
    # The x86 change only replaces existing paths. P need not exist as a
    # reachable object in a fresh clone. The remaining public guard edit is G.
    git("read-tree", h0)
    entries = git("ls-tree", "-rz", g, "--", "simd/backends/x86")
    git("update-index", "-z", "--index-info", data=entries)
    p = git("write-tree").decode().strip()
    require(p == TREES["P"], "unreviewed reconstructed P")
    trees = {"H0": h0, "P": p, "G": g}
    for experiment, (left, right) in PAIRS.items():
        patch = git("diff", "--full-index", "--no-ext-diff", "--no-textconv",
                    "--src-prefix=a/src/", "--dst-prefix=b/src/", trees[left], trees[right])
        require(digest(patch) == PATCHES[experiment], "source patch " + experiment)
    return trees


def _export(git, tree, destinations):
    # Read original blobs in one batch, bypassing checkout and archive filters.
    files = []
    for entry in git("ls-tree", "-rz", tree).split(b"\0")[:-1]:
        meta, name = entry.split(b"\t", 1)
        mode, kind, oid = meta.split()
        path = Path(name.decode())
        require(mode == b"100644" and kind == b"blob" and not path.anchor and ".." not in path.parts,
                "unexpected source entry " + str(path))
        files.append((oid, path))
    raw = BytesIO(git("cat-file", "--batch", data=b"".join(oid+b"\n" for oid, _ in files)))
    for oid, path in files:
        actual, kind, size = raw.readline().split()
        data = raw.read(int(size))
        require(actual == oid and kind == b"blob" and raw.read(1) == b"\n" and
                sha1(b"blob "+size+b"\0"+data).hexdigest().encode() == oid, "source blob " + str(path))
        for dest in destinations:
            file = dest / path
            file.parent.mkdir(parents=True, exist_ok=True)
            with file.open("xb") as stream:
                stream.write(data)
    require(files and not raw.read(1), "source export extent")


@contextmanager
def repository():
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env.update(GIT_NO_REPLACE_OBJECTS="1", GIT_NO_LAZY_FETCH="1", GIT_ALLOW_PROTOCOL="",
               GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull)
    # Resolve the worktree once. All index and object writes belong to the
    # disposable bare repository, which has no remotes, hooks or shared index.
    objects, head = subprocess.check_output(
        ["git", "rev-parse", "--path-format=absolute", "--git-path", "objects", "--verify", "HEAD^{commit}"],
        cwd=ROOT, env=env, text=True).splitlines()
    with TemporaryDirectory(prefix="w4-pair-") as tmp:
        def git(*args, data=b""):
            return subprocess.check_output(["git", *args], cwd=tmp, env=env, input=data)

        git("init", "--bare", "--quiet", "--object-format=sha1", "--template=")
        env["GIT_ALTERNATE_OBJECT_DIRECTORIES"] = objects
        yield git, head


def _reconstruct(parent):
    with repository() as (git, head):
        trees = _trees(git, head)
        if parent is not None:
            for experiment in PAIRS:
                (parent / experiment).mkdir(parents=True, exist_ok=False)
            for side, tree in trees.items():
                _export(git, tree, [parent / name / side / "src" for name, sides in PAIRS.items()
                                    if side in sides])
        return trees


def verify():
    """Return the checked source IDs. The approved H0 commit must be available locally."""
    return _reconstruct(None)


def exports(parent):
    """Create fresh h0-p/{H0,P}/src and p-g/{P,G}/src trees with independent files."""
    return _reconstruct(Path(parent))
