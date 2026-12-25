"""Build-budget source identity checks without compiling the benchmark."""

from pathlib import Path
from runpy import run_path
from tempfile import TemporaryDirectory
import unittest

snapshot = run_path(str(Path(__file__).with_name("budget.py")))["snapshot"]


class BudgetTest(unittest.TestCase):
    def test_fragment_edit_changes_source_fingerprint(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            tree = root / "input"
            for folder in ("src/compiler", "spec", "tools", "examples", "docs"):
                (tree / folder).mkdir(parents=True)
            for name in ("README.md", "shard.yml", "shard.lock", "CHANGELOG.md"):
                (tree / name).touch()
            fragment = tree / "src/compiler/phase.crfrag"
            fragment.write_text("a")
            original = snapshot(tree, root / "before")
            fragment.write_text("b")
            changed = snapshot(tree, root / "after")
            self.assertNotEqual(original["crystal_sources_sha256"], changed["crystal_sources_sha256"])
            fragment.write_text("a")
            self.assertEqual(snapshot(tree, root / "restored"), original)
            self.assertEqual(original["crystal_sources_version"], 2)


if __name__ == "__main__":
    unittest.main()
