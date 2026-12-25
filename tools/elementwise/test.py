"""Let unittest discover test files whose hyphens exclude them from its default scan."""
from pathlib import Path


def load_tests(loader, tests, pattern):
    modules = sorted(path.stem for path in Path(__file__).parent.glob("test-*.py"))
    return loader.loadTestsFromNames(modules)
