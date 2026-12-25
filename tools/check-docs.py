#!/usr/bin/env python3
"""Check the relative links and anchors in the Markdown files.

    python3 tools/check-docs.py
    python3 tools/check-docs.py --examples    # also run their Crystal examples

Links must match the exact case of a file name, which macOS alone would not catch.
Links that leave the repository are skipped, since they point at local archives.

If `private-names` exists in the Git directory, one word per line, the check also
fails when any file that Git tracks or would add contains one of them. The list
stays out of the repository because it holds the names that must not be published.
"""

from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
# Every Crystal block on these pages is a complete program.
EXAMPLES = ["README.md", "docs/API.md", "docs/COOKBOOK.md", "docs/OPERATIONS.md"]


def git(*args):
    return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True)


def repository_files():
    listed = git("ls-files", "--cached", "--others", "--exclude-standard", "-z")
    if listed.returncode == 0:
        names = {name for name in listed.stdout.split("\0") if name}
        return sorted(name for name in names if (ROOT / name).is_file())
    # A tree unpacked from `git archive` has no Git directory.
    return sorted(str(p.relative_to(ROOT)) for p in ROOT.rglob("*") if p.is_file())


def without_code_blocks(text):
    lines, fence = [], None
    for line in text.splitlines():
        marker = re.match(r"^\s*(`{3,}|~{3,})", line)
        if marker:
            character = marker.group(1)[0]
            if fence is None:
                fence = character
            elif fence == character:
                fence = None
            lines.append("")
        else:
            lines.append("" if fence else line)
    return "\n".join(lines)


def slug(heading):
    heading = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", heading)
    heading = re.sub(r"<[^>]+>", "", heading).strip().lower()
    return re.sub(r"[^\w\s-]", "", heading).replace(" ", "-")


def anchors(name):
    found, seen = set(), {}
    for line in without_code_blocks((ROOT / name).read_text(encoding="utf-8")).splitlines():
        heading = re.match(r"^\s{0,3}#{1,6}\s+(.*?)\s*#*\s*$", line)
        if heading:
            base = slug(heading.group(1))
            found.add(f"{base}-{seen[base]}" if base in seen else base)
            seen[base] = seen.get(base, 0) + 1
        found.update(re.findall(r'<a\s+(?:id|name)=["\']([^"\']+)["\']', line))
    return found


def check_links(files):
    known = set(files)
    folders = {str(parent) for name in files for parent in Path(name).parents}
    pages = [name for name in files if name.endswith(".md")]
    cache, errors, count = {}, [], 0
    for page in pages:
        text = without_code_blocks((ROOT / page).read_text(encoding="utf-8"))
        text = re.sub(r"`[^`\n]+`", "", text)
        for match in re.finditer(r"(?<!!)\[[^\]]+\]\(([^)]+)\)", text):
            target = match.group(1).strip().split(" ")[0]
            if re.match(r"[a-z]+:", target):
                continue
            count += 1
            path, _, fragment = target.partition("#")
            resolved = os.path.normpath(os.path.join(os.path.dirname(page), path)) if path else page
            if resolved.startswith(".."):
                continue
            if resolved not in known and resolved not in folders:
                errors.append(f"{page}: no file {target}")
            elif fragment and resolved.endswith(".md"):
                if resolved not in cache:
                    cache[resolved] = anchors(resolved)
                if fragment not in cache[resolved]:
                    errors.append(f"{page}: no heading #{fragment} in {resolved}")
    return errors, f"{count} links in {len(pages)} files"


def check_private_names(files):
    folder = git("rev-parse", "--git-common-dir")
    listing = ROOT / folder.stdout.strip() / "private-names"
    if folder.returncode != 0 or not listing.is_file():
        return [], "no private-names list"
    words = [word.strip() for word in listing.read_text(encoding="utf-8").splitlines() if word.strip()]
    pattern = re.compile("|".join(map(re.escape, words)), re.IGNORECASE)
    errors = []
    for name in files:
        if pattern.search(name):
            errors.append(f"{name}: private name in the file name")
        text = (ROOT / name).read_bytes().decode("utf-8", errors="ignore")
        for number, line in enumerate(text.splitlines(), 1):
            if pattern.search(line):
                errors.append(f"{name}:{number}: private name")
    return errors, f"{len(words)} private names searched in {len(files)} files"


def check_examples(_files):
    search = subprocess.check_output(["crystal", "env", "CRYSTAL_PATH"], text=True).strip()
    environment = {**os.environ, "CRYSTAL_PATH": f"{ROOT / 'src'}:{search}"}
    with TemporaryDirectory(prefix="simd-doc-examples-") as folder:
        programs = []
        for page in EXAMPLES:
            text = (ROOT / page).read_text(encoding="utf-8")
            blocks = re.findall(r"```crystal\n(.*?)\n```", text, re.S)
            if not blocks:
                return [f"{page}: no Crystal example found"], "examples"
            for number, code in enumerate(blocks, 1):
                program = Path(folder) / f"{Path(page).stem}_{number}.cr"
                program.write_text(code + "\n", encoding="utf-8")
                programs.append((f"{page}: Crystal example {number}", program))

        def run(item):
            command = ["crystal", "run", "--warnings", "all", "--error-on-warnings", str(item[1])]
            return item[0], subprocess.run(command, env=environment, capture_output=True, text=True)

        with ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(run, programs))
    errors = [f"{name} exited {r.returncode}\n{r.stdout}{r.stderr}" for name, r in results if r.returncode]
    return errors, f"{len(programs)} Crystal examples run from {len(EXAMPLES)} files"


def main():
    checks = [check_links, check_private_names]
    if sys.argv[1:] == ["--examples"]:
        checks.append(check_examples)
    elif sys.argv[1:]:
        sys.exit(f"usage: {sys.argv[0]} [--examples]")
    files = repository_files()
    failures = []
    for check in checks:
        errors, summary = check(files)
        failures += errors
        print(f"{'FAIL' if errors else 'PASS'}: {summary}")
    for error in failures:
        print(f"ERROR: {error}", file=sys.stderr)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
