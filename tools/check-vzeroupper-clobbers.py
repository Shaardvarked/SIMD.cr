#!/usr/bin/env python3
"""Static CI gate for x86 inline-asm vzeroupper and ymm/zmm clobber hygiene.

Scans src/SIMD/backends/x86/**/*.cr, tier folders included (or an optional
directory/file argument, searched recursively), and fails
non-zero if:
  1. Any AVX-512 `vzeroupper` asm block omits any of `zmm0..zmm15`;
  2. Any AVX2 `vzeroupper` asm block omits any of `ymm0..ymm15`
     (including rejecting `xmm0..xmm15`);
  3. Any explicit wide register lacks a clobber at least as wide;
  4. A wide operation has no subsequent vzeroupper in the same function
     or macro. This source-order check allows a separate loop epilogue.
     Registers from 16 on need none, because SSE code cannot reach them.
     Control flow and macro expansion still need emitted-code checks.
"""

import re
import sys
from pathlib import Path

ZMM_REQUIRED = {f"zmm{i}" for i in range(16)}
YMM_REQUIRED = {f"ymm{i}" for i in range(16)}
VZEROUPPER_RE = re.compile(r"\bvzeroupper\b", re.IGNORECASE)
WIDE_USE_RE = re.compile(r"%([yz]mm)(\d+\b|\{\{)", re.IGNORECASE)
ZMM_USE_RE = re.compile(r"%zmm(?:\d+\b|\{\{)", re.IGNORECASE)
ASM_COMMENT_RE = re.compile(r"(?:#|//).*$")
# Only the first argument is the feature list. A named cpu: may follow.
TARGET_FEATURE_RE = re.compile(r'TargetFeature\s*\(\s*"([^"]+)"\s*[,)]')
DEF_RE = re.compile(r"^\s*(?:private\s+|protected\s+)?def\b")
MACRO_RE = re.compile(r"^\s*(?:private\s+|protected\s+)?macro\b")
END_RE = re.compile(r"^\s*end\b")
HEREDOC_OPEN_RE = re.compile(r"""<<-(['"]?)([A-Za-z_][A-Za-z0-9_]*)\1""")
PERCENT_PAIRS = {"(": ")", "{": "}", "[": "]", "<": ">", "|": "|"}


def normalize_asm_template(template: str) -> str:
    """Unescape \\n/\\t/\\r inside asm template strings/heredocs and strip x86 # and // comments."""
    out = []
    heredoc_queue = []
    n = len(template)
    i = 0

    def unescape_heredoc_line(line: str, interpolate: bool) -> str:
        if not interpolate:
            return line
        buf = []
        k = 0
        ln = len(line)
        while k < ln:
            c = line[k]
            if c == "{" and k + 1 < ln and line[k + 1] == "{":
                end_interp = line.find("}}", k + 2)
                if end_interp != -1:
                    buf.append(line[k : end_interp + 2])
                    k = end_interp + 2
                    continue
            if c == "\\" and k + 1 < ln:
                nxt = line[k + 1]
                if nxt == "n":
                    buf.append("\n")
                elif nxt == "t":
                    buf.append("\t")
                elif nxt == "r":
                    buf.append("\r")
                elif nxt == "\\":
                    buf.append("\\")
                elif nxt == '"':
                    buf.append('"')
                else:
                    buf.append("\\")
                    buf.append(nxt)
                k += 2
                continue
            buf.append(c)
            k += 1
        return "".join(buf)

    while i < n:
        ch = template[i]
        if ch == "\n":
            out.append("\n")
            i += 1
            while heredoc_queue and i < n:
                tag, interpolate = heredoc_queue[0]
                line_end = template.find("\n", i)
                if line_end == -1:
                    line_end = n
                line = template[i:line_end]
                has_nl = line_end < n
                i = line_end + 1 if has_nl else n
                if re.match(r"^\s*" + re.escape(tag) + r"\s*$", line):
                    heredoc_queue.pop(0)
                    continue
                out.append(unescape_heredoc_line(line, interpolate))
                if has_nl:
                    out.append("\n")
            continue
        if ch == "<" and i + 2 < n and template[i + 1] == "<" and template[i + 2] == "-":
            hm = HEREDOC_OPEN_RE.match(template, i)
            if hm:
                heredoc_queue.append((hm.group(2), hm.group(1) != "'"))
                i = hm.end()
                continue
        if ch == '"':
            i += 1
            while i < n:
                c = template[i]
                if c == "{" and i + 1 < n and template[i + 1] == "{":
                    end_interp = template.find("}}", i + 2)
                    if end_interp != -1:
                        out.append(template[i : end_interp + 2])
                        i = end_interp + 2
                        continue
                if c == "\\" and i + 1 < n:
                    nxt = template[i + 1]
                    if nxt == "n":
                        out.append("\n")
                    elif nxt == "t":
                        out.append("\t")
                    elif nxt == "r":
                        out.append("\r")
                    elif nxt == "\\":
                        out.append("\\")
                    elif nxt == '"':
                        out.append('"')
                    else:
                        out.append("\\")
                        out.append(nxt)
                    i += 2
                    continue
                if c == '"':
                    i += 1
                    break
                out.append(c)
                i += 1
            continue
        out.append(ch)
        i += 1

    unescaped = "".join(out).replace("\r\n", "\n").replace("\r", "\n")
    cleaned_lines = [ASM_COMMENT_RE.sub("", line) for line in unescaped.split("\n")]
    return "\n".join(cleaned_lines)


def extract_asm_blocks(src: str):
    """Yield (start_pos, start_line, raw_body, sections) for each Crystal `asm(...)` block."""
    n = len(src)
    i = 0
    heredoc_queue = []
    while i < n:
        ch = src[i]
        # Newline: consume any queued heredoc bodies
        if ch == "\n":
            i += 1
            while heredoc_queue and i < n:
                tag = heredoc_queue[0]
                line_end = src.find("\n", i)
                if line_end == -1:
                    line_end = n
                line = src[i:line_end]
                i = line_end + 1 if line_end < n else n
                if re.match(r"^\s*" + re.escape(tag) + r"\s*$", line):
                    heredoc_queue.pop(0)
            continue
        # Skip line comments (stop before '\n' so queued heredocs are still consumed)
        if ch == "#":
            while i < n and src[i] != "\n":
                i += 1
            continue
        # Skip double-quoted strings outside asm(...)
        if ch == '"':
            i += 1
            while i < n:
                if src[i] == "\\" and i + 1 < n:
                    i += 2
                    continue
                if src[i] == '"':
                    i += 1
                    break
                i += 1
            continue
        # Skip Crystal char literals ('a', '"', '\'', '\n', '\u{...}', etc.)
        if ch == "'":
            if i + 1 < n and src[i + 1] == "\\":
                j = i + 2
                if j < n:
                    j += 1
                while j < n and src[j] != "'" and src[j] != "\n":
                    j += 1
                if j < n and src[j] == "'":
                    i = j + 1
                    continue
            elif i + 2 < n and src[i + 2] == "'" and src[i + 1] != "\n":
                i += 3
                continue
        # Queue heredoc openers (<<-TAG, <<-'TAG', <<-"TAG")
        if ch == "<" and i + 2 < n and src[i + 1] == "<" and src[i + 2] == "-":
            hm = HEREDOC_OPEN_RE.match(src, i)
            if hm:
                heredoc_queue.append(hm.group(2))
                i = hm.end()
                continue
        # Skip Crystal percent strings (%q(...), %Q(...), %(...), %r(...), %w(...), etc.)
        if ch == "%":
            prev = src[i - 1] if i > 0 else ""
            if not (prev.isalnum() or prev in "_)]}"):
                j = i + 1
                if j < n and src[j] in "qQrwix":
                    j += 1
                open_ch = src[j] if j < n else ""
                close_ch = PERCENT_PAIRS.get(open_ch)
                if close_ch:
                    i = j + 1
                    depth = 1
                    while i < n and depth > 0:
                        c = src[i]
                        if c == "\\" and i + 1 < n:
                            i += 2
                            continue
                        if open_ch != close_ch and c == open_ch:
                            depth += 1
                            i += 1
                            continue
                        if c == close_ch:
                            depth -= 1
                            i += 1
                            continue
                        i += 1
                    continue
        # Match `asm(` with word boundary before `asm`
        if src[i : i + 4] == "asm(" and (i == 0 or not (src[i - 1].isalnum() or src[i - 1] == "_")):
            start_pos = i
            start_line = src.count("\n", 0, start_pos) + 1
            j = i + 4
            depth = 1
            in_str = False
            asm_heredoc_queue = []
            while j < n and depth > 0:
                c = src[j]
                if in_str:
                    if c == "\\" and j + 1 < n:
                        j += 2
                        continue
                    if c == "{" and j + 1 < n and src[j + 1] == "{":
                        end_interp = src.find("}}", j + 2)
                        if end_interp != -1:
                            j = end_interp + 2
                            continue
                    if c == '"':
                        in_str = False
                    j += 1
                    continue
                if c == "\n":
                    j += 1
                    while asm_heredoc_queue and j < n:
                        tag = asm_heredoc_queue[0]
                        line_end = src.find("\n", j)
                        if line_end == -1:
                            line_end = n
                        line = src[j:line_end]
                        j = line_end + 1 if line_end < n else n
                        if re.match(r"^\s*" + re.escape(tag) + r"\s*$", line):
                            asm_heredoc_queue.pop(0)
                    continue
                if c == "#":
                    while j < n and src[j] != "\n":
                        j += 1
                    continue
                if c == "<" and j + 2 < n and src[j + 1] == "<" and src[j + 2] == "-":
                    hm = HEREDOC_OPEN_RE.match(src, j)
                    if hm:
                        asm_heredoc_queue.append(hm.group(2))
                        j = hm.end()
                        continue
                if c == '"':
                    in_str = True
                    j += 1
                    continue
                if c == "(":
                    depth += 1
                elif c == ")":
                    depth -= 1
                j += 1
            body = src[i + 4 : j - 1] if depth == 0 else src[i + 4 :]
            sections = split_asm_sections(body)
            yield start_pos, start_line, body, sections
            i = j
            continue
        i += 1


def split_asm_sections(body: str):
    """Split Crystal asm(...) body on top-level `:` separators."""
    sections = []
    cur = []
    n = len(body)
    i = 0
    paren = 0
    bracket = 0
    brace = 0
    in_str = False
    heredoc_queue = []
    while i < n:
        c = body[i]
        if in_str:
            if c == "{" and i + 1 < n and body[i + 1] == "{":
                end_interp = body.find("}}", i + 2)
                if end_interp != -1:
                    cur.append(body[i : end_interp + 2])
                    i = end_interp + 2
                    continue
            cur.append(c)
            if c == "\\" and i + 1 < n:
                cur.append(body[i + 1])
                i += 2
                continue
            if c == '"':
                in_str = False
            i += 1
            continue
        if c == "\n":
            cur.append(c)
            i += 1
            while heredoc_queue and i < n:
                tag = heredoc_queue[0]
                line_end = body.find("\n", i)
                if line_end == -1:
                    line_end = n
                line = body[i:line_end]
                cur.append(line)
                if line_end < n:
                    cur.append("\n")
                i = line_end + 1 if line_end < n else n
                if re.match(r"^\s*" + re.escape(tag) + r"\s*$", line):
                    heredoc_queue.pop(0)
            continue
        if c == "#":
            while i < n and body[i] != "\n":
                i += 1
            continue
        if c == "<" and i + 2 < n and body[i + 1] == "<" and body[i + 2] == "-":
            hm = HEREDOC_OPEN_RE.match(body, i)
            if hm:
                heredoc_queue.append(hm.group(2))
                cur.append(hm.group(0))
                i = hm.end()
                continue
        if c == '"':
            in_str = True
            cur.append(c)
            i += 1
            continue
        if c == "{" and i + 1 < n and body[i + 1] == "%":
            # Macro tag {% ... %}
            end_tag = body.find("%}", i + 2)
            if end_tag != -1:
                cur.append(body[i : end_tag + 2])
                i = end_tag + 2
                continue
        if c == "(":
            paren += 1
        elif c == ")":
            paren = max(0, paren - 1)
        elif c == "[":
            bracket += 1
        elif c == "]":
            bracket = max(0, bracket - 1)
        elif c == "{":
            brace += 1
        elif c == "}":
            brace = max(0, brace - 1)
        elif c == ":" and paren == 0 and bracket == 0 and brace == 0:
            sections.append("".join(cur))
            cur = []
            i += 1
            continue
        cur.append(c)
        i += 1
    sections.append("".join(cur))
    return sections


def expand_clobber_branches(clobber_sec: str):
    """Return a list of clobber register sets, one per {% if %} / {% else %} branch."""
    tokens = []
    n = len(clobber_sec)
    i = 0
    while i < n:
        c = clobber_sec[i]
        if c == "#":
            while i < n and clobber_sec[i] != "\n":
                i += 1
            continue
        if c == "{" and i + 1 < n and clobber_sec[i + 1] == "%":
            end_tag = clobber_sec.find("%}", i + 2)
            if end_tag != -1:
                tag_body = clobber_sec[i + 2 : end_tag].strip().lstrip("-").rstrip("-").strip()
                if re.match(r"^(?:if|unless)\b", tag_body):
                    tokens.append(("IF",))
                elif re.match(r"^elsif\b", tag_body):
                    tokens.append(("ELSIF",))
                elif re.match(r"^else\b", tag_body):
                    tokens.append(("ELSE",))
                elif re.match(r"^end\b", tag_body):
                    tokens.append(("END",))
                elif re.match(r"^for\b", tag_body):
                    tokens.append(("FOR",))
                i = end_tag + 2
                continue
        if c == '"':
            j = i + 1
            buf = []
            while j < n:
                if clobber_sec[j] == "\\" and j + 1 < n:
                    buf.append(clobber_sec[j + 1])
                    j += 2
                    continue
                if clobber_sec[j] == '"':
                    j += 1
                    break
                buf.append(clobber_sec[j])
                j += 1
            tokens.append(("STR", "".join(buf).lower()))
            i = j
            continue
        i += 1

    def dedup(sets_list):
        seen = set()
        out = []
        for s in sets_list:
            fs = frozenset(s)
            if fs not in seen:
                seen.add(fs)
                out.append(set(fs))
        return out

    def parse_seq(pos):
        current = [set()]
        while pos < len(tokens):
            tok = tokens[pos]
            kind = tok[0]
            if kind in ("ELSIF", "ELSE", "END"):
                break
            if kind == "STR":
                for s in current:
                    s.add(tok[1])
                pos += 1
            elif kind == "IF":
                pos += 1
                branch_sets, pos = parse_seq(pos)
                all_branches = list(branch_sets)
                has_else = False
                while pos < len(tokens) and tokens[pos][0] == "ELSIF":
                    pos += 1
                    e_sets, pos = parse_seq(pos)
                    all_branches.extend(e_sets)
                if pos < len(tokens) and tokens[pos][0] == "ELSE":
                    has_else = True
                    pos += 1
                    else_sets, pos = parse_seq(pos)
                    all_branches.extend(else_sets)
                if pos < len(tokens) and tokens[pos][0] == "END":
                    pos += 1
                if not has_else:
                    all_branches.append(set())
                current = dedup([a | b for a in current for b in all_branches])
            elif kind == "FOR":
                pos += 1
                for_sets, pos = parse_seq(pos)
                if pos < len(tokens) and tokens[pos][0] == "END":
                    pos += 1
                current = dedup([a | b for a in current for b in for_sets])
            else:
                pos += 1
        return current, pos

    branches, _ = parse_seq(0)
    return branches if branches else [set()]


def _strip_crystal_line_comment(line: str) -> str:
    """Strip trailing `#` comment outside double-quoted strings."""
    in_str = False
    i = 0
    n = len(line)
    while i < n:
        c = line[i]
        if in_str:
            if c == "\\" and i + 1 < n:
                i += 2
                continue
            if c == '"':
                in_str = False
            i += 1
            continue
        if c == '"':
            in_str = True
            i += 1
            continue
        if c == "#":
            return line[:i]
        i += 1
    return line


def _count_brackets(line: str):
    """Count `[` and `]` outside double-quoted strings."""
    in_str = False
    opens = 0
    closes = 0
    i = 0
    n = len(line)
    while i < n:
        c = line[i]
        if in_str:
            if c == "\\" and i + 1 < n:
                i += 2
                continue
            if c == '"':
                in_str = False
            i += 1
            continue
        if c == '"':
            in_str = True
            i += 1
            continue
        if c == "[":
            opens += 1
        elif c == "]":
            closes += 1
        i += 1
    return opens, closes


def enclosing_context_is_avx512(src: str, start_pos: int) -> bool:
    """Determine if the enclosing def / @[TargetFeature] for `start_pos` is AVX-512."""
    prefix = src[:start_pos]
    lines = prefix.splitlines()

    # Walk backwards to find the nearest enclosing `def`, stopping if we hit a `macro` first.
    def_idx = None
    for idx in range(len(lines) - 1, -1, -1):
        if MACRO_RE.match(lines[idx]):
            return False
        if DEF_RE.match(lines[idx]):
            def_idx = idx
            break
    if def_idx is None:
        return False

    # Do not leak from a `def` that was already closed before `start_pos`.
    def_indent = len(lines[def_idx]) - len(lines[def_idx].lstrip(" \t"))
    for idx in range(def_idx + 1, len(lines)):
        if END_RE.match(lines[idx]):
            end_indent = len(lines[idx]) - len(lines[idx].lstrip(" \t"))
            if end_indent <= def_indent:
                return False

    # Check body of this def before the asm block for %zmm usage (ignoring # and // comments).
    def_body_lines = [ASM_COMMENT_RE.sub("", line) for line in lines[def_idx:]]
    def_body_before = "\n".join(def_body_lines)
    if ZMM_USE_RE.search(def_body_before):
        return True

    # Walk contiguous blank lines, comments, and single/multi-line @[...] annotations above `def`.
    attr_lines = []
    bracket_depth = 0
    for idx in range(def_idx - 1, -1, -1):
        raw_line = lines[idx]
        if bracket_depth > 0:
            code_part = _strip_crystal_line_comment(raw_line)
            opens, closes = _count_brackets(code_part)
            attr_lines.append(code_part)
            bracket_depth += closes - opens
            if bracket_depth <= 0:
                bracket_depth = 0
            continue

        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        code_part = _strip_crystal_line_comment(raw_line).strip()
        if not code_part:
            continue
        if code_part.endswith("]"):
            opens, closes = _count_brackets(code_part)
            if opens == closes and code_part.startswith("@["):
                attr_lines.append(code_part)
                continue
            if closes > opens:
                attr_lines.append(code_part)
                bracket_depth = closes - opens
                continue
        break

    if attr_lines:
        attr_text = "\n".join(reversed(attr_lines))
        for m in TARGET_FEATURE_RE.finditer(attr_text):
            feat = m.group(1).lower()
            if "avx512" in feat:
                return True
            if "avx2" in feat:
                return False

    return False


def check_file(path: Path):
    src = path.read_text(encoding="utf-8")
    errors = []
    block_count = 0

    # The next cleanup may be in a separate asm statement after the loop.
    # Search in reverse so declarations in other methods cannot cover it.
    cleanup = None
    for start_pos, line, _, sections in reversed(list(extract_asm_blocks(src))):
        block_count += 1
        template = normalize_asm_template(sections[0]).lower()
        wide = list(WIDE_USE_RE.finditer(template))
        resets = list(VZEROUPPER_RE.finditer(template))
        if not wide and not resets:
            continue

        low = [m for m in wide if m[2] == "{{" or int(m[2]) < 16]
        if low and (not resets or low[-1].start() > resets[-1].start()):
            if cleanup is None or any(DEF_RE.match(s) or MACRO_RE.match(s)
                                      for s in src[start_pos:cleanup].splitlines()):
                errors.append(f"{path}:{line}: wide asm missing subsequent vzeroupper")
        if resets:
            cleanup = start_pos

        # A computed register index (stream_loops) can name any of 0..15.
        used = set()
        for match in wide:
            width, number = match.groups()
            if number == "{{":
                used.update(ZMM_REQUIRED if width == "zmm" else YMM_REQUIRED)
            else:
                used.add(width + number)
        avx512 = resets and (ZMM_USE_RE.search(template) or enclosing_context_is_avx512(src, start_pos))
        messages = set()
        for clobbers in expand_clobber_branches(sections[3] if len(sections) > 3 else ""):
            required = set(used)
            label = "wide asm block missing clobbers"
            if resets:
                if avx512 or any(r.startswith("zmm") for r in clobbers):
                    required.update(ZMM_REQUIRED)
                    label = "AVX-512 vzeroupper asm block missing zmm clobbers"
                else:
                    required.update(YMM_REQUIRED)
                    label = "AVX2 vzeroupper asm block missing ymm clobbers"
            covered = clobbers | {"y" + r[1:] for r in clobbers if r.startswith("zmm")}
            missing = sorted(required - covered, key=lambda r: (r[:3], int(r[3:])))
            if missing:
                messages.add(f"{path}:{line}: {label}: {', '.join(missing)}")
        errors.extend(sorted(messages))

    return block_count, errors


def collect_files(targets):
    files = []
    for t in targets:
        p = Path(t)
        if p.is_file():
            files.append(p)
        elif p.is_dir():
            files.extend(sorted(p.rglob("*.cr")))
        else:
            print(f"ERROR: path does not exist: {t}", file=sys.stderr)
            sys.exit(1)
    return files


def main():
    targets = sys.argv[1:] if len(sys.argv) > 1 else ["src/SIMD/backends/x86"]
    files = collect_files(targets)
    if not files:
        print(f"ERROR: no .cr files found in {', '.join(targets)}", file=sys.stderr)
        sys.exit(1)

    total_blocks = 0
    all_errors = []
    for f in files:
        blocks, errs = check_file(f)
        total_blocks += blocks
        all_errors.extend(errs)

    if all_errors:
        for e in all_errors:
            print(f"ERROR: {e}", file=sys.stderr)
        print(
            f"vzeroupper/ymm clobber check FAIL: {len(all_errors)} violation(s) across {len(files)} file(s)",
            file=sys.stderr,
        )
        sys.exit(1)

    print(f"vzeroupper/ymm clobber check PASS ({total_blocks} asm blocks across {len(files)} file(s))")


if __name__ == "__main__":
    main()
