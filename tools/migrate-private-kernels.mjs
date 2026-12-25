#!/usr/bin/env node
// Audit and codemod tool for the `compile_family` `private_kernels: true` default flip.
//
// Usage:
//   node tools/migrate-private-kernels.mjs [--root <dir>] [--check] [--apply] [--json]
//
// Modes:
//   --check (default)  Scan for `compile_family` declarations whose generated tier helpers
//                      are called directly without an explicit `private_kernels:` kwarg.
//                      Exits 1 if any migration is needed, 0 if clean.
//   --apply            Insert `private_kernels: false` into each affected `compile_family`
//                      declaration, preserving indentation and formatting.
//   --json             Emit machine-readable JSON report to stdout.

import fs from 'node:fs';
import path from 'node:path';

const args = process.argv.slice(2);
const apply = args.includes('--apply');
const asJSON = args.includes('--json');
const rootIdx = args.indexOf('--root');
const rootDir = path.resolve(rootIdx !== -1 && args[rootIdx + 1] ? args[rootIdx + 1] : process.cwd());

const TIER_SUFFIXES = [
  'avx512_vbmi2', 'avx512_vpopcnt', 'avx512_vnni', 'avx512_vbmi',
  'avx512_fma', 'avx512_cd', 'avx512_ext', 'avx512',
  'avx2_vnni', 'avx2_fma', 'avx2',
  'neon_dotprod', 'neon_i8mm', 'neon',
  'sse41', 'ssse3', 'sse2', 'scalar',
];

function walkCrFiles(dir, out = []) {
  if (!fs.existsSync(dir)) return out;
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    if (entry.name.startsWith('.') || entry.name === 'lib' || entry.name === 'node_modules') continue;
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) walkCrFiles(full, out);
    else if (entry.isFile() && entry.name.endsWith('.cr')) out.push(full);
  }
  return out;
}

const PERCENT_PAIRS = { '(': ')', '{': '}', '[': ']', '<': '>', '|': '|' };

// Mask `#` line comments, `<<-TAG`/`<<-'TAG'`/`<<-"TAG"` heredoc bodies,
// double-quoted string bodies, regex literals, char literals, and Crystal percent strings
// (`%(...)`, `%q(...)`, `%Q(...)`, `%r(...)`, `%{...}`, `%[...]`, `%<...>`, `%|...|`, etc.)
// with spaces while preserving exact character offsets, newlines, and `#{...}` interpolations
// inside interpolating literals (`"..."`, `/.../`, `%r(...)`, `%Q(...)`, `%(...)`, `%x(...)`,
// and non-single-quoted heredocs).
function maskNonCode(src) {
  const n = src.length;
  const out = new Array(n);
  const heredocQueue = [];
  let i = 0;

  function consumeHeredocs() {
    while (heredocQueue.length > 0 && i < n) {
      const { tag, interpolate } = heredocQueue[0];
      const lineStart = i;
      let lineEnd = src.indexOf('\n', lineStart);
      if (lineEnd === -1) lineEnd = n;
      const line = src.slice(lineStart, lineEnd);
      if (new RegExp('^\\s*' + tag + '\\s*$').test(line)) {
        for (let k = lineStart; k < lineEnd; k++) out[k] = ' ';
        i = lineEnd;
        if (i < n && src[i] === '\n') out[i++] = '\n';
        heredocQueue.shift();
        continue;
      }
      if (!interpolate) {
        for (let k = lineStart; k < lineEnd; k++) out[k] = ' ';
        i = lineEnd;
        if (i < n && src[i] === '\n') out[i++] = '\n';
      } else {
        while (i < n && src[i] !== '\n') {
          if (src[i] === '\\' && i + 1 < n) {
            out[i++] = ' ';
            out[i] = src[i] === '\n' ? '\n' : ' ';
            i++;
            continue;
          }
          if (src[i] === '#' && i + 1 < n && src[i + 1] === '{') {
            out[i++] = ' ';
            out[i++] = ' ';
            scanCode(true);
            continue;
          }
          out[i++] = ' ';
        }
        if (i < n && src[i] === '\n') out[i++] = '\n';
      }
    }
  }

  function scanCode(stopOnCloseBrace) {
    let braceDepth = 0;
    while (i < n) {
      const ch = src[i];

      if (ch === '{') {
        braceDepth++;
        out[i++] = ch;
        continue;
      }
      if (ch === '}') {
        if (stopOnCloseBrace && braceDepth === 0) {
          out[i++] = ' ';
          return;
        }
        if (braceDepth > 0) braceDepth--;
        out[i++] = ch;
        continue;
      }

      // Newline: preserve '\n' and consume any queued heredoc bodies.
      if (ch === '\n') {
        out[i++] = '\n';
        consumeHeredocs();
        continue;
      }

      // Line comment `#...`
      if (ch === '#') {
        while (i < n && src[i] !== '\n') {
          out[i++] = ' ';
        }
        continue;
      }

      // Regex literal `/.../` (when `/` follows a non-value token, Crystal keyword, bare call, or start of line/expression)
      if (ch === '/' && src[i + 1] !== '/' && src[i + 1] !== '=') {
        let prev = i - 1;
        while (prev >= 0 && (src[prev] === ' ' || src[prev] === '\t')) prev--;
        const prevCh = prev >= 0 ? src[prev] : '';
        let canStartRegex = false;
        if (prev < 0 || '([{,=;:&|+-*~^<>\n'.includes(prevCh)) {
          canStartRegex = true;
        } else if (prevCh === '!' || prevCh === '?') {
          // `!` / `?` suffixed identifiers (e.g. `get_val! / M.foo_avx2(d, s) / 2`) are value-ending, not regex starters.
          const isIdentSuffix = prev > 0 && /[A-Za-z0-9_]/.test(src[prev - 1]);
          canStartRegex = !isIdentSuffix;
        } else if (/[A-Za-z0-9_]/.test(prevCh)) {
          let wordStart = prev;
          while (wordStart > 0 && /[A-Za-z0-9_]/.test(src[wordStart - 1])) wordStart--;
          const word = src.slice(wordStart, prev + 1);
          const beforeWord = wordStart > 0 ? src[wordStart - 1] : '';
          const isKeyword =
            beforeWord !== '.' &&
            beforeWord !== ':' &&
            ['when', 'if', 'elsif', 'unless', 'return', 'and', 'or', 'not', 'in'].includes(word);
          const isBareCallRegex =
            /^[A-Za-z_]/.test(word) &&
            prev < i - 1 &&
            i + 1 < n &&
            src[i + 1] !== ' ' &&
            src[i + 1] !== '\t' &&
            src[i + 1] !== '\n';
          canStartRegex = isKeyword || isBareCallRegex;
        }
        if (canStartRegex) {
          out[i++] = '/';
          let inClass = false;
          while (i < n) {
            if (src[i] === '\\' && i + 1 < n) {
              out[i++] = ' ';
              out[i] = src[i] === '\n' ? '\n' : ' ';
              i++;
              continue;
            }
            if (src[i] === '#' && i + 1 < n && src[i + 1] === '{') {
              out[i++] = ' ';
              out[i++] = ' ';
              scanCode(true);
              continue;
            }
            if (src[i] === '[') {
              inClass = true;
              out[i++] = ' ';
              continue;
            }
            if (src[i] === ']') {
              inClass = false;
              out[i++] = ' ';
              continue;
            }
            if (!inClass && src[i] === '/') {
              out[i++] = '/';
              break;
            }
            out[i++] = src[i] === '\n' ? '\n' : ' ';
          }
          continue;
        }
      }

      // Double-quoted string literal `"..."` (keep outer quotes; lex `#{...}` interpolations).
      if (ch === '"') {
        out[i++] = '"';
        while (i < n) {
          const c = src[i];
          if (c === '\\' && i + 1 < n) {
            out[i++] = ' ';
            out[i] = src[i] === '\n' ? '\n' : ' ';
            i++;
            continue;
          }
          if (c === '#' && i + 1 < n && src[i + 1] === '{') {
            out[i++] = ' ';
            out[i++] = ' ';
            scanCode(true);
            continue;
          }
          if (c === '"') {
            out[i++] = '"';
            break;
          }
          out[i++] = c === '\n' ? '\n' : ' ';
        }
        continue;
      }

      // Char literal `'x'`, `'"'`, `'\''`, `'\n'`, `'\u{...}'`
      if (ch === "'") {
        if (i + 1 < n && src[i + 1] === '\\') {
          let j = i + 2;
          if (j < n) j++;
          while (j < n && src[j] !== "'" && src[j] !== '\n') j++;
          if (j < n && src[j] === "'") {
            out[i] = "'";
            for (let k = i + 1; k < j; k++) out[k] = ' ';
            out[j] = "'";
            i = j + 1;
            continue;
          }
        } else if (i + 2 < n && src[i + 2] === "'" && src[i + 1] !== '\n') {
          out[i] = "'";
          out[i + 1] = ' ';
          out[i + 2] = "'";
          i += 3;
          continue;
        }
      }

      // Heredoc opener `<<-TAG`, `<<-'TAG'`, `<<-"TAG"`
      if (ch === '<' && src[i + 1] === '<' && src[i + 2] === '-') {
        const hm = /^<<-(['"]?)([A-Za-z_][A-Za-z0-9_]*)\1/.exec(src.slice(i));
        if (hm) {
          heredocQueue.push({ tag: hm[2], interpolate: hm[1] !== "'" });
          for (let k = 0; k < hm[0].length; k++) out[i + k] = hm[0][k];
          i += hm[0].length;
          continue;
        }
      }

      // Crystal percent strings/literals: `%(...)`, `%q(...)`, `%Q(...)`, `%r(...)`, `%{...}`, `%[...]`, `%<...>`, etc.
      if (ch === '%') {
        const prev = i > 0 ? src[i - 1] : '';
        const canStartPercent = !/[A-Za-z0-9_)\]}]/.test(prev);
        if (canStartPercent) {
          let j = i + 1;
          let mod = '';
          if (j < n && /[qQrwix]/.test(src[j])) {
            mod = src[j];
            j++;
          }
          const open = j < n ? src[j] : '';
          const close = PERCENT_PAIRS[open];
          if (close) {
            const interpolate = mod === '' || mod === 'Q' || mod === 'r' || mod === 'x';
            // Keep outer `"` placeholder at start and end so token-boundary checks know this was a value literal.
            out[i] = '"';
            for (let k = i + 1; k <= j; k++) out[k] = ' ';
            i = j + 1;
            let depth = 1;
            while (i < n && depth > 0) {
              const c = src[i];
              if (c === '\\' && i + 1 < n) {
                out[i++] = ' ';
                out[i] = src[i] === '\n' ? '\n' : ' ';
                i++;
                continue;
              }
              if (interpolate && c === '#' && i + 1 < n && src[i + 1] === '{') {
                out[i++] = ' ';
                out[i++] = ' ';
                scanCode(true);
                continue;
              }
              if (open !== close && c === open) {
                depth++;
                out[i++] = ' ';
                continue;
              }
              if (c === close) {
                depth--;
                out[i++] = depth === 0 ? '"' : ' ';
                continue;
              }
              out[i++] = c === '\n' ? '\n' : ' ';
            }
            continue;
          }
        }
      }

      out[i++] = ch;
    }
  }

  scanCode(false);
  return out.join('');
}

// Track enclosing Crystal `module`/`class`/`struct` namespace scopes across `scanSrc`.
// Returns sorted `{ pos, scope }` events whenever the active namespace changes.
function scanScopes(scanSrc) {
  const n = scanSrc.length;
  const stack = []; // { kind: 'ns' | 'lib' | 'other', name?: string, rooted?: boolean }
  const events = [{ pos: 0, scope: '' }];
  let lastScope = '';

  function currentScope() {
    let startIdx = 0;
    for (let k = stack.length - 1; k >= 0; k--) {
      if (stack[k].kind === 'ns' && stack[k].rooted) {
        startIdx = k;
        break;
      }
    }
    const parts = [];
    for (let k = startIdx; k < stack.length; k++) {
      if (stack[k].kind === 'ns' && stack[k].name) parts.push(stack[k].name);
    }
    return parts.join('::');
  }

  function recordScope(pos) {
    const s = currentScope();
    if (s !== lastScope) {
      lastScope = s;
      events.push({ pos, scope: s });
    }
  }

  function inLib() {
    return stack.length > 0 && stack[stack.length - 1].kind === 'lib';
  }

  function isPrefixModifierPos(tokStart) {
    let k = tokStart - 1;
    while (k >= 0 && (scanSrc[k] === ' ' || scanSrc[k] === '\t')) k--;
    if (k < 0 || scanSrc[k] === '\n') return true;
    const ch = scanSrc[k];
    if (';([{,=><+-*/%&|^!~?:'.includes(ch)) return true;
    if (/[A-Za-z0-9_]/.test(ch)) {
      let ws = k;
      while (ws > 0 && /[A-Za-z0-9_]/.test(scanSrc[ws - 1])) ws--;
      const prevWord = scanSrc.slice(ws, k + 1);
      const beforePrev = ws > 0 ? scanSrc[ws - 1] : '';
      if (
        beforePrev !== '.' &&
        beforePrev !== ':' &&
        ['then', 'else', 'do', 'begin', 'ensure', 'rescue', 'and', 'or', 'not'].includes(prevWord)
      ) {
        return true;
      }
    }
    return false;
  }

  function isPrecededByAbstract(tokStart) {
    let k = tokStart - 1;
    while (k >= 0 && (scanSrc[k] === ' ' || scanSrc[k] === '\t')) k--;
    if (k < 0) return false;
    let ws = k;
    while (ws > 0 && /[A-Za-z0-9_]/.test(scanSrc[ws - 1])) ws--;
    const prevWord = scanSrc.slice(ws, k + 1);
    return prevWord === 'abstract' && (ws === 0 || !/[A-Za-z0-9_.:]/.test(scanSrc[ws - 1]));
  }

  let i = 0;
  while (i < n) {
    const ch = scanSrc[i];
    // Skip Crystal macro tags `{% ... %}` and `{{ ... }}`
    if (ch === '{' && i + 1 < n && (scanSrc[i + 1] === '%' || scanSrc[i + 1] === '{')) {
      const closeSeq = scanSrc[i + 1] === '%' ? '%}' : '}}';
      const endTag = scanSrc.indexOf(closeSeq, i + 2);
      if (endTag !== -1) {
        i = endTag + 2;
        continue;
      }
    }
    if (/[A-Za-z_]/.test(ch)) {
      const tokStart = i;
      i++;
      while (i < n && /[A-Za-z0-9_]/.test(scanSrc[i])) i++;
      const tokEnd = i;
      const word = scanSrc.slice(tokStart, tokEnd);
      const prevCh = tokStart > 0 ? scanSrc[tokStart - 1] : '';
      const nextCh = tokEnd < n ? scanSrc[tokEnd] : '';

      // Skip method calls (`.end`), symbols (`:end`), ivars (`@end`), gvars (`$end`),
      // named args (`end:`), and `?`/`!` suffixed identifiers (`end?`).
      if (prevCh === '.' || prevCh === ':' || prevCh === '@' || prevCh === '$') continue;
      if (nextCh === '?' || nextCh === '!') continue;
      if (nextCh === ':' && scanSrc[tokEnd + 1] !== ':') continue;

      if (word === 'module' || word === 'class' || word === 'struct') {
        const cm = /^[ \t]+((?:::)?[A-Z]\w*(?:::[A-Z]\w*)*)/.exec(scanSrc.slice(tokEnd));
        if (cm) {
          const rawName = cm[1];
          const rooted = rawName.startsWith('::');
          const cleanName = rooted ? rawName.slice(2) : rawName;
          stack.push({ kind: 'ns', name: cleanName, rooted });
          i = tokEnd + cm[0].length;
          recordScope(i);
        } else {
          stack.push({ kind: 'other' });
        }
      } else if (word === 'lib') {
        stack.push({ kind: 'lib' });
      } else if (word === 'def') {
        if (!isPrecededByAbstract(tokStart)) {
          stack.push({ kind: 'other' });
        }
      } else if (word === 'fun') {
        if (!inLib()) {
          stack.push({ kind: 'other' });
        }
      } else if (
        word === 'macro' || word === 'case' || word === 'begin' ||
        word === 'enum' || word === 'union' || word === 'annotation' ||
        word === 'select' || word === 'do'
      ) {
        stack.push({ kind: 'other' });
      } else if (word === 'if' || word === 'unless' || word === 'while' || word === 'until') {
        if (isPrefixModifierPos(tokStart)) {
          stack.push({ kind: 'other' });
        }
      } else if (word === 'end') {
        if (stack.length > 0) {
          const popped = stack.pop();
          if (popped.kind === 'ns') {
            recordScope(tokEnd);
          }
        }
      }
      continue;
    }
    i++;
  }

  return events;
}

function scopeAt(scopeEvents, pos) {
  let lo = 0;
  let hi = scopeEvents.length - 1;
  while (lo < hi) {
    const mid = (lo + hi + 1) >> 1;
    if (scopeEvents[mid].pos <= pos) lo = mid;
    else hi = mid - 1;
  }
  return scopeEvents[lo].scope;
}

// Return the last non-whitespace character in `scanSrc` strictly before `pos`.
function prevNonWsChar(scanSrc, pos) {
  let k = pos - 1;
  while (k >= 0 && /\s/.test(scanSrc[k])) k--;
  return k >= 0 ? scanSrc[k] : '';
}

// Find every `compile_family :name ... do` / `compile_family(:name, ...) do` / `{ ... }` declaration
// and locate the exact insertion anchor for `private_kernels: false`.
function findCompileFamilies(relPath, src, scanSrc, scopeEvents) {
  const results = [];
  const re = /\bcompile_family(?:\s+|\s*\(\s*):([a-zA-Z_]\w*)\b/g;
  let m;
  while ((m = re.exec(scanSrc)) !== null) {
    const start = m.index;
    const name = m[1];
    const isParenthesized = m[0].includes('(');

    let depthParen = isParenthesized ? 1 : 0;
    let depthBrace = 0;
    let depthBracket = 0;
    let closeParenPos = -1;
    let blockPos = -1;

    for (let i = re.lastIndex; i < scanSrc.length; i++) {
      const ch = scanSrc[i];
      if (ch === '(') {
        depthParen++;
      } else if (ch === ')') {
        if (depthParen > 0) {
          depthParen--;
          if (isParenthesized && depthParen === 0 && closeParenPos === -1) {
            closeParenPos = i;
          }
        }
      } else if (ch === '{') {
        if (depthParen === 0 && depthBrace === 0 && depthBracket === 0) {
          const prev = prevNonWsChar(scanSrc, i);
          const isValueLiteral = !isParenthesized && (
            prev === ':' || prev === ',' || prev === '=' || prev === '(' || prev === '[' || prev === '>'
          );
          if (isParenthesized ? closeParenPos !== -1 : !isValueLiteral) {
            blockPos = i;
            break;
          }
        }
        depthBrace++;
      } else if (ch === '}') {
        depthBrace = Math.max(0, depthBrace - 1);
      } else if (ch === '[') {
        depthBracket++;
      } else if (ch === ']') {
        depthBracket = Math.max(0, depthBracket - 1);
      } else if (depthParen === 0 && depthBrace === 0 && depthBracket === 0) {
        if (scanSrc.slice(i, i + 2) === 'do' &&
            (i === 0 || !/\w/.test(scanSrc[i - 1])) &&
            (i + 2 >= scanSrc.length || !/\w/.test(scanSrc[i + 2]))) {
          blockPos = i;
          break;
        }
      }
    }

    if (blockPos === -1) continue;
    const insertAnchor = closeParenPos !== -1 ? closeParenPos : blockPos;
    const header = scanSrc.slice(start, insertAnchor);
    const lineNo = src.slice(0, start).split('\n').length;
    const hasPrivateKernels = /\bprivate_kernels\s*:/.test(header);
    const scope = scopeAt(scopeEvents, start);
    results.push({
      file: relPath,
      line: lineNo,
      name,
      scope,
      start,
      insertAnchor,
      blockPos,
      isParenthesized,
      header,
      hasPrivateKernels,
    });
  }
  return results;
}

// Inspect the context immediately preceding a tier-helper identifier at `matchPos`.
// Returns:
//   null — standalone Crystal symbol (`:foo_sse2`) not inside `responds_to?(...)`
//   { kind: 'const', receiver: string } — explicit constant receiver (`ModB.foo_avx2`, `::ModB.responds_to?(:foo_avx2)`)
//   { kind: 'self' } — unqualified call (`foo_avx2`), `self.foo_avx2`, `responds_to?(:foo_avx2)`, or `self.responds_to?(:foo_avx2)`
//   { kind: 'other' } — dynamic/non-constant receiver (`obj.foo_avx2`)
function classifyCallSite(masked, matchPos) {
  let callStart = matchPos;

  // Exclude standalone Crystal symbols (`:foo_sse2`) unless immediately preceded by `responds_to?(`.
  if (matchPos > 0 && masked[matchPos - 1] === ':' && (matchPos < 2 || masked[matchPos - 2] !== ':')) {
    const beforeColon = masked.slice(0, matchPos - 1);
    const respMatch = /\bresponds_to\?\s*\(\s*$/.exec(beforeColon);
    if (!respMatch) {
      return null;
    }
    callStart = respMatch.index;
  }

  const prefix = masked.slice(0, callStart);
  const dotMatch = /(?<!\.)\.\s*$/.exec(prefix);
  if (!dotMatch) {
    return { kind: 'self' };
  }

  const beforeDot = prefix.slice(0, dotMatch.index);
  if (/(?:^|[^A-Za-z0-9_:])self\s*$/.test(beforeDot)) {
    return { kind: 'self' };
  }

  const constMatch = /(?:^|[^A-Za-z0-9_:])((?:::)?[A-Z]\w*(?:::[A-Z]\w*)*)\s*$/.exec(beforeDot);
  if (constMatch) {
    return { kind: 'const', receiver: constMatch[1] };
  }

  return { kind: 'other' };
}

function receiverNames(fam, callSite) {
  const normRecv = callSite.receiver.startsWith('::')
    ? callSite.receiver.slice(2)
    : callSite.receiver;
  if (!fam.scope) return false;
  return fam.scope === normRecv || fam.scope.endsWith('::' + normRecv);
}

function matchesFamilyScope(fam, callSite, callFile, callScope) {
  const named = family => callSite.kind !== 'const' || receiverNames(family, callSite);
  if (callSite.kind === 'self') {
    if (!fam.scope) return callFile === fam.file || !callScope;
    return callScope === fam.scope || callScope.startsWith(fam.scope + '::');
  }
  // `Kernels.x` can match several scopes and `variable.x` matches any. When
  // the calling file declares the family itself, the call means that one.
  return named(fam) && (callFile === fam.file ||
    !families.some(other => other.name === fam.name && other.file === callFile && named(other)));
}

const crFiles = walkCrFiles(rootDir).sort();
const fileContents = new Map();
const maskedContents = new Map();
const fileScopes = new Map();
for (const f of crFiles) {
  const rel = path.relative(rootDir, f);
  const src = fs.readFileSync(f, 'utf8');
  const masked = maskNonCode(src);
  fileContents.set(rel, src);
  maskedContents.set(rel, masked);
  fileScopes.set(rel, scanScopes(masked));
}

const families = [];
for (const [rel, src] of fileContents) {
  families.push(...findCompileFamilies(rel, src, maskedContents.get(rel), fileScopes.get(rel)));
}

const suffixGroup = TIER_SUFFIXES.join('|');
const affected = [];

for (const fam of families) {
  if (fam.hasPrivateKernels) continue;
  const callRe = new RegExp(
    `(?<!\\bdef[ \\t]+(?:[A-Za-z_]\\w*(?:::[A-Za-z_]\\w*)*\\.)?)\\b${fam.name}_(${suffixGroup})\\b(?!:(?!:))`,
    'g'
  );
  const callers = [];
  let totalCalls = 0;
  for (const [rel, masked] of maskedContents) {
    const scopeEvents = fileScopes.get(rel);
    const tiers = new Set();
    let count = 0;
    let cm;
    callRe.lastIndex = 0;
    while ((cm = callRe.exec(masked)) !== null) {
      const callSite = classifyCallSite(masked, cm.index);
      if (!callSite) continue;
      const callScope = scopeAt(scopeEvents, cm.index);
      if (!matchesFamilyScope(fam, callSite, rel, callScope)) continue;
      tiers.add(cm[1]);
      count++;
    }
    if (count > 0) {
      totalCalls += count;
      callers.push({ file: rel, count, tiers: [...tiers].sort() });
    }
  }
  if (totalCalls > 0) {
    affected.push({ ...fam, totalCalls, callers });
  }
}

let filesModified = 0;
if (apply && affected.length > 0) {
  const byFile = new Map();
  for (const item of affected) {
    if (!byFile.has(item.file)) byFile.set(item.file, []);
    byFile.get(item.file).push(item);
  }
  for (const [rel, items] of byFile) {
    let src = fileContents.get(rel);
    const masked = maskedContents.get(rel);
    // Apply from bottom to top so character offsets remain valid
    items.sort((a, b) => b.insertAnchor - a.insertAnchor);
    for (const item of items) {
      // Find last non-whitespace, non-comment character before `insertAnchor`,
      // stepping before any trailing line-continuation backslash (`\`).
      let ins = item.insertAnchor;
      while (ins > item.start && /\s/.test(masked[ins - 1])) ins--;
      while (ins > item.start && masked[ins - 1] === '\\') {
        ins--;
        while (ins > item.start && /[ \t]/.test(masked[ins - 1])) ins--;
      }
      const between = src.slice(ins, item.insertAnchor);
      const isMultiline = item.header.includes('\n');
      const needsComma = src[ins - 1] !== ',';
      const hasTrailingBackslash = /^[ \t]*\\/.test(between);
      let patch;
      if (hasTrailingBackslash) {
        patch = `${needsComma ? ',' : ''} private_kernels: false${between}`;
      } else if (isMultiline) {
        // Match indentation of the line containing `ins`
        const lineStart = src.lastIndexOf('\n', ins - 1) + 1;
        const indentMatch = /^[ \t]*/.exec(src.slice(lineStart, ins));
        const indent = indentMatch ? indentMatch[0] : '    ';
        const nlIdx = between.indexOf('\n');
        if (between.includes('#') && nlIdx !== -1) {
          const commentPart = between.slice(0, nlIdx);
          const afterComment = between.slice(nlIdx);
          patch = `${needsComma ? ',' : ''}${commentPart}\n${indent}private_kernels: false${afterComment}`;
        } else {
          patch = `${needsComma ? ',' : ''}\n${indent}private_kernels: false${between}`;
        }
      } else {
        patch = `${needsComma ? ',' : ''} private_kernels: false${between}`;
      }
      src = src.slice(0, ins) + patch + src.slice(item.insertAnchor);
    }
    fs.writeFileSync(path.join(rootDir, rel), src, 'utf8');
    filesModified++;
  }
}

const summary = {
  root: rootDir,
  mode: apply ? 'apply' : 'check',
  totalFamilies: families.length,
  alreadyExplicit: families.filter(f => f.hasPrivateKernels).length,
  affectedFamilies: affected.length,
  totalDirectTierCalls: affected.reduce((acc, x) => acc + x.totalCalls, 0),
  affectedFiles: [...new Set(affected.map(x => x.file))].sort(),
  filesModified,
};

if (asJSON) {
  console.log(JSON.stringify({
    summary,
    affected: affected.map(({ header, start, insertAnchor, blockPos, isParenthesized, ...rest }) => rest),
  }, null, 2));
} else {
  console.log(`Mode: ${summary.mode}`);
  console.log(`Total compile_family declarations: ${summary.totalFamilies} (${summary.alreadyExplicit} already explicit)`);
  console.log(`Needing private_kernels: false:    ${summary.affectedFamilies} declarations across ${summary.affectedFiles.length} files (${summary.totalDirectTierCalls} direct tier calls)`);
  for (const f of summary.affectedFiles) {
    const items = affected.filter(x => x.file === f);
    const calls = items.reduce((a, b) => a + b.totalCalls, 0);
    console.log(`  ${f}: ${items.length} declarations (${calls} direct calls)`);
  }
  if (apply) console.log(`Modified ${filesModified} files. Run \`crystal tool format\` and \`crystal spec\` to verify.`);
}

if (!apply && affected.length > 0) process.exit(1);
