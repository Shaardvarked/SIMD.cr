// The generated-graph compilers are split by phase into fragment files.
//
//   node tools/kernel-compiler-fragments.mjs --check
//   node tools/kernel-compiler-fragments.mjs --interfaces [integer|float|family]
//   node tools/kernel-compiler-fragments.mjs --join OUT_DIR
//   node tools/kernel-compiler-fragments.mjs --compare REV
//   node tools/kernel-compiler-fragments.mjs --locate integer|float|family LINE
//
// src/SIMD/compiler/kernel-compiler.cr, floating-point-kernel-compiler.cr and kernel-family.cr each hold
// one `{{ %w(...).map { |part| read_file(...) }.join("").id }}` expression that
// pastes their macro back together while Crystal reads the file. The fragments
// (*.crfrag) are not Crystal on their own, so they carry another extension:
// `crystal tool format` and `require` globs never see them.
//
// --check    every name listed in a stub has a fragment, every fragment in the
//            directory is listed, the list is in file-name order, each
//            fragment is non-empty text ending in a newline, no other
//            directory under src/ contains *.crfrag files, every fragment
//            declares a `# reads:` / `# emits:` contract header matching what
//            it actually consumes and defines, no fragment reads a
//            macro-local name that nothing earlier defines, and every
//            fragment parses (the parse probe, below: it runs
//            `crystal tool format`, so --check needs crystal on the PATH).
// --interfaces
//            prints the derived per-fragment contract (reads from earlier
//            fragments, emits consumed by later ones) and any unresolved read,
//            for one compiler or all three. This is the data the headers are
//            written from, and the report to read when --check flags drift.
// --join     writes each compiler as one file (the stub with its explanatory
//            comment and paste expression replaced by the fragments) for
//            reading, grepping or diffing; nothing in src/ is changed.
// --compare  checks the joined files against the single-file sources of a Git
//            revision from before that split character for
//            character.
// --locate   turns the line number of a compile error inside a compiler macro
//            (Crystal numbers the pasted text from the first fragment's first
//            line) into the fragment file and its line.
import fs from 'fs';
import path from 'path';
import {fileURLToPath} from 'node:url';
import {execFileSync, spawnSync} from 'child_process';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const compilers = [
  {key: 'integer', stub: 'src/SIMD/compiler/kernel-compiler.cr', dir: 'src/SIMD/compiler/kernel-compiler', shared: {}},
  {key: 'float', stub: 'src/SIMD/compiler/floating-point-kernel-compiler.cr', dir: 'src/SIMD/compiler/floating-point-kernel-compiler', shared: {'15-desugar': 'src/SIMD/compiler/kernel-compiler/15-desugar.crfrag'}},
  {key: 'family', stub: 'src/SIMD/compiler/kernel-family.cr', dir: 'src/SIMD/compiler/kernel-family', shared: {'15-desugar': 'src/SIMD/compiler/kernel-compiler/15-desugar.crfrag'}},
];
const fragRel = (c, n) => c.shared[n] || `${c.dir}/${n}.crfrag`;
const fragPath = (c, n) => path.join(root, fragRel(c, n));

// The paste region starts at the first comment line naming the fragments and
// ends at the line that closes the macro expression.
function parse(c) {
  const text = fs.readFileSync(path.join(root, c.stub), 'utf8');
  const lines = text.split('\n');
  const open = lines.findIndex(l => /^\s*\{\{ %w\($/.test(l));
  const close = lines.findIndex((l, i) => i > open && /\.join\(""\)\.id \}\}$/.test(l));
  if (open < 0 || close < 0) throw Error(`${c.stub}: no fragment paste expression`);
  let first = open;
  while (first > 0 && /^\s*#/.test(lines[first - 1]) && !/^#/.test(lines[first - 1])) first--;
  const listLine = lines.findIndex((l, i) => i > open && i <= close && /^\s*\)\.map/.test(l));
  if (listLine < 0) throw Error(`${c.stub}: no ).map tail in fragment paste expression`);
  const names = lines.slice(open + 1, listLine).join(' ').trim().split(/\s+/).filter(Boolean);
  const mapExpr = lines.slice(listLine, close + 1).join('\n').trim();
  const normalized = mapExpr.replace(/\s+/g, ' ');
  const outer = normalized.match(/^\)\.map \{ \|part\| (.+) \}\.join\(""\)\.id \}\}$/);
  if (!outer) {
    throw Error(`${c.stub}: paste expression must have canonical shape ).map { |part| ... }.join("").id }}`);
  }
  const body = outer[1].trim();
  const defaultRead = `read_file("#{__DIR__}/${path.basename(c.dir)}/#{part.id}.crfrag")`;
  const expectedShared = new Map(
    Object.entries(c.shared).map(([k, target]) => [k, path.relative(path.dirname(c.stub), target).split(path.sep).join('/')]),
  );
  const parsedShared = new Map();
  let rest = body;
  const branchRe = /^part == "([^"]+)" \? read_file\("#\{__DIR__\}\/([^"]+)"\) : (.+)$/;
  while (true) {
    const m = rest.match(branchRe);
    if (!m) break;
    const [, k, rel, tail] = m;
    if (parsedShared.has(k))
      throw Error(`${c.stub}: duplicate shared fragment branch for ${k} in paste expression`);
    parsedShared.set(k, rel);
    rest = tail.trim();
  }
  if (rest !== defaultRead) {
    throw Error(`${c.stub}: paste expression body must only contain canonical shared branches ending in \`${defaultRead}\` (got \`${body}\`)`);
  }
  for (const [k, relTarget] of expectedShared) {
    if (parsedShared.get(k) !== relTarget)
      throw Error(`${c.stub}: paste expression must route shared fragment ${k} via \`part == "${k}" ? read_file("#{__DIR__}/${relTarget}")\``);
  }
  for (const [k, rel] of parsedShared) {
    if (!expectedShared.has(k))
      throw Error(`${c.stub}: unmapped shared fragment branch part == "${k}" -> "${rel}" in paste expression (declare in compilers[].shared)`);
  }
  return {lines, first, close, names};
}

function walkMjs(dir, out = []) {
  for (const ent of fs.readdirSync(dir, {withFileTypes: true})) {
    const full = path.join(dir, ent.name);
    if (ent.isDirectory()) walkMjs(full, out);
    else if (ent.isFile() && ent.name.endsWith('.mjs')) out.push(full);
  }
  return out;
}

function walkCrfragDirs(dir, out = new Set()) {
  for (const ent of fs.readdirSync(dir, {withFileTypes: true})) {
    const full = path.join(dir, ent.name);
    if (ent.isDirectory()) walkCrfragDirs(full, out);
    else if (ent.isFile() && ent.name.endsWith('.crfrag')) {
      out.add(path.relative(root, dir).replace(/\\/g, '/'));
    }
  }
  return out;
}

function check(opts = {}) {
  const errors = [];
  // --interfaces is how the headers get written, so it must still run when they
  // are absent or stale.
  const wantHeaders = opts.headers !== false;
  const allowedDirs = new Set(compilers.map(c => c.dir));
  const extraDirs = [...walkCrfragDirs(path.join(root, 'src'))].sort().filter(d => !allowedDirs.has(d));
  if (extraDirs.length) {
    errors.push(`unexpected *.crfrag director${extraDirs.length === 1 ? 'y' : 'ies'} under src/: ${extraDirs.join(', ')} (only ${[...allowedDirs].join(', ')} permitted)`);
  }
  for (const c of compilers) {
    const {names} = parse(c);
    const files = fs.readdirSync(path.join(root, c.dir)).sort();
    const stray = files.filter(f => !f.endsWith('.crfrag'));
    if (stray.length) errors.push(`${c.dir}: unexpected files ${stray.join(', ')}`);
    const present = files.filter(f => f.endsWith('.crfrag')).map(f => f.slice(0, -'.crfrag'.length));
    for (const n of names.filter(n => !c.shared[n]))
      if (!present.includes(n)) errors.push(`${c.stub}: lists ${n}, no ${c.dir}/${n}.crfrag`);
    for (const k of Object.keys(c.shared))
      if (!names.includes(k)) errors.push(`${c.stub}: declared shared fragment ${k} is missing from %w(...)`);
    for (const n of names.filter(n => c.shared[n]))
      if (!fs.existsSync(fragPath(c, n))) errors.push(`${c.stub}: shared fragment ${n} missing at ${c.shared[n]}`);
    for (const n of present) {
      if (c.shared[n]) errors.push(`${c.dir}/${n}.crfrag duplicates shared fragment ${c.shared[n]}`);
      else if (!names.includes(n)) errors.push(`${c.dir}/${n}.crfrag is not listed in ${c.stub}`);
    }
    if (new Set(names).size !== names.length) errors.push(`${c.stub}: a fragment is listed twice`);
    if (names.join('\n') !== [...names].sort().join('\n')) errors.push(`${c.stub}: list is not in file-name order`);
    for (const n of names.filter(n => fs.existsSync(fragPath(c, n)))) {
      const rel = fragRel(c, n);
      const t = fs.readFileSync(fragPath(c, n), 'utf8');
      if (!t.trim()) errors.push(`${rel} is empty`);
      if (!t.endsWith('\n')) errors.push(`${rel} must end in a newline`);
      if (t.includes('\r')) errors.push(`${rel} has a carriage return`);
    }
    let depth = 0;
    let underflow = false;
    for (const n of names.filter(n => fs.existsSync(fragPath(c, n)))) {
      const rel = fragRel(c, n);
      const t = fs.readFileSync(fragPath(c, n), 'utf8');
      let inStr = false;
      for (let i = 0; i < t.length; i++) {
        const ch = t[i];
        if (!inStr && ch === '#') {
          while (i < t.length && t[i] !== '\n') i++;
          continue;
        }
        if (ch === '\\') {
          if (i + 2 < t.length && t[i + 1] === '{' && t[i + 2] === '%') {
            i += 2;
            continue;
          }
          if (inStr && i + 1 < t.length) {
            i++;
            continue;
          }
        }
        if (ch === '"') {
          inStr = !inStr;
          continue;
        }
        if (ch === '{' && t[i + 1] === '%') {
          let j = i + 2;
          let q = null;
          while (j < t.length) {
            const c2 = t[j];
            if (q) {
              if (c2 === '\\') { j += 2; continue; }
              if (c2 === q) q = null;
            } else {
              if (c2 === '"' || c2 === "'") q = c2;
              else if (c2 === '%' && t[j + 1] === '}') break;
            }
            j++;
          }
          if (j >= t.length) {
            errors.push(`${rel}: unterminated {% macro tag`);
            break;
          }
          const inner = t.slice(i + 2, j).trim();
          i = j + 1;
          if (/^(if|unless|for|begin)\b/.test(inner)) depth++;
          else if (/^end\b/.test(inner)) {
            depth--;
            if (depth < 0 && !underflow) {
              errors.push(`${rel}: macro-nesting underflow (unexpected {% end %})`);
              underflow = true;
            }
          }
        }
      }
    }
    if (!underflow && depth !== 0) {
      errors.push(`${c.stub}: unbalanced macro nesting across fragments (net depth ${depth}, expected 0)`);
    }
    // Contract headers: the declared lists must cover everything the scan
    // derives. Declaring more than the scan finds is only a warning, because
    // the scan is lexical and can miss a read behind an unusual spelling.
    const a = analyze(c);
    for (const f of a.frags) {
      if (f.unresolved.length)
        errors.push(`${f.rel}: reads ${f.unresolved.join(', ')}, which no earlier fragment defines and the macro signature does not declare`);
      if (!wantHeaders) continue;
      const d = f.declared;
      if (d.reads === null || d.emits === null) {
        errors.push(`${f.rel}: missing contract header (expected leading \`# reads:\` and \`# emits:\` lines; run --interfaces ${c.key})`);
        continue;
      }
      const declaredReads = new Set(d.reads);
      const declaredEmits = new Set(d.emits);
      const missingReads = [...f.reads].filter(n => !declaredReads.has(n)).sort();
      const missingEmits = [...f.emits].filter(n => !declaredEmits.has(n)).sort();
      if (missingReads.length)
        errors.push(`${f.rel}: \`# reads:\` is missing ${missingReads.join(', ')} (derived by --interfaces ${c.key})`);
      if (missingEmits.length)
        errors.push(`${f.rel}: \`# emits:\` is missing ${missingEmits.join(', ')} (derived by --interfaces ${c.key})`);
      const staleReads = d.reads.filter(n => !f.reads.has(n) && !a.params.has(n));
      const staleEmits = d.emits.filter(n => !f.emits.has(n));
      if (staleReads.length)
        warnings.push(`${f.rel}: \`# reads:\` declares ${staleReads.join(', ')}, which no earlier fragment provides`);
      if (staleEmits.length)
        warnings.push(`${f.rel}: \`# emits:\` declares ${staleEmits.join(', ')}, which no later fragment consumes`);
    }
  }
  const forbidden = 'import.meta.' + 'dirname';
  for (const file of walkMjs(path.join(root, 'tools')).sort()) {
    const t = fs.readFileSync(file, 'utf8');
    if (t.includes(forbidden)) {
      const rel = path.relative(root, file).replace(/\\/g, '/');
      errors.push(`${rel}: uses ${forbidden} (Node 18 incompatible; use path.dirname(fileURLToPath(import.meta.url)))`);
    }
  }
  return errors;
}

// ---------------------------------------------------------------------------
// Fragment contracts.
//
// A fragment's interface is the set of macro-local names it reads that an
// earlier fragment (or the macro signature) defines, and the set of names it
// assigns that a later fragment reads. Both are derived by scanning `{% ... %}`
// and `{{ ... }}` bodies. The scan is lexical, not a Crystal parser, so it is a
// cross-check on the declared `# reads:` / `# emits:` header rather than a
// proof: it can miss a read hidden behind an unusual spelling, which is why
// declaring more than the scan finds is a warning and declaring less is an
// error.
// ---------------------------------------------------------------------------

const warnings = [];

// Crystal keywords, literals and bare macro-time calls: never pipeline state.
const NOT_A_VARIABLE = new Set([
  'if', 'unless', 'else', 'elsif', 'end', 'for', 'in', 'while', 'until', 'begin',
  'rescue', 'ensure', 'case', 'when', 'then', 'do', 'yield', 'break', 'next',
  'return', 'and', 'or', 'not', 'true', 'false', 'nil', 'self', 'of', 'with',
  'typeof', 'sizeof', 'instance_sizeof', 'instance_alignof', 'offsetof', 'alignof',
  'uninitialized', 'out', 'pointerof', 'asm', 'lib', 'fun', 'alias', 'abstract',
  'private', 'protected', 'macro', 'def', 'class', 'struct', 'module', 'enum',
  'extend', 'include', 'raise', 'puts', 'print', 'abort', 'verbatim', 'forall',
]);

const IDENT_RE = /[A-Za-z_][A-Za-z0-9_]*[?!]?/g;
const ASSIGN_RE = /([A-Za-z_][A-Za-z0-9_]*)\s*([-+*\/%|&]?=)/g;

// Drop string literals, comments and regex literals so their contents are not
// mistaken for macro variables.
function stripLiterals(body) {
  let out = '';
  let i = 0;
  while (i < body.length) {
    const ch = body[i];
    if (ch === '#') {
      while (i < body.length && body[i] !== '\n') i++;
      continue;
    }
    if (ch === '"' || ch === "'") {
      const q = ch;
      i++;
      while (i < body.length) {
        if (body[i] === '\\') { i += 2; continue; }
        if (body[i] === q) break;
        // `#{...}` inside a string holds real macro code, so keep its contents
        // (recursively stripped) instead of dropping the whole string. Without
        // this, a nested quote desynchronizes the scan and words from inside
        // message strings leak out as bogus variable reads.
        if (body[i] === '#' && body[i + 1] === '{') {
          let depth = 1;
          let j = i + 2;
          while (j < body.length && depth > 0) {
            if (body[j] === '\\') { j += 2; continue; }
            if (body[j] === '{') depth++;
            else if (body[j] === '}') {
              depth--;
              if (depth === 0) break;
            }
            j++;
          }
          out += ` ${stripLiterals(body.slice(i + 2, j))} `;
          i = j + 1;
          continue;
        }
        i++;
      }
      i++;
      out += ' ';
      continue;
    }
    // A `/` opens a regex only after `=~`, `(` or `,`; elsewhere it divides.
    if (ch === '/' && /(?:=~|\(|,)\s*$/.test(out)) {
      i++;
      while (i < body.length && body[i] !== '/') i += body[i] === '\\' ? 2 : 1;
      i++;
      while (i < body.length && /[a-z]/.test(body[i])) i++;
      out += ' ';
      continue;
    }
    out += ch;
    i++;
  }
  return out;
}

// The bodies of every `{% ... %}` and `{{ ... }}` region, in source order,
// skipping regions inside comments or string literals.
function macroTagBodies(text) {
  const bodies = [];
  let inStr = false;
  for (let i = 0; i < text.length; i++) {
    const ch = text[i];
    if (!inStr && ch === '#') {
      while (i < text.length && text[i] !== '\n') i++;
      continue;
    }
    // Outside a macro tag the text is emitted Crystal, where an apostrophe is
    // far more likely to be prose in a comment than a char literal, and where a
    // string never spans lines. Treating `'` as a delimiter desynchronizes the
    // scan for the rest of the fragment, so only `"` counts and it resets at
    // each newline.
    if (ch === '\n') {
      inStr = false;
      continue;
    }
    if (ch === '\\') {
      if (i + 2 < text.length && text[i + 1] === '{' && text[i + 2] === '%') {
        i += 2;
        continue;
      }
      if (inStr && i + 1 < text.length) {
        i++;
        continue;
      }
    }
    if (ch === '"') {
      inStr = !inStr;
      continue;
    }
    if (ch === '{' && (text[i + 1] === '%' || text[i + 1] === '{')) {
      const kind = text[i + 1];
      // `{% ... %}` closes with `%}`; `{{ ... }}` closes with `}}`.
      const closeChar = kind === '%' ? '%' : '}';
      let j = i + 2;
      let q = null;
      while (j < text.length) {
        const c2 = text[j];
        if (q) {
          if (c2 === '\\') { j += 2; continue; }
          if (c2 === q) q = null;
        } else {
          if (c2 === '"' || c2 === "'") q = c2;
          else if (c2 === closeChar && text[j + 1] === '}') break;
        }
        j++;
      }
      bodies.push({body: text.slice(i + 2, j), index: i});
      i = j + 1;
    }
  }
  return bodies;
}

function scanFragment(text, stack) {
  const assigns = [];
  const uses = [];
  const blockLocals = new Set();
  const ownLoopVars = new Set();
  const stackStart = stack.length;
  let tag = 0;
  for (const {body} of macroTagBodies(text)) {
    const clean = stripLiterals(body);
    // A `{% for %}` may open in one fragment and close in a later one, so the
    // block stack is carried across fragments by the caller: its loop variable
    // is part of the binding fragment's contract, not a local.
    const kw = clean.match(/^\s*(for|if|unless|begin|end)\b/);
    if (kw) {
      if (kw[1] === 'for') {
        const m = clean.match(/^\s*for\s+([A-Za-z_][\w,\s]*)\s+in\b/);
        const vars = m ? m[1].split(',').map(s => s.trim()).filter(Boolean) : [];
        stack.push({kind: 'for', vars});
        for (const v of vars) ownLoopVars.add(v);
      } else if (kw[1] === 'end') {
        if (stack.length) stack.pop();
      } else {
        stack.push({kind: kw[1], vars: []});
      }
    }
    // `{ |a, b| ... }` block parameters are scoped to the tag.
    for (const m of clean.matchAll(/\|([^|]*)\|/g))
      for (const raw of m[1].split(',')) {
        const n = raw.trim().replace(/^[*&]/, '');
        if (/^[a-z_][A-Za-z0-9_]*$/.test(n) && !NOT_A_VARIABLE.has(n)) blockLocals.add(n);
      }
    const targets = [];
    for (const m of clean.matchAll(ASSIGN_RE)) {
      const name = m[1];
      const prev = clean[m.index - 1] ?? '';
      const after = clean[m.index + m[0].length] ?? '';
      if (prev !== '' && '.<>!=~:&|'.includes(prev)) continue;
      if (after === '=' || after === '~') continue;
      if (NOT_A_VARIABLE.has(name) || /^[A-Z]/.test(name)) continue;
      assigns.push({name, tag});
      targets.push([m.index, m.index + name.length]);
    }
    for (const m of clean.matchAll(IDENT_RE)) {
      const name = m[0];
      const at = m.index;
      // Skip the assignment target itself, but not a self-reference on the
      // right-hand side: `{% body = body.gsub(...) %}` really does read `body`.
      if (targets.some(([s, e]) => at >= s && at < e)) continue;
      const prev = clean[at - 1] ?? '';
      if (prev !== '' && '.:#%@'.includes(prev)) continue;
      // `0x80000000_u64` and `1_i64` are numeric literals, not variables.
      if (/[0-9]/.test(prev)) continue;
      if (name.endsWith('?') || name.endsWith('!')) continue;
      if (/^[A-Z]/.test(name) || NOT_A_VARIABLE.has(name)) continue;
      // `foo:` is a named-argument or hash key, not a variable read.
      if (clean[at + name.length] === ':' && clean[at + name.length + 1] !== ':') continue;
      let k = at + name.length;
      while (k < clean.length && clean[k] === ' ') k++;
      if (clean[k] === '(') continue;
      uses.push({name, tag});
    }
    tag++;
  }
  // Ordering is per tag, not per character: `{% body = body.gsub(...) %}` both
  // assigns and reads `body` inside one tag, and that read is a real dependency
  // on an earlier fragment. Only an assignment in a *strictly earlier* tag makes
  // a later read fragment-local.
  const firstAssignTag = new Map();
  for (const a of assigns) if (!firstAssignTag.has(a.name)) firstAssignTag.set(a.name, a.tag);
  const reads = new Set();
  for (const u of uses) {
    if (blockLocals.has(u.name) || ownLoopVars.has(u.name)) continue;
    const at = firstAssignTag.get(u.name);
    if (at !== undefined && at < u.tag) continue;
    reads.add(u.name);
  }
  const provides = new Set([
    ...assigns.map(a => a.name).filter(n => !blockLocals.has(n) && !ownLoopVars.has(n)),
    ...ownLoopVars,
  ]);
  // Loop bindings this fragment leaves open for later fragments to consume.
  const leftOpen = new Set();
  for (let i = stackStart; i < stack.length; i++)
    for (const v of stack[i].vars) leftOpen.add(v);
  return {reads, provides, leftOpen};
}

// The declared contract from a fragment's leading comment block:
//
//     # reads: block_stmts, desugar_mode,
//     #   signed_kind
//     # emits: ir_stmts
//
// A list may wrap onto continuation lines, which are `#` plus two or more
// spaces and nothing but comma-separated names. `(none)` declares an empty side
// of the contract, which is normal for the first and last fragments.
function contractNames(value) {
  const v = value.trim();
  if (v === '' || /^\(?none\)?$/i.test(v)) return [];
  return v.split(',').map(s => s.trim()).filter(Boolean);
}

function declaredContract(text) {
  let reads = null;
  let emits = null;
  let purpose = null;
  let current = null;
  for (const line of text.split('\n')) {
    const t = line.trim();
    if (t === '') continue;
    if (!t.startsWith('#')) break;
    const key = t.match(/^#\s*(reads|emits):\s*(.*)$/i);
    if (key) {
      current = key[1].toLowerCase();
      const names = contractNames(key[2]);
      if (current === 'reads') reads = names;
      else emits = names;
      continue;
    }
    const cont = t.match(/^#\s{2,}([A-Za-z_]\w*(?:\s*,\s*[A-Za-z_]\w*)*)\s*,?$/);
    if (cont && current) {
      const target = current === 'reads' ? reads : emits;
      if (target) target.push(...contractNames(cont[1]));
      continue;
    }
    current = null;
    if (purpose === null) purpose = t.replace(/^#\s?/, '');
  }
  return {reads, emits, purpose};
}

// Macro parameters are the pipeline's external inputs; the signature lives in
// the first fragment of each compiler.
function macroParams(c) {
  for (const n of parse(c).names) {
    const t = fs.readFileSync(fragPath(c, n), 'utf8');
    const m = t.match(/^\s*macro\s+([a-z_]\w*)\s*\(([^)]*)\)/m);
    if (m) {
      const params = new Set();
      for (const part of m[2].split(',')) {
        const name = part.trim().replace(/^[&*]/, '').split('=')[0].trim();
        if (/^[a-z_]\w*$/.test(name) && !NOT_A_VARIABLE.has(name)) params.add(name);
      }
      return params;
    }
  }
  return new Set();
}

function analyze(c) {
  const frags = parse(c).names.map(n => ({
    name: n,
    rel: fragRel(c, n),
    text: fs.readFileSync(fragPath(c, n), 'utf8'),
  }));
  const params = macroParams(c);
  // Last writer wins: a read resolves to the nearest earlier fragment that
  // provides the name, so a fragment only claims an emit that a later fragment
  // actually consumes from it.
  const provider = new Map();
  const stack = [];
  for (const f of frags) {
    f.startStack = stack.map(frame => ({...frame}));
    f.scan = scanFragment(f.text, stack);
    f.endDepth = stack.length;
    f.declared = declaredContract(f.text);
    f.reads = new Set();
    f.from = new Map();
    f.unresolved = [];
    for (const n of f.scan.reads) {
      if (provider.has(n)) {
        f.reads.add(n);
        f.from.set(n, provider.get(n));
      } else if (!params.has(n)) {
        f.unresolved.push(n);
      }
    }
    f.unresolved.sort();
    for (const n of f.scan.provides) provider.set(n, frags.indexOf(f));
  }
  for (let i = 0; i < frags.length; i++) {
    const consumed = new Set();
    for (let j = i + 1; j < frags.length; j++)
      for (const [n, from] of frags[j].from) if (from === i) consumed.add(n);
    frags[i].emits = consumed;
  }
  return {key: c.key, stub: c.stub, params, frags};
}

// The parse probe. Crystal parses the pasted compiler only when a program
// expands it, and reports a syntax error as a line of the whole expansion.
// Each fragment is wrapped in a macro definition that opens the blocks open
// where it starts (a `for` with its loop variables, an `if` or `unless`, so
// an `{% else %}` stays legal) and closes those it leaves open; one
// `crystal tool format` run parses every wrapper, and its first error names
// the fragment and line. The parser checks every `{% %}` and `{{ }}` and the
// block structure. It does not parse the Crystal text between tags, which
// the real expansion parses as code; a compile still catches errors there.
function probeSource(list) {
  const lines = [];
  const where = [];
  const opener = f => (f.kind === 'for' ? `{% for ${f.vars.length ? f.vars.join(', ') : '_probe'} in [] of Nil %}` : f.kind === 'unless' ? '{% unless false %}' : '{% if true %}');
  let k = 0;
  for (const a of list)
    for (const f of a.frags) {
      lines.push(`macro __fragment_probe_${k++}`);
      where.push(`${f.rel} (wrapper)`);
      for (const frame of f.startStack) {
        lines.push(opener(frame));
        where.push(`${f.rel} (a block open where it starts)`);
      }
      const text = f.text.endsWith('\n') ? f.text.slice(0, -1) : f.text;
      text.split('\n').forEach((l, i) => {
        lines.push(l);
        where.push(`${f.rel}:${i + 1}`);
      });
      for (let d = 0; d < f.endDepth; d++) {
        lines.push('{% end %}');
        where.push(`${f.rel} (end: closing the blocks it leaves open)`);
      }
      lines.push('end');
      where.push(`${f.rel} (end of fragment)`);
    }
  return {text: lines.join('\n') + '\n', where};
}

function parseProbe(list) {
  const {text, where} = probeSource(list);
  let r;
  try {
    r = spawnSync('crystal', ['tool', 'format', '-'], {input: text, encoding: 'utf8', maxBuffer: 1 << 26});
  } catch (err) {
    return [`parse probe: cannot run crystal (${err.message})`];
  }
  if (r.error) return [`parse probe: cannot run crystal (${r.error.message})`];
  if (r.status === 0) return [];
  const msg = (r.stderr || r.stdout || '').trim().split('\n')[0];
  const m = /STDIN:(\d+):(\d+)/.exec(msg);
  const at = m ? where[Number(m[1]) - 1] ?? `probe line ${m[1]}` : 'unknown line';
  return [`${at}${m ? `, column ${m[2]}` : ''}: ${msg.replace(/^syntax error in '[^']*': /, '')} (parse probe)`];
}

function printInterfaces(list) {
  const fmt = s => (s.size ? [...s].sort().join(', ') : '-');
  for (const a of list) {
    console.log(`\n=== ${a.stub} (${a.frags.length} fragments) ===`);
    console.log(`macro parameters: ${[...a.params].join(', ')}`);
    for (const f of a.frags) {
      console.log(`\n${f.rel}`);
      console.log(`  reads: ${fmt(f.reads)}`);
      console.log(`  emits: ${fmt(f.emits)}`);
      if (f.scan.leftOpen.size)
        console.log(`  leaves open: ${[...f.scan.leftOpen].sort().join(', ')}`);
      if (f.unresolved.length) console.log(`  UNRESOLVED: ${f.unresolved.join(', ')}`);
    }
  }
}

function joined(c) {
  const {lines, first, close, names} = parse(c);
  const body = names.map(n => fs.readFileSync(fragPath(c, n), 'utf8')).join('');
  return lines.slice(0, first).join('\n') + '\n' + body + lines.slice(close + 1).join('\n');
}

const [mode, arg] = process.argv.slice(2);
const errors = check({headers: mode !== '--interfaces'});
if (mode === '--check' && !errors.length) errors.push(...parseProbe(compilers.map(analyze)));
for (const w of warnings) console.error(`WARN ${w}`);
if (errors.length) {
  for (const e of errors) console.error(e);
  console.error('FRAGMENTS FAIL');
  process.exit(1);
}
if (mode === '--check') {
  console.log(compilers.map(c => `${c.stub}: ${parse(c).names.length} fragments`).join('\n'));
  console.log('FRAGMENTS PASS');
} else if (mode === '--interfaces') {
  const list = arg ? compilers.filter(c => c.key === arg) : compilers;
  if (!list.length) {
    console.error(`unknown compiler "${arg}" (expected integer, float or family)`);
    process.exit(2);
  }
  printInterfaces(list.map(analyze));
} else if (mode === '--join' && arg) {
  fs.mkdirSync(arg, {recursive: true});
  for (const c of compilers) fs.writeFileSync(path.join(arg, path.basename(c.stub)), joined(c));
  console.log(`joined into ${arg}`);
} else if (mode === '--compare' && arg) {
  let bad = 0;
  for (const c of compilers) {
    let old;
    try {
      // Historical split checks also read the two earlier path conventions.
      const previous = c.stub.replace('floating-point-kernel-compiler.cr', 'float-kernel-compiler.cr');
      const prior = previous.toLowerCase().replaceAll('-', '_');
      const opts = {cwd: root, encoding: 'utf8', maxBuffer: 1 << 26, stdio: ['ignore', 'pipe', 'pipe']};
      const files = execFileSync('git', ['ls-tree', '-r', '--name-only', arg, '--', c.stub, previous, prior], opts).trim().split('\n');
      const source = [c.stub, previous].find(file => files.includes(file)) ?? prior;
      old = execFileSync('git', ['show', `${arg}:${source}`], opts);
    } catch (err) {
      const detail = (err.stderr || err.message || String(err)).toString().trim();
      console.error(`FRAGMENTS COMPARE ERROR: unable to read ${arg}:${c.stub} via git show (not a Git checkout or unknown revision "${arg}"): ${detail}`);
      process.exit(1);
    }
    const same = joined(c) === old;
    console.log(`${same ? 'SAME' : 'DIFFERENT'} ${c.stub} vs ${arg}`);
    if (!same) bad++;
  }
  console.log(bad ? 'FRAGMENTS COMPARE FAIL' : 'FRAGMENTS COMPARE PASS');
  process.exit(bad ? 1 : 0);
} else if (mode === '--locate' && compilers.some(x => x.key === arg) && /^\d+$/.test(process.argv[4] || '')) {
  // A compile error inside a compiler macro quotes the pasted text ("Which
  // expanded to:"), numbered from the first line of the first fragment.
  const c = compilers.find(x => x.key === arg);
  let line = Number(process.argv[4]);
  for (const n of parse(c).names) {
    const count = fs.readFileSync(fragPath(c, n), 'utf8').split('\n').length - 1;
    if (line >= 1 && line <= count) {
      console.log(`${c.shared[n] || `${c.dir}/${n}.crfrag`}:${line}`);
      process.exit(0);
    }
    line -= count;
  }
  console.error(`line ${process.argv[4]} is past the end of the ${arg} compiler`);
  process.exit(1);
} else {
  console.error('Usage: node tools/kernel-compiler-fragments.mjs --check | --interfaces [integer|float|family] | --join OUT_DIR | --compare REV | --locate integer|float|family LINE');
  process.exit(2);
}
