// R60: the generated-graph compilers are split by phase into fragment files.
//
//   node tools/kernel_compiler_fragments.mjs --check
//   node tools/kernel_compiler_fragments.mjs --join OUT_DIR
//   node tools/kernel_compiler_fragments.mjs --compare REV
//   node tools/kernel_compiler_fragments.mjs --locate integer|float|family LINE
//
// src/simd/compiler/kernel_compiler.cr and src/simd/compiler/float_kernel_compiler.cr each hold
// one `{{ %w(...).map { |part| read_file(...) }.join("").id }}` expression that
// pastes their macro back together while Crystal reads the file. The fragments
// (*.crfrag) are not Crystal on their own, so they carry another extension:
// `crystal tool format` and `require` globs never see them.
//
// --check    every name listed in a stub has a fragment, every fragment in the
//            directory is listed, the list is in file-name order, each
//            fragment is non-empty text ending in a newline, and no other
//            directory under src/ contains *.crfrag files.
// --join     writes each compiler as one file (the stub with its explanatory
//            comment and paste expression replaced by the fragments) for
//            reading, grepping or diffing; nothing in src/ is changed.
// --compare  checks the joined files against the single-file sources of a Git
//            revision before R60 (dda5800 is checkpoint 63) character for
//            character.
// --locate   turns the line number of a compile error inside a compiler macro
//            (Crystal numbers the pasted text from the first fragment's first
//            line) into the fragment file and its line.
import fs from 'fs';
import path from 'path';
import {fileURLToPath} from 'node:url';
import {execFileSync} from 'child_process';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const compilers = [
  {key: 'integer', stub: 'src/simd/compiler/kernel_compiler.cr', dir: 'src/simd/compiler/kernel_compiler', shared: {}},
  {key: 'float', stub: 'src/simd/compiler/float_kernel_compiler.cr', dir: 'src/simd/compiler/float_kernel_compiler', shared: {'15_desugar': 'src/simd/compiler/kernel_compiler/15_desugar.crfrag'}},
  {key: 'family', stub: 'src/simd/compiler/kernel_family.cr', dir: 'src/simd/compiler/kernel_family', shared: {'15_desugar': 'src/simd/compiler/kernel_compiler/15_desugar.crfrag'}},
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

function check() {
  const errors = [];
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

function joined(c) {
  const {lines, first, close, names} = parse(c);
  const body = names.map(n => fs.readFileSync(fragPath(c, n), 'utf8')).join('');
  return lines.slice(0, first).join('\n') + '\n' + body + lines.slice(close + 1).join('\n');
}

const [mode, arg] = process.argv.slice(2);
const errors = check();
if (errors.length) {
  for (const e of errors) console.error(e);
  console.error('FRAGMENTS FAIL');
  process.exit(1);
}
if (mode === '--check') {
  console.log(compilers.map(c => `${c.stub}: ${parse(c).names.length} fragments`).join('\n'));
  console.log('FRAGMENTS PASS');
} else if (mode === '--join' && arg) {
  fs.mkdirSync(arg, {recursive: true});
  for (const c of compilers) fs.writeFileSync(path.join(arg, path.basename(c.stub)), joined(c));
  console.log(`joined into ${arg}`);
} else if (mode === '--compare' && arg) {
  let bad = 0;
  for (const c of compilers) {
    let old;
    try {
      old = execFileSync('git', ['show', `${arg}:${c.stub}`], {cwd: root, encoding: 'utf8', maxBuffer: 1 << 26, stdio: ['ignore', 'pipe', 'pipe']});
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
  console.error('Usage: node tools/kernel_compiler_fragments.mjs --check | --join OUT_DIR | --compare REV | --locate integer|float|family LINE');
  process.exit(2);
}
