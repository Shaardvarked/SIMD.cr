#!/usr/bin/env node
// LLVM IR identity gate for pure moves (docs/PLAN.md, D6).
//
//   node tools/ir_identity.mjs [--rename-temps] COMMIT
//
// Builds release x86-64 LLVM IR for one program that requires every spec file
// in tools/spec-partitions.txt, first from COMMIT's parent and then from
// COMMIT, each unpacked with `git archive` into the same scratch directory
// (so no path-derived string can differ), and compares the two byte for byte.
// It refuses a merge commit and a commit whose tree equals its parent's.
//
// Identical IR is bounded evidence: one compiler and LLVM, one target
// (x86_64-unknown-linux-gnu, --mcpu x86-64), release flags, and only the
// methods the spec suite instantiates. It lists, for information, methods
// defined in the commit's changed x86 backend files that have no definition
// of their own in the IR: a release build inlines small private methods into
// their callers, so the list cannot tell an inlined method from one nothing
// instantiates.
//
// --rename-temps: if the IR differs only in macro temporaries
// (`__temp_<n>`), rename them consistently in order of first appearance
// (T1, T2, ...) and compare again; the report says so. Nothing is deleted.
//
// IR is cached under $TMPDIR/simd-ir-identity/cache-ir, keyed by what the
// build reads (the src/ and spec/ trees and tools/spec-partitions.txt; the
// only compile-time file reads, the kernel compiler's fragments, are under
// src/), the compiler version and the flags. In a chain of moves each
// commit's IR is built once and reused as the next commit's parent, and a
// commit that changes only tools or docs reuses its parent's IR.
//
// Exit status: 0 identical, 1 different, 2 refused or failed to build.
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import crypto from 'node:crypto';
import {fileURLToPath} from 'node:url';
import {spawnSync} from 'node:child_process';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const args = process.argv.slice(2);
const renameTemps = args.includes('--rename-temps');
const positional = args.filter(a => !a.startsWith('--'));
if (positional.length !== 1 || args.some(a => a.startsWith('--') && a !== '--rename-temps')) {
  console.error('usage: node tools/ir_identity.mjs [--rename-temps] COMMIT');
  process.exit(2);
}

// Synchronous, so progress shows while a build blocks the event loop.
const say = message => fs.writeSync(1, message + '\n');
const refuse = message => {
  fs.writeSync(2, `ir_identity: ${message}\n`);
  process.exit(2);
};
const git = (...argv) => {
  const r = spawnSync('git', argv, {cwd: root, encoding: 'utf8', maxBuffer: 64 * 1024 * 1024});
  if (r.status !== 0) refuse(`git ${argv.join(' ')}: ${(r.stderr || '').trim()}`);
  return r.stdout.trim();
};

const commit = git('rev-parse', '--verify', `${positional[0]}^{commit}`);
const parents = git('rev-list', '--parents', '-n', '1', commit).split(' ').slice(1);
if (parents.length !== 1) refuse(`${commit.slice(0, 12)} has ${parents.length} parents; give a commit with exactly one`);
const parent = parents[0];
const treeOf = rev => git('rev-parse', `${rev}^{tree}`);
const parentTree = treeOf(parent);
const commitTree = treeOf(commit);
if (parentTree === commitTree) refuse(`${commit.slice(0, 12)} has the same tree as its parent; there is nothing to compare`);

const work = path.join(process.env.TMPDIR || os.tmpdir(), 'simd-ir-identity');
const tree = path.join(work, 'tree');
const irCache = path.join(work, 'cache-ir');
fs.mkdirSync(irCache, {recursive: true});
const version = spawnSync('crystal', ['--version'], {encoding: 'utf8'});
if (version.status !== 0) refuse('crystal --version failed');
const buildFlags = ['--cross-compile', '--target', 'x86_64-unknown-linux-gnu', '--mcpu', 'x86-64', '--release', '--no-debug', '--emit', 'llvm-ir'];
const compilerKey = crypto.createHash('sha256').update(version.stdout + buildFlags.join(' ')).digest('hex').slice(0, 16);

function build(rev, label) {
  const inputs = ['src', 'spec', 'tools/spec-partitions.txt'].map(p => git('rev-parse', `${rev}:${p}`)).join(' ');
  const inputKey = crypto.createHash('sha256').update(inputs).digest('hex').slice(0, 24);
  const cached = path.join(irCache, `${inputKey}-${compilerKey}.ll`);
  if (fs.existsSync(cached)) {
    const ir = fs.readFileSync(cached, 'utf8');
    return {ir, sha: crypto.createHash('sha256').update(ir).digest('hex'), seconds: 'cached'};
  }
  fs.rmSync(tree, {recursive: true, force: true});
  fs.mkdirSync(tree, {recursive: true});
  const archive = spawnSync('sh', ['-c', `git -C "$0" archive "$1" | tar -x -C "$2"`, root, rev, tree], {encoding: 'utf8'});
  if (archive.status !== 0) refuse(`git archive ${rev}: ${archive.stderr}`);
  const specs = fs
    .readFileSync(path.join(tree, 'tools/spec-partitions.txt'), 'utf8')
    .split(/\r?\n/)
    .filter(s => s.trim() && !s.trim().startsWith('#'))
    .map(s => s.trim().split(/\s+/)[1]);
  fs.writeFileSync(
    path.join(tree, 'ir_identity_all.cr'),
    specs.map(s => `require "./${s.replace(/\.cr$/, '')}"`).join('\n') + '\n',
  );
  const out = path.join(work, `ir-${label}`);
  for (const f of [`${out}.ll`, `${out}.o`]) fs.rmSync(f, {force: true});
  const started = Date.now();
  const r = spawnSync(
    'crystal',
    ['build', ...buildFlags, '-o', out, 'ir_identity_all.cr'],
    {
      cwd: tree,
      encoding: 'utf8',
      env: {...process.env, CRYSTAL_CACHE_DIR: path.join(work, 'cache')},
      maxBuffer: 64 * 1024 * 1024,
    },
  );
  if (r.status !== 0) refuse(`build of ${label} (${rev.slice(0, 12)}) failed:\n${(r.stderr || r.stdout || '').slice(-3000)}`);
  const ir = fs.readFileSync(`${out}.ll`, 'utf8');
  const seconds = ((Date.now() - started) / 1000).toFixed(0) + ' s';
  fs.copyFileSync(`${out}.ll`, cached);
  // Keep the newest eight cached builds (about 190 MB each).
  const old = fs.readdirSync(irCache).map(f => path.join(irCache, f)).sort((a, b) => fs.statSync(b).mtimeMs - fs.statSync(a).mtimeMs);
  for (const f of old.slice(8)) fs.rmSync(f, {force: true});
  return {ir, sha: crypto.createHash('sha256').update(ir).digest('hex'), seconds};
}

function renameTempNames(ir) {
  const names = new Map();
  const text = ir.replace(/__temp_(\d+)/g, (_, n) => {
    if (!names.has(n)) names.set(n, `T${names.size + 1}`);
    return `__temp_${names.get(n)}`;
  });
  return {text, count: names.size};
}

function firstDifference(a, b) {
  const la = a.split('\n');
  const lb = b.split('\n');
  const n = Math.min(la.length, lb.length);
  let i = 0;
  while (i < n && la[i] === lb[i]) i++;
  let fn = '';
  for (let j = i; j >= 0; j--) {
    if (la[j] && la[j].startsWith('define ')) {
      fn = la[j].slice(0, 200);
      break;
    }
  }
  const show = (lines, from) => lines.slice(Math.max(0, from - 3), from + 4).map(l => '    ' + l.slice(0, 200)).join('\n');
  // The differing line can be long (an asm template), so also show the text
  // around its first differing character.
  const x = la[i] || '';
  const y = lb[i] || '';
  let c = 0;
  while (c < x.length && x[c] === y[c]) c++;
  const around = t => JSON.stringify(t.slice(Math.max(0, c - 60), c + 60));
  return `first difference at IR line ${i + 1}, column ${c + 1}${fn ? `, in\n    ${fn}` : ''}\n  parent:\n${show(la, i)}\n  commit:\n${show(lb, i)}\n  at the first differing character:\n    parent ${around(x)}\n    commit ${around(y)}`;
}

say(`ir_identity: ${commit.slice(0, 12)} against its parent ${parent.slice(0, 12)}`);
say(`  parent tree ${parentTree}`);
say(`  commit tree ${commitTree}`);
const before = build(parent, 'parent');
say(`  parent IR sha256 ${before.sha} (${before.ir.length} bytes, ${before.seconds})`);
const after = build(commit, 'commit');
say(`  commit IR sha256 ${after.sha} (${after.ir.length} bytes, ${after.seconds})`);

// Informational: methods defined in the commit's changed x86 backend files
// that have no definition of their own in the IR (inlined, or never instantiated).
// Names built by macro interpolation (`exp_f32_{{suffix.id}}`) are skipped.
const changed = git('diff', '--name-only', '--diff-filter=AM', parent, commit, '--', 'src/simd/backends/x86')
  .split('\n')
  .filter(f => f.endsWith('.cr'));
const defined = new Set();
for (const f of changed) {
  for (const m of git('show', `${commit}:${f}`).matchAll(/\bdef\s+self\.([a-z_][a-z0-9_]*[?!]?)(?![\w{])/g)) defined.add(m[1]);
}
const unreached = [...defined].filter(name => !after.ir.includes(`::${name}<`) && !after.ir.includes(`::${name}:`) && !after.ir.includes(`::${name}"`));
say(`  methods defined in changed x86 backend files: ${defined.size}; with no definition of their own in the IR (inlined, or never instantiated): ${unreached.length}${unreached.length ? ` (${unreached.sort().join(', ')})` : ''}`);

if (before.sha === after.sha) {
  say('IR IDENTICAL');
  process.exit(0);
}
if (renameTemps) {
  const a = renameTempNames(before.ir);
  const b = renameTempNames(after.ir);
  if (a.text === b.text) {
    say(`IR IDENTICAL after consistent renaming of ${a.count} __temp names`);
    process.exit(0);
  }
  say(`IR DIFFERS, even after consistent __temp renaming; ${firstDifference(a.text, b.text)}`);
  process.exit(1);
}
say(`IR DIFFERS; ${firstDifference(before.ir, after.ir)}`);
process.exit(1);
